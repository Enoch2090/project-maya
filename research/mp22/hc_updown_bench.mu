// Standalone bench for the decode hyper-connection read (fused_gr): the down K-split pair and the up
// projection, engine mapping against variants.  Kernels are copies of src/kernels/cuda/fused_gr.cu; every variant's
// output is compared with the engine copy.  Buffers are flushed from L2 (64 MB) before each timed launch.
// Build (from the worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -Iinclude/strata/musa_compat -Iinclude -I/usr/local/musa/include \
//       -include include/strata/musa_compat/cuda_runtime.h -x musa research/mp22/hc_updown_bench.mu -x none \
//       -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/hcbench
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/hcbench
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int N = 2560, HC = 4, Dd = 10240, LR = 320;
static constexpr int THREADS = 256;
static constexpr int WARPS = 8;
static constexpr int DOWN_BLOCKS = LR / WARPS;
static constexpr int TMAX = 8;

struct FusedGrArgsB {
    const float* R = nullptr; float* R_out = nullptr; bool apply = false;
    const float* bo_prev = nullptr; const float* inj_prev = nullptr;
    const float* w_norm = nullptr; const uint16_t* w_down = nullptr; const uint16_t* w_up = nullptr;
    const uint16_t* w_inject = nullptr; float eps = 1e-6f;
    float* lo = nullptr; float* rs = nullptr; float* inject_out = nullptr; float* mixed = nullptr; float* partial = nullptr;
};
struct GrMultiB { FusedGrArgsB a[TMAX]; float* xn; int T; };

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float dot8(const uint4 w, const float* x) {
    float acc = 0.0f;
    const uint32_t v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc = fmaf(__uint_as_float(v[j] << 16), x[2 * j], acc);
        acc = fmaf(__uint_as_float(v[j] & 0xffff0000u), x[2 * j + 1], acc);
    }
    return acc;
}

// ---------------- down: the engine's K-split kernel, parameterized by CHUNKS and warps/block ----------------
template<int CHUNKS, int OW>
__launch_bounds__(OW * 32)
__global__ void down_split_kernel(GrMultiB m) {
    constexpr int TILE = Dd / CHUNKS, TQ = TILE / 8 / 32;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * OW + warp;
    const int chunk = blockIdx.y;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC)) && !(inject_block && chunk != 0);
    const int base = chunk * TILE;
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * Dd;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float acc[TMAX];
#pragma unroll
    for (int k = 0; k < TMAX; ++k) acc[k] = 0.0f;
    uint4 wv[TQ];
    if (active) {
#pragma unroll
        for (int q = 0; q < TQ; ++q) wv[q] = __ldg(w4 + base / 8 + lane + 32 * q);
    }
#pragma unroll
    for (int q = 0; q < TQ; ++q) {
        const int j = lane + 32 * q;
        if (!active) continue;
#pragma unroll
        for (int k = 0; k < TMAX; ++k)
            if (k < T) acc[k] += dot8(wv[q], m.xn + (size_t) k * Dd + base + j * 8);
    }
    if (!active) return;
#pragma unroll
    for (int k = 0; k < TMAX; ++k) {
        if (k >= T) continue;
        const float v = warp_sum32(acc[k]);
        if (inject_block) {
            if (lane == k && chunk == 0) m.a[k].inject_out[row] = v;
        } else if (lane == k) {
            m.a[0].partial[((size_t) chunk * TMAX + k) * LR + row] = v;
        }
    }
}
template<int CHUNKS>
__global__ void down_reduce_kernel(GrMultiB m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= TMAX * LR) return;
    const int k = i / LR, row = i - k * LR;
    if (k >= m.T) return;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) s += m.a[0].partial[((size_t) c * TMAX + k) * LR + row];
    const float x = s / (float) HC;
    m.a[k].lo[row] = x / (1.0f + __expf(-x));
}

// ---------------- up: the engine's mapping (UPM_COLS columns a block, 32 lanes a row) ----------------
template<int COLS>
__launch_bounds__(THREADS)
__global__ void up_cur_kernel(GrMultiB m) {
    __shared__ __align__(16) float lo[TMAX][LR];
    __shared__ float g[TMAX][HC][COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = blockIdx.x * COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * COLS; r += WARPS) {
        const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const uint4 wa = __ldg(w4 + lane);
        const uint4 wb = lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgsB& a = m.a[lane];
            rv = a.R[i]; wn = a.w_norm[i]; rsc = a.rs[c]; apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < TMAX; ++k) {
            if (k >= T) break;
            float acc = dot8(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum32(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * COLS; i += THREADS) {
        const int k = i / COLS, col = i - k * COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

// ---------------- up: 8 lanes a row, 4 rows a sub-warp, 5 chunks a lane, local sum then 3-step reduce ----------------
// PAD: store the 40 chunks of lo with a 9-word stride (no bank conflict among the 8 lanes); GMEM: read lo from
// global memory instead of staging it in shared memory.
template<int COLS, bool PAD, bool GMEM>
__launch_bounds__(COLS * 32)
__global__ void up_8lane_kernel(GrMultiB m) {
    __shared__ __align__(16) float lo[TMAX][PAD ? 40 * 9 : LR];
    __shared__ float g[TMAX][HC][COLS];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, grp = lane >> 3, j = lane & 7;
    const int T = m.T;
    const int d0 = blockIdx.x * COLS;
    if (!GMEM) {
        if (PAD) {
            for (int i = t; i < T * LR; i += COLS * 32) {
                const int k = i / LR, pos = i - k * LR, ch = pos / 8, e = pos % 8;
                lo[k][ch * 9 + e] = m.a[k].lo[pos];
            }
        } else {
            for (int i = t; i < T * LR; i += COLS * 32) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
        }
        __syncthreads();
    }
    const int r = 4 * w + grp, c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
    const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
    uint4 wq[5];
#pragma unroll
    for (int q = 0; q < 5; ++q) wq[q] = __ldg(w4 + j + 8 * q);
    for (int k = 0; k < T; ++k) {
        float acc = 0.0f;
#pragma unroll
        for (int q = 0; q < 5; ++q) {
            const float* base;
            if (GMEM) base = m.a[k].lo + (j + 8 * q) * 8;
            else base = PAD ? lo[k] + (j + 8 * q) * 9 : lo[k] + (j + 8 * q) * 8;
            acc += dot8(wq[q], base);
        }
        // 8-lane reduction: offsets 4, 2, 1 stay inside the group of 8 lanes
        acc += __shfl_xor_sync(0xffffffffu, acc, 4, 32);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2, 32);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1, 32);
        if (j == 0) {
            const FusedGrArgsB& a = m.a[k];
            float rv = a.R[i];
            const float wn = a.w_norm[i], rsc = a.rs[c];
            if (a.apply) {
                rv = fmaf(a.bo_prev[d0 + dd], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;
            }
            g[k][c][dd] = rv * wn * rsc * sigmoidf_(acc);
        }
    }
    __syncthreads();
    for (int x = t; x < T * COLS; x += COLS * 32) {
        const int k = x / COLS, col = x - k * COLS;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

__global__ void stream_read_kernel(const uint4* __restrict__ w, size_t n4, float* __restrict__ out) {
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(w + i);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) out[0] = 1.0f;
}
__global__ void flush_kernel(const uint4* __restrict__ p, size_t n4, float* __restrict__ out) {
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) out[0] = 1.0f;
}

static uint32_t g_rng = 987654321u;
static uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }

int main() {
    musaDeviceProp p; musaGetDeviceProperties(&p, 0);
    printf("device %s SMs=%d maxThreadsPerSM=%d maxBlocksPerSM=%d regsPerSM=%d smemPerSM=%zu smemOptin=%d clock=%dMHz\n",
           p.name, p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.maxBlocksPerMultiProcessor,
           p.regsPerMultiprocessor, p.sharedMemPerMultiprocessor, (int) p.sharedMemPerBlockOptin, p.clockRate / 1000);
    const int T = 8;
    const size_t wb = (size_t) LR * Dd * 2;   // one bf16 HC matrix = 6.55 MB
    // host buffers
    std::vector<uint16_t> h_down((size_t) LR * Dd), h_up((size_t) Dd * LR), h_inj((size_t) HC * Dd);
    for (auto& v : h_down) v = (uint16_t) ((rnd() & 0x00ff) | 0x3c00);
    for (auto& v : h_up) v = (uint16_t) ((rnd() & 0x00ff) | 0x3c00);
    for (auto& v : h_inj) v = (uint16_t) ((rnd() & 0x00ff) | 0x3c00);
    std::vector<float> h_wn(Dd), h_R((size_t) T * Dd), h_bo((size_t) T * N), h_injf((size_t) T * HC);
    for (auto& v : h_wn) v = 0.5f + (rnd() % 1000) / 1000.0f;
    for (auto& v : h_R) v = ((int) (rnd() % 2001) - 1000) / 1000.0f;
    for (auto& v : h_bo) v = ((int) (rnd() % 2001) - 1000) / 1000.0f;
    for (auto& v : h_injf) v = ((int) (rnd() % 2001) - 1000) / 1000.0f;
    uint16_t *d_down, *d_up, *d_inj; float *d_wn, *d_R, *d_Rout, *d_bo, *d_injf, *d_lo, *d_rs, *d_injout, *d_mixed, *d_xn, *d_part;
    musaMalloc((void**) &d_down, wb); musaMalloc((void**) &d_up, wb); musaMalloc((void**) &d_inj, (size_t) HC * Dd * 2);
    musaMalloc((void**) &d_wn, Dd * 4); musaMalloc((void**) &d_R, (size_t) T * Dd * 4); musaMalloc((void**) &d_Rout, (size_t) T * Dd * 4);
    musaMalloc((void**) &d_bo, (size_t) T * N * 4); musaMalloc((void**) &d_injf, (size_t) T * HC * 4);
    musaMalloc((void**) &d_lo, (size_t) T * LR * 4); musaMalloc((void**) &d_rs, (size_t) T * HC * 4);
    musaMalloc((void**) &d_injout, (size_t) T * HC * 4); musaMalloc((void**) &d_mixed, (size_t) T * N * 4);
    musaMalloc((void**) &d_xn, (size_t) T * Dd * 4); musaMalloc((void**) &d_part, (size_t) 8 * T * LR * 4);
    musaMemcpy(d_down, h_down.data(), wb, musaMemcpyHostToDevice);
    musaMemcpy(d_up, h_up.data(), wb, musaMemcpyHostToDevice);
    musaMemcpy(d_inj, h_inj.data(), (size_t) HC * Dd * 2, musaMemcpyHostToDevice);
    musaMemcpy(d_wn, h_wn.data(), Dd * 4, musaMemcpyHostToDevice);
    musaMemcpy(d_R, h_R.data(), h_R.size() * 4, musaMemcpyHostToDevice);
    musaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, musaMemcpyHostToDevice);
    musaMemcpy(d_injf, h_injf.data(), h_injf.size() * 4, musaMemcpyHostToDevice);
    // xn = R * w_norm * rs (rs = 1), fixed input for the down pass
    std::vector<float> h_xn((size_t) T * Dd);
    for (int k = 0; k < T; ++k) for (int i = 0; i < Dd; ++i) h_xn[(size_t) k * Dd + i] = h_R[(size_t) k * Dd + i] * h_wn[i];
    musaMemcpy(d_xn, h_xn.data(), h_xn.size() * 4, musaMemcpyHostToDevice);
    std::vector<float> h_rs((size_t) T * HC, 1.0f);
    musaMemcpy(d_rs, h_rs.data(), h_rs.size() * 4, musaMemcpyHostToDevice);
    std::vector<float> h_lo((size_t) T * LR, 0.5f);
    musaMemcpy(d_lo, h_lo.data(), h_lo.size() * 4, musaMemcpyHostToDevice);

    GrMultiB m{};
    for (int k = 0; k < T; ++k) {
        m.a[k].R = d_R + (size_t) k * Dd; m.a[k].R_out = d_Rout + (size_t) k * Dd; m.a[k].apply = true;
        m.a[k].bo_prev = d_bo + (size_t) k * N; m.a[k].inj_prev = d_injf + (size_t) k * HC;
        m.a[k].w_norm = d_wn; m.a[k].w_down = d_down; m.a[k].w_up = d_up; m.a[k].w_inject = d_inj;
        m.a[k].eps = 1e-6f; m.a[k].lo = d_lo + (size_t) k * LR; m.a[k].rs = d_rs + (size_t) k * HC;
        m.a[k].inject_out = d_injout + (size_t) k * HC; m.a[k].mixed = d_mixed + (size_t) k * N;
        m.a[k].partial = d_part;
    }
    m.xn = d_xn; m.T = T;
    musaStream_t st; musaStreamCreate(&st);
    size_t fl = 64ull << 20; uint4* fbuf; float* sink;
    musaMalloc((void**) &fbuf, fl); musaMemset(fbuf, 0x11, fl); musaMalloc((void**) &sink, 16);
    musaEvent_t e0, e1; musaEventCreate(&e0); musaEventCreate(&e1);
    const int iters = 30;
    auto time_arm = [&](const char* name, size_t bytes, auto launch) {
        launch(); musaStreamSynchronize(st);
        double sum = 0;
        for (int i = 0; i < iters; ++i) {
            flush_kernel<<<64, 256, 0, st>>>(fbuf, fl / 16, sink);
            musaEventRecord(e0, st); launch(); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms = 0; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        const double ms = sum / iters;
        printf("  %-46s %8.2f us  %7.1f GB/s  (%.2f MB)\n", name, ms * 1000, (double) bytes / (ms / 1e3) / 1e9, bytes / 1e6);
        return ms;
    };
    auto readback = [&](float* d, size_t n, std::vector<float>& v) { v.resize(n); musaMemcpy(v.data(), d, n * 4, musaMemcpyDeviceToHost); };
    auto cmp = [&](const char* name, const std::vector<float>& a, const std::vector<float>& b) {
        int bad = 0; double mx = 0;
        for (size_t i = 0; i < a.size(); ++i) { if (a[i] != b[i]) ++bad; mx = std::fmax(mx, std::fabs((double) a[i] - b[i])); }
        printf("  %-46s diff %d/%zu  max %.3g\n", name, bad, a.size(), mx);
    };

    printf("== down (K split) ; bytes = %.2f MB (w_down) ==\n", wb / 1e6);
    std::vector<float> lo_ref, part_ref;
    auto run_down = [&](const char* name, auto launch) {
        musaMemset(d_lo, 0, (size_t) T * LR * 4);
        launch(); musaStreamSynchronize(st);
        std::vector<float> lo; readback(d_lo, (size_t) T * LR, lo);
        time_arm(name, wb, launch);
        return lo;
    };
    lo_ref = run_down("down cur: split4 OW8 (164 blks, 40x4)", [&] {
        down_split_kernel<4, 8><<<dim3(DOWN_BLOCKS + 1, 4), 256, 0, st>>>(m);
        down_reduce_kernel<4><<<(TMAX * LR + 127) / 128, 128, 0, st>>>(m);
    });
    auto chk_lo = [&](const char* name, const std::vector<float>& lo) { cmp(name, lo, lo_ref); };
    chk_lo("down cur", lo_ref);
    { std::vector<float> lo = run_down("down split8 OW8 (320 blks)", [&] {
        down_split_kernel<8, 8><<<dim3(DOWN_BLOCKS + 1, 8), 256, 0, st>>>(m);
        down_reduce_kernel<8><<<(TMAX * LR + 127) / 128, 128, 0, st>>>(m);
      }); chk_lo("down split8 OW8", lo); }
    { std::vector<float> lo = run_down("down split2 OW8 (80 blks)", [&] {
        down_split_kernel<2, 8><<<dim3(DOWN_BLOCKS + 1, 2), 256, 0, st>>>(m);
        down_reduce_kernel<2><<<(TMAX * LR + 127) / 128, 128, 0, st>>>(m);
      }); chk_lo("down split2 OW8", lo); }
    { std::vector<float> lo = run_down("down split4 OW4 (320 blks, 128thr)", [&] {
        down_split_kernel<4, 4><<<dim3(LR / 4 + 1, 4), 128, 0, st>>>(m);
        down_reduce_kernel<4><<<(TMAX * LR + 127) / 128, 128, 0, st>>>(m);
      }); chk_lo("down split4 OW4", lo); }
    { std::vector<float> lo = run_down("down split8 OW4 (640 blks, 128thr)", [&] {
        down_split_kernel<8, 4><<<dim3(LR / 4 + 1, 8), 128, 0, st>>>(m);
        down_reduce_kernel<8><<<(TMAX * LR + 127) / 128, 128, 0, st>>>(m);
      }); chk_lo("down split8 OW4", lo); }
    { std::vector<float> lo = run_down("down split16 OW4 (1280 blks, 128thr)", [&] {
        down_split_kernel<16, 4><<<dim3(LR / 4 + 1, 16), 128, 0, st>>>(m);
        down_reduce_kernel<16><<<(TMAX * LR + 127) / 128, 128, 0, st>>>(m);
      }); chk_lo("down split16 OW4", lo); }

    printf("== up ; bytes = %.2f MB (w_up) ==\n", wb / 1e6);
    std::vector<float> mix_ref, rout_ref;
    auto run_up = [&](const char* name, auto launch, bool keep_ref) {
        musaMemset(d_mixed, 0, (size_t) T * N * 4); musaMemset(d_Rout, 0, (size_t) T * Dd * 4);
        launch(); musaStreamSynchronize(st);
        std::vector<float> mix, rout;
        readback(d_mixed, (size_t) T * N, mix); readback(d_Rout, (size_t) T * Dd, rout);
        time_arm(name, wb, launch);
        if (keep_ref) { mix_ref = mix; rout_ref = rout; }
        else {
            double dm = 0, dr = 0; int bm = 0, br = 0;
            for (size_t i = 0; i < mix.size(); ++i) { dm = std::fmax(dm, std::fabs((double) mix[i] - mix_ref[i])); bm += mix[i] != mix_ref[i]; }
            for (size_t i = 0; i < rout.size(); ++i) { dr = std::fmax(dr, std::fabs((double) rout[i] - rout_ref[i])); br += rout[i] != rout_ref[i]; }
            printf("  %-46s vs cur: mixed diff %d max %.3g ; R_out diff %d max %.3g\n", "   check", bm, dm, br, dr);
        }
    };
    run_up("up cur COLS16 (160 blks)", [&] { up_cur_kernel<16><<<N / 16, 256, 0, st>>>(m); }, true);
    run_up("up cur COLS8  (320 blks)", [&] { up_cur_kernel<8><<<N / 8, 256, 0, st>>>(m); }, false);
    run_up("up cur COLS4  (640 blks)", [&] { up_cur_kernel<4><<<N / 4, 256, 0, st>>>(m); }, false);
    run_up("up cur COLS32 (80 blks)", [&] { up_cur_kernel<32><<<N / 32, 256, 0, st>>>(m); }, false);
    run_up("up 8lane COLS4 smem (640x128)", [&] { up_8lane_kernel<4, false, false><<<N / 4, 128, 0, st>>>(m); }, false);
    run_up("up 8lane COLS4 pad  (640x128)", [&] { up_8lane_kernel<4, true, false><<<N / 4, 128, 0, st>>>(m); }, false);
    run_up("up 8lane COLS4 gmem (640x128)", [&] { up_8lane_kernel<4, false, true><<<N / 4, 128, 0, st>>>(m); }, false);
    run_up("up 8lane COLS8 smem (320x256)", [&] { up_8lane_kernel<8, false, false><<<N / 8, 256, 0, st>>>(m); }, false);
    run_up("up 8lane COLS8 pad  (320x256)", [&] { up_8lane_kernel<8, true, false><<<N / 8, 256, 0, st>>>(m); }, false);
    run_up("up 8lane COLS8 gmem (320x256)", [&] { up_8lane_kernel<8, false, true><<<N / 8, 256, 0, st>>>(m); }, false);
    printf("== pure stream read of %.2f MB ==\n", wb / 1e6);
    for (int bb : {320, 640, 1280}) {
        char nm[64]; snprintf(nm, sizeof nm, "stream_read %dx128", bb);
        time_arm(nm, wb, [&] { stream_read_kernel<<<bb, 128, 0, st>>>((const uint4*) d_down, wb / 16, sink); });
    }
    return 0;
}
