// HC read (fused_gr) on bf16 WMMA m16n16k16: up [10240,320]x8 and down [320,10240]x8, engine kernels against
// WMMA tiles (N=16 with the 8 tokens padded; bf16 weights are exact, activation is bf16-rounded - SPLIT=2 adds a
// bf16 residual term).  Also times the engine's own up/down so the 97us bench vs 238us engine question can be
// checked on a harness that includes the epilogue and the full call.
// Build (from worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -Iinclude/strata/musa_compat -Iinclude \
//       -I/usr/local/musa/include -include include/strata/musa_compat/cuda_runtime.h -x musa \
//       research/mp22/hc_wmma_bench.mu -x none -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/hcwmma
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/hcwmma
#include <musa_fp16.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <mma.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int N = 2560, HC = 4, Dd = 10240, LR = 320, TMAX = 8;
static constexpr int THREADS = 256, WARPS = 8, DOWN_BLOCKS = LR / WARPS;
static constexpr int KW = 320;                 // K-chunk for the WMMA down split (10240 / 32)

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

// ---------------- engine reference kernels (copies of fused_gr.cu) ----------------
struct Args {
    const float* R; float* R_out; const float* bo; const float* inj; const float* wn;
    const uint16_t* wd; const uint16_t* wu; float* lo; const float* rs; float* mixed;
};
struct Multi { Args a[TMAX]; float* xn; float* part; int T; };

__global__ void __launch_bounds__(THREADS) down_split_ref(Multi m) {
    constexpr int TILE = Dd / 4, TQ = TILE / 8 / 32;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int row = blockIdx.x * WARPS + warp;
    const int chunk = blockIdx.y;
    if (row >= LR) return;
    const int base = chunk * TILE;
    const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].wd + (size_t) row * Dd);
    float acc[TMAX];
#pragma unroll
    for (int k = 0; k < TMAX; ++k) acc[k] = 0.0f;
    uint4 wv[TQ];
#pragma unroll
    for (int q = 0; q < TQ; ++q) wv[q] = __ldg(w4 + base / 8 + lane + 32 * q);
#pragma unroll
    for (int q = 0; q < TQ; ++q) {
        const int j = lane + 32 * q;
#pragma unroll
        for (int k = 0; k < TMAX; ++k)
            if (k < m.T) acc[k] += dot8(wv[q], m.xn + (size_t) k * Dd + base + j * 8);
    }
#pragma unroll
    for (int k = 0; k < TMAX; ++k) {
        if (k >= m.T) continue;
        const float v = warp_sum32(acc[k]);
        if (lane == k) m.part[((size_t) chunk * TMAX + k) * LR + row] = v;
    }
}
__global__ void down_reduce_ref(Multi m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= TMAX * LR) return;
    const int k = i / LR, row = i - k * LR;
    if (k >= m.T) return;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) s += m.part[((size_t) c * TMAX + k) * LR + row];
    const float x = s / (float) HC;
    m.a[k].lo[row] = x / (1.0f + __expf(-x));
}
__global__ void __launch_bounds__(THREADS) up_ref_kernel(Multi m) {
    constexpr int COLS = 16;
    __shared__ __align__(16) float lo[TMAX][LR];
    __shared__ float g[TMAX][HC][COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T, d0 = blockIdx.x * COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * COLS; r += WARPS) {
        const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].wu + (size_t) i * LR);
        const uint4 wa = __ldg(w4 + lane);
        const uint4 wb = lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            rv = m.a[lane].R[i]; wn = m.a[lane].wn[i]; rsc = m.a[lane].rs[c]; apply = true;
            bo = m.a[lane].bo[d0 + dd]; ip = m.a[lane].inj[c];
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
            g[lane][c][dd] = rv * wn * rsc * sigmoidf_(mine);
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

// ---------------- WMMA up: one block = 4 streams x 4 columns (16 rows), all 8 tokens; N padded to 16 ----------------
// SPLIT=1: activation is one bf16; SPLIT=2: bf16 hi + bf16 residual (two MMAs per K step).
template<int SPLIT>
__launch_bounds__(128)
__global__ void wmma_up_kernel(const __mt_bfloat16* __restrict__ wu, const float* __restrict__ lo,
                               const float* __restrict__ R, float* __restrict__ R_out,
                               const float* __restrict__ bo, const float* __restrict__ inj,
                               const float* __restrict__ wn, const float* __restrict__ rs,
                               float* __restrict__ mixed, int T) {
    using namespace mtmusa::wmma;
    __shared__ __align__(16) __mt_bfloat16 sA[16][KW];
    __shared__ __align__(16) __mt_bfloat16 sB[SPLIT][KW][16];
    __shared__ __align__(16) float sC[16][16];
    __shared__ float sG[TMAX][HC][4];
    const int tid = threadIdx.x;
    const int d0 = blockIdx.x * 4;
    // A: 16 rows (c=r/4, dd=r%4) x 320 K, straight from w_up (bf16, exact)
    for (int i = tid; i < 16 * (KW / 8); i += 128) {
        const int r = i / (KW / 8), q = i - r * (KW / 8);
        const int c = r >> 2, dd = r & 3, row = c * N + d0 + dd;
        reinterpret_cast<uint4*>(sA[r])[q] = *reinterpret_cast<const uint4*>(wu + (size_t) row * LR + q * 8);
    }
    // B: K x 16 columns (8 tokens, rest zero)
    for (int i = tid; i < KW * 16; i += 128) {
        const int k = i >> 4, t = i & 15;
        if (t < T) {
            const float x = lo[(size_t) t * LR + k];
            const __mt_bfloat16 hi = __float2bfloat16_rn(x);
            sB[0][k][t] = hi;
            if (SPLIT == 2) sB[1][k][t] = __float2bfloat16_rn(x - __bfloat162float(hi));
        } else {
            sB[0][k][t] = __float2bfloat16_rn(0.0f);
            if (SPLIT == 2) sB[1][k][t] = __float2bfloat16_rn(0.0f);
        }
    }
    __syncthreads();
    fragment<accumulator, 16, 16, 16, float> c;
    fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> fa;
    fragment<matrix_b, 16, 16, 16, __mt_bfloat16, row_major> fb;
    fill_fragment(c, 0.0f);
#pragma unroll
    for (int k = 0; k < KW; k += 16) {
        load_matrix_sync(fa, sA[0] + k, KW);
        load_matrix_sync(fb, &sB[0][0][0] + k * 16, 16);
        mma_sync(c, fa, fb, c);
        if (SPLIT == 2) {
            load_matrix_sync(fb, &sB[1][0][0] + k * 16, 16);
            mma_sync(c, fa, fb, c);
        }
    }
    store_matrix_sync(sC[0], c, 16, mem_row_major);
    __syncthreads();
    // one thread a (row, token)
    const int r = tid >> 3, t = tid & 7;
    if (t < T) {
        const int c = r >> 2, dd = r & 3, i = c * N + d0 + dd;
        float rv = R[(size_t) t * Dd + i];
        rv = fmaf(bo[(size_t) t * N + d0 + dd], 2.0f * sigmoidf_(inj[(size_t) t * HC + c] / (float) HC), rv);
        R_out[(size_t) t * Dd + i] = rv;
        sG[t][c][dd] = rv * wn[i] * rs[(size_t) t * HC + c] * sigmoidf_(sC[r][t]);
    }
    __syncthreads();
    for (int x = tid; x < T * 4; x += 128) {
        const int tt = x >> 2, col = x & 3;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += sG[tt][cc][col];
        mixed[(size_t) tt * N + d0 + col] = s / (float) HC;
    }
}

// ---------------- WMMA down: grid (20 row-tiles, 32 K-chunks = 320 each) -> partial, then fixed-order reduce --------
template<int SPLIT>
__launch_bounds__(128)
__global__ void wmma_down_kernel(const __mt_bfloat16* __restrict__ wd, const float* __restrict__ xn,
                                 float* __restrict__ part, int T) {
    using namespace mtmusa::wmma;
    __shared__ __align__(16) __mt_bfloat16 sA[16][KW];
    __shared__ __align__(16) __mt_bfloat16 sB[SPLIT][KW][16];
    __shared__ __align__(16) float sC[16][16];
    const int tid = threadIdx.x;
    const int r0 = blockIdx.x * 16, kc = blockIdx.y * KW;
    for (int i = tid; i < 16 * (KW / 8); i += 128) {
        const int r = i / (KW / 8), q = i - r * (KW / 8);
        reinterpret_cast<uint4*>(sA[r])[q] = *reinterpret_cast<const uint4*>(wd + (size_t) (r0 + r) * Dd + kc + q * 8);
    }
    for (int i = tid; i < KW * 16; i += 128) {
        const int k = i >> 4, t = i & 15;
        if (t < T) {
            const float x = xn[(size_t) t * Dd + kc + k];
            const __mt_bfloat16 hi = __float2bfloat16_rn(x);
            sB[0][k][t] = hi;
            if (SPLIT == 2) sB[1][k][t] = __float2bfloat16_rn(x - __bfloat162float(hi));
        } else {
            sB[0][k][t] = __float2bfloat16_rn(0.0f);
            if (SPLIT == 2) sB[1][k][t] = __float2bfloat16_rn(0.0f);
        }
    }
    __syncthreads();
    fragment<accumulator, 16, 16, 16, float> c;
    fragment<matrix_a, 16, 16, 16, __mt_bfloat16, row_major> fa;
    fragment<matrix_b, 16, 16, 16, __mt_bfloat16, row_major> fb;
    fill_fragment(c, 0.0f);
#pragma unroll
    for (int k = 0; k < KW; k += 16) {
        load_matrix_sync(fa, sA[0] + k, KW);
        load_matrix_sync(fb, &sB[0][0][0] + k * 16, 16);
        mma_sync(c, fa, fb, c);
        if (SPLIT == 2) {
            load_matrix_sync(fb, &sB[1][0][0] + k * 16, 16);
            mma_sync(c, fa, fb, c);
        }
    }
    store_matrix_sync(sC[0], c, 16, mem_row_major);
    __syncthreads();
    const int chunk = blockIdx.y;
    for (int i = tid; i < 16 * T; i += 128) {
        const int r = i / T, t = i - r * T;
        part[((size_t) chunk * TMAX + t) * LR + r0 + r] = sC[r][t];
    }
}
__global__ void wmma_down_reduce(const float* __restrict__ part, float* __restrict__ lo, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= TMAX * LR) return;
    const int k = i / LR, row = i - k * LR;
    if (k >= T) return;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < 32; ++c) s += part[((size_t) c * TMAX + k) * LR + row];
    const float x = s / (float) HC;
    lo[i] = x / (1.0f + __expf(-x));
}

__global__ void flush_kernel(const uint4* __restrict__ p, size_t n4, float* __restrict__ out) {
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) out[0] = 1.0f;
}
__global__ void empty_kernel() {}

static uint32_t g_rng = 987654321u;
static uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }
static inline __mt_bfloat16 to_bf(float f) { return __float2bfloat16_rn(f); }

int main() {
    musaDeviceProp p; musaGetDeviceProperties(&p, 0);
    printf("device %s SMs=%d clock=%dMHz\n", p.name, p.multiProcessorCount, p.clockRate / 1000);
    const int T = 8;
    std::vector<uint16_t> hwd((size_t) LR * Dd), hwu((size_t) Dd * LR);
    for (auto& v : hwd) v = (uint16_t) ((rnd() & 0x007f) | 0x3c00);
    for (auto& v : hwu) v = (uint16_t) ((rnd() & 0x007f) | 0x3c00);
    std::vector<float> hwn(Dd), hR((size_t) T * Dd), hbo((size_t) T * N), hinj((size_t) T * HC), hrs((size_t) T * HC, 1.0f);
    for (auto& v : hwn) v = 0.5f + (rnd() % 1000) / 1000.0f;
    for (auto& v : hR) v = ((int) (rnd() % 2001) - 1000) / 1000.0f;
    for (auto& v : hbo) v = ((int) (rnd() % 2001) - 1000) / 1000.0f;
    for (auto& v : hinj) v = ((int) (rnd() % 2001) - 1000) / 1000.0f;
    // xn for down: R * wn * rs
    std::vector<float> hxn((size_t) T * Dd);
    for (int t = 0; t < T; ++t) for (int i = 0; i < Dd; ++i) hxn[(size_t) t * Dd + i] = hR[(size_t) t * Dd + i] * hwn[i];
    uint16_t *dwd, *dwu; float *dwn, *dR, *dRout, *dRout2, *dbo, *dinj, *drs, *dxn, *dlo, *dlo2, *dmix, *dmix2, *dpart;
    musaMalloc((void**) &dwd, (size_t) LR * Dd * 2); musaMalloc((void**) &dwu, (size_t) Dd * LR * 2);
    musaMemcpy(dwd, hwd.data(), (size_t) LR * Dd * 2, musaMemcpyHostToDevice);
    musaMemcpy(dwu, hwu.data(), (size_t) Dd * LR * 2, musaMemcpyHostToDevice);
    musaMalloc((void**) &dwn, Dd * 4); musaMemcpy(dwn, hwn.data(), Dd * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dR, hR.size() * 4); musaMemcpy(dR, hR.data(), hR.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dRout, hR.size() * 4); musaMalloc((void**) &dRout2, hR.size() * 4);
    musaMalloc((void**) &dbo, hbo.size() * 4); musaMemcpy(dbo, hbo.data(), hbo.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dinj, hinj.size() * 4); musaMemcpy(dinj, hinj.data(), hinj.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &drs, hrs.size() * 4); musaMemcpy(drs, hrs.data(), hrs.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dxn, hxn.size() * 4); musaMemcpy(dxn, hxn.data(), hxn.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dlo, (size_t) T * LR * 4); musaMalloc((void**) &dlo2, (size_t) T * LR * 4);
    musaMalloc((void**) &dmix, (size_t) T * N * 4); musaMalloc((void**) &dmix2, (size_t) T * N * 4);
    musaMalloc((void**) &dpart, (size_t) 32 * TMAX * LR * 4);
    musaStream_t st; musaStreamCreate(&st);
    Multi m{};
    for (int k = 0; k < T; ++k) {
        m.a[k].R = dR + (size_t) k * Dd; m.a[k].R_out = dRout + (size_t) k * Dd;
        m.a[k].bo = dbo + (size_t) k * N; m.a[k].inj = dinj + (size_t) k * HC;
        m.a[k].wn = dwn; m.a[k].wd = dwd; m.a[k].wu = dwu;
        m.a[k].lo = dlo + (size_t) k * LR; m.a[k].rs = drs + (size_t) k * HC;
        m.a[k].mixed = dmix + (size_t) k * N;
    }
    m.xn = dxn; m.part = dpart; m.T = T;
    size_t fl = 64ull << 20; uint4* fbuf; float* sink;
    musaMalloc((void**) &fbuf, fl); musaMemset(fbuf, 0x11, fl); musaMalloc((void**) &sink, 16);
    musaEvent_t e0, e1; musaEventCreate(&e0); musaEventCreate(&e1);
    double empty_ms = 0;
    auto time_arm = [&](const char* name, size_t bytes, auto launch) {
        launch(); musaStreamSynchronize(st);
        double sum = 0;
        const int iters = 40;
        for (int i = 0; i < iters; ++i) {
            flush_kernel<<<64, 256, 0, st>>>(fbuf, fl / 16, sink);
            musaEventRecord(e0, st); launch(); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms = 0; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        const double ms = sum / iters, net = ms - empty_ms;
        printf("  %-34s %8.2f us  net %8.2f us  %7.1f GB/s (net %.1f)\n", name, ms * 1000, net * 1000,
               (double) bytes / (ms / 1e3) / 1e9, (double) bytes / (net / 1e3) / 1e9);
        return ms;
    };
    empty_ms = time_arm("empty kernel", 0, [&] { empty_kernel<<<1, 1, 0, st>>>(); });
    printf("== down [320,10240]x8, 6.55 MB bf16 ==\n");
    time_arm("down ref split4 (160 blk)", (size_t) LR * Dd * 2, [&] {
        down_split_ref<<<dim3(DOWN_BLOCKS, 4), 256, 0, st>>>(m);
        down_reduce_ref<<<(TMAX * LR + 127) / 128, 128, 0, st>>>(m);
    });
    time_arm("wmma down SPLIT1 (640 blk+red)", (size_t) LR * Dd * 2, [&] {
        wmma_down_kernel<1><<<dim3(20, 32), 128, 0, st>>>((const __mt_bfloat16*) dwd, dxn, dpart, T);
        wmma_down_reduce<<<(TMAX * LR + 255) / 256, 256, 0, st>>>(dpart, dlo2, T);
    });
    time_arm("wmma down SPLIT2 (640 blk+red)", (size_t) LR * Dd * 2, [&] {
        wmma_down_kernel<2><<<dim3(20, 32), 128, 0, st>>>((const __mt_bfloat16*) dwd, dxn, dpart, T);
        wmma_down_reduce<<<(TMAX * LR + 255) / 256, 256, 0, st>>>(dpart, dlo2, T);
    });
    // accuracy of down: ref lo vs wmma lo
    {
        musaMemcpy(dlo, dlo2, 0, musaMemcpyDeviceToDevice);
        // recompute ref
        down_split_ref<<<dim3(DOWN_BLOCKS, 4), 256, 0, st>>>(m);
        down_reduce_ref<<<(TMAX * LR + 127) / 128, 128, 0, st>>>(m);
        wmma_down_kernel<1><<<dim3(20, 32), 128, 0, st>>>((const __mt_bfloat16*) dwd, dxn, dpart, T);
        wmma_down_reduce<<<(TMAX * LR + 255) / 256, 256, 0, st>>>(dpart, dlo2, T);
        musaStreamSynchronize(st);
        std::vector<float> a((size_t) T * LR), b((size_t) T * LR);
        musaMemcpy(a.data(), dlo, a.size() * 4, musaMemcpyDeviceToHost);
        musaMemcpy(b.data(), dlo2, b.size() * 4, musaMemcpyDeviceToHost);
        double mx = 0, sum = 0, amax = 0;
        for (size_t i = 0; i < a.size(); ++i) { const double d = std::fabs((double) a[i] - b[i]); mx = std::fmax(mx, d); sum += d; amax = std::fmax(amax, std::fabs((double) a[i])); }
        printf("  down accuracy: max|d| %.3g  mean|d| %.3g  max|lo| %.3g (rel max %.3g)\n", mx, sum / a.size(), amax, mx / (amax + 1e-30));
    }
    printf("== up [10240,320]x8, 6.55 MB bf16 ==\n");
    time_arm("up ref COLS16 (160 blk)", (size_t) Dd * LR * 2, [&] { up_ref_kernel<<<N / 16, 256, 0, st>>>(m); });
    time_arm("wmma up SPLIT1 (640 blk)", (size_t) Dd * LR * 2, [&] {
        wmma_up_kernel<1><<<N / 4, 128, 0, st>>>((const __mt_bfloat16*) dwu, dlo, dR, dRout2, dbo, dinj, dwn, drs, dmix2, T);
    });
    time_arm("wmma up SPLIT2 (640 blk)", (size_t) Dd * LR * 2, [&] {
        wmma_up_kernel<2><<<N / 4, 128, 0, st>>>((const __mt_bfloat16*) dwu, dlo, dR, dRout2, dbo, dinj, dwn, drs, dmix2, T);
    });
    {
        // accuracy: ref up (with dlo from ref down) vs wmma up split1 and split2
        up_ref_kernel<<<N / 16, 256, 0, st>>>(m);
        wmma_up_kernel<1><<<N / 4, 128, 0, st>>>((const __mt_bfloat16*) dwu, dlo, dR, dRout2, dbo, dinj, dwn, drs, dmix2, T);
        musaStreamSynchronize(st);
        std::vector<float> a((size_t) T * N), b((size_t) T * N);
        musaMemcpy(a.data(), dmix, a.size() * 4, musaMemcpyDeviceToHost);
        musaMemcpy(b.data(), dmix2, b.size() * 4, musaMemcpyDeviceToHost);
        double mx = 0, sum = 0, amax = 0; int big = 0;
        for (size_t i = 0; i < a.size(); ++i) { const double d = std::fabs((double) a[i] - b[i]); mx = std::fmax(mx, d); sum += d; amax = std::fmax(amax, std::fabs((double) a[i])); if (d > 1e-3) ++big; }
        printf("  up split1: max|d| %.3g  mean|d| %.3g  max|mixed| %.3g  maxrel %.3g  >1e-3: %d/%zu\n", mx, sum / a.size(), amax, mx / (amax + 1e-30), big, a.size());
        wmma_up_kernel<2><<<N / 4, 128, 0, st>>>((const __mt_bfloat16*) dwu, dlo, dR, dRout2, dbo, dinj, dwn, drs, dmix2, T);
        musaStreamSynchronize(st);
        musaMemcpy(b.data(), dmix2, b.size() * 4, musaMemcpyDeviceToHost);
        mx = 0; sum = 0; big = 0;
        for (size_t i = 0; i < a.size(); ++i) { const double d = std::fabs((double) a[i] - b[i]); mx = std::fmax(mx, d); sum += d; if (d > 1e-3) ++big; }
        printf("  up split2: max|d| %.3g  mean|d| %.3g  max|mixed| %.3g  maxrel %.3g  >1e-3: %d/%zu\n", mx, sum / a.size(), amax, mx / (amax + 1e-30), big, a.size());
    }
    return 0;
}
