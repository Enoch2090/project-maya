// Kernel-level bench for the multi-column Q6_K GEMV: the engine's own kernel (linked from the archive) against
// variants of the same mapping.  The Q6_K traits below are a verbatim copy of Q6KTraits in
// src/kernels/cuda/native_mmvq.cu; every candidate's output is compared against the engine's for bit-exactness.
// Build (from the worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -DSTRATA_HAS_WMMA=0 \
//       -Iinclude -Iinclude/strata/musa_compat -I/usr/local/musa/include -Ithird_party/ggml \
//       -include include/strata/musa_compat/cuda_runtime.h -x musa research/mp22/q6k_kernel_bench.mu -x none \
//       build-musa/libstrata_kernels.a build-musa/libstrata_mmq.a -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/q6kbench
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/q6kbench [head|qkv|gate|out]
#include <musa_fp16.h>
#include <musa_runtime.h>
#include "strata/kernels/native_mmvq.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Q6KBlock { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; };
struct Q81Block { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q6KBlock) == 210 && sizeof(Q81Block) == 36);
static constexpr int WARP = 32;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset, WARP);
    return x;
}
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    return (x[2 * i32] << 0) | (x[2 * i32 + 1] << 16);
}
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8;
    static constexpr bool share_act = true;
    __device__ static int kqs(int tid) { return tid % 32; }
    __device__ static int bq8off(int iqs) { return 4 * (iqs / 16) + (iqs % 16) / 8; }
    struct W { int vi[2]; float d; const int8_t* scales; int bq8_offset; };
    struct A { int u[2]; float d8[2]; };
    __device__ static A loadact(const Q81Block* __restrict__ x, int bq8_offset, int iqs) {
        A a;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            a.u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
            a.d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
        }
        return a;
    }
    __device__ static float applya(const W& r, const A& a) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) s += a.d8[i] * (__dp4a(r.vi[i], a.u[i], 0) * r.scales[4 * i]);
        return r.d * s;
    }
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        const int vl = load_int_b2(w->ql, iqs);
        const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            r.vi[i] = __vsubss4(vil | vih, 0x20202020);
        }
        r.scales = w->scales + scale_offset;
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        return applya(r, loadact(x, r.bq8_offset, iqs));
    }
};

// SMEM=true: the engine's multi_rows layout (stage the NCOLS*KBY activation blocks in shared memory once an
// iteration; ROWS rows a warp, NW warps a block).  SMEM=false: the multi_row layout (activation read directly
// from global/L1, no barrier).  MINB is the launch_bounds min blocks per SM.
template<int NCOLS, int NW, int ROWS, int MINB, bool SMEM, bool PREFETCH, bool CHECK>
__launch_bounds__(NW * WARP, MINB)
__global__ void cand_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                            float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * NW + warp) * ROWS;
    const int blocks_per_row = n_in / 256;
    const int x_stride = n_in / 32;
    float s[ROWS][NCOLS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s[r][j] = 0.0f;
    extern __shared__ char shraw[];
    Q81Block* sh = reinterpret_cast<Q81Block*>(shraw);
    for (int k = lane; k < blocks_per_row * 32; k += WARP) {
        const int kbx = k / 32;
        const int kqs = k % 32;
        if (SMEM) {
            for (int i = (int) threadIdx.x; i < NCOLS * 8; i += NW * WARP) {
                const int col = i / 8, blk = i % 8;
                sh[i] = x[(size_t) col * x_stride + (size_t) kbx * 8 + blk];
            }
            __syncthreads();
        }
        const int bq8 = 4 * (kqs / 16) + (kqs % 16) / 8;
        typename Q6KTraits::A a[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
            a[j] = SMEM ? Q6KTraits::loadact(sh + j * 8, bq8, kqs)
                        : Q6KTraits::loadact(x + (size_t) j * x_stride + (size_t) kbx * 8, bq8, kqs);
        if (PREFETCH) {
            typename Q6KTraits::W wv[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
                if (!CHECK || row0 + r < n_out) wv[r] = Q6KTraits::load(w + (size_t) (row0 + r) * blocks_per_row + kbx, kqs);
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
                if (!CHECK || row0 + r < n_out)
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) s[r][j] += Q6KTraits::applya(wv[r], a[j]);
        } else {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (CHECK && row0 + r >= n_out) continue;
                const typename Q6KTraits::W wv = Q6KTraits::load(w + (size_t) (row0 + r) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) s[r][j] += Q6KTraits::applya(wv, a[j]);
            }
        }
        if (SMEM) __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            s[r][j] = warp_sum(s[r][j]);
            if (lane == 0 && (!CHECK || row0 + r < n_out)) y[(size_t) j * n_out + row0 + r] = s[r][j];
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

static uint32_t g_rng = 123456789u;
static uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }

int main(int argc, char** argv) {
    musaDeviceProp p; musaGetDeviceProperties(&p, 0);
    printf("device %s SMs=%d maxThreadsPerSM=%d maxBlocksPerSM=%d regsPerSM=%d smemPerSM=%zu clock=%dMHz\n",
           p.name, p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.maxBlocksPerMultiProcessor,
           p.regsPerMultiprocessor, p.sharedMemPerMultiprocessor, p.clockRate / 1000);
    const char* which = argc > 1 ? argv[1] : "head";
    int n_in = 2560, n_out = 248320, ncols = 8;
    if (!strcmp(which, "qkv")) { n_in = 2560; n_out = 10240; }
    else if (!strcmp(which, "gate")) { n_in = 2560; n_out = 6144; }
    else if (!strcmp(which, "out")) { n_in = 6144; n_out = 2560; }
    const size_t wb = (size_t) (n_in / 256) * 210 * (size_t) n_out;
    uint8_t* hw = (uint8_t*) malloc(wb);
    for (size_t b = 0; b < wb / 210; ++b) {
        uint8_t* q = hw + b * 210;
        for (int i = 0; i < 128; ++i) q[i] = (uint8_t) rnd();
        for (int i = 0; i < 64; ++i) q[128 + i] = (uint8_t) rnd();
        for (int i = 0; i < 16; ++i) q[192 + i] = (uint8_t) rnd();
        const uint16_t d = (uint16_t) (0x2c00 + (rnd() & 0x0fff));
        memcpy(q + 208, &d, 2);
    }
    uint8_t* dw = nullptr; float* dx = nullptr; float* dy = nullptr;
    musaMalloc((void**) &dw, wb);
    musaMemcpy(dw, hw, wb, musaMemcpyHostToDevice);
    free(hw);
    std::vector<float> hx((size_t) n_in * ncols);
    for (auto& v : hx) v = ((int) (rnd() % 2001) - 1000) / 500.0f;
    musaMalloc((void**) &dx, hx.size() * 4);
    musaMemcpy(dx, hx.data(), hx.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dy, (size_t) n_out * ncols * 4);
    uint8_t* xq = nullptr;
    musaMalloc((void**) &xq, (size_t) n_in / 32 * 36 * ncols);
    musaStream_t st; musaStreamCreate(&st);
    strata::kernels::native_quantize_q8_1(dx, xq, n_in, ncols, st);
    strata::kernels::native_mmvq(14, dw, xq, dy, n_in, n_out, ncols, st);
    if (musaStreamSynchronize(st) != musaSuccess) { printf("sync fail\n"); return 1; }
    std::vector<float> yref((size_t) n_out * ncols);
    musaMemcpy(yref.data(), dy, yref.size() * 4, musaMemcpyDeviceToHost);

    // L2 flush buffer (64 MB) and a sink
    size_t fl = 64ull << 20;
    uint4* fbuf = nullptr; float* sink = nullptr;
    musaMalloc((void**) &fbuf, fl); musaMemset(fbuf, 0x11, fl);
    musaMalloc((void**) &sink, 16);
    musaEvent_t e0, e1; musaEventCreate(&e0); musaEventCreate(&e1);
    auto time_arm = [&](const char* name, auto launch, int iters) {
        launch();
        musaStreamSynchronize(st);
        double sum = 0.0;
        for (int i = 0; i < iters; ++i) {
            flush_kernel<<<64, 256, 0, st>>>(fbuf, fl / 16, sink);
            musaEventRecord(e0, st);
            launch();
            musaEventRecord(e1, st);
            musaEventSynchronize(e1);
            float ms = 0; musaEventElapsedTime(&ms, e0, e1);
            sum += ms;
        }
        const double ms = sum / iters;
        printf("  %-42s %8.3f ms  %7.1f GB/s\n", name, ms, (double) wb / (ms / 1e3) / 1e9);
        return ms;
    };
    auto check = [&](const char* name) {
        std::vector<float> y((size_t) n_out * ncols);
        musaMemcpy(y.data(), dy, y.size() * 4, musaMemcpyDeviceToHost);
        int bad = 0, nan = 0; double mx = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            if (y[i] != yref[i]) { ++bad; if (!std::isfinite(y[i])) ++nan; }
            const double d = std::fabs((double) y[i] - (double) yref[i]);
            if (d > mx) mx = d;
        }
        printf("  %-42s bitwise-diff %d/%zu  max|diff| %.3g  nan %d\n", name, bad, y.size(), mx, nan);
    };
    printf("shape %s: n_in %d n_out %d ncols %d weights %.1f MB\n", which, n_in, n_out, ncols, wb / 1e6);
    const int iters = n_out > 50000 ? 8 : 25;
    time_arm("engine native_mmvq (current)", [&] {
        strata::kernels::native_mmvq(14, dw, xq, dy, n_in, n_out, ncols, st);
    }, iters);
    check("engine native_mmvq");
    auto run_cand = [&](const char* name, auto launch) {
        musaMemset(dy, 0, (size_t) n_out * ncols * 4);
        launch();
        check(name);
        time_arm(name, launch, iters);
    };
    const Q6KBlock* W = (const Q6KBlock*) dw;
    const Q81Block* X = (const Q81Block*) xq;
    const size_t shb = sizeof(Q81Block) * 64;
    // --- smem variants: rows/warp, warps/block, launch_bounds min blocks, prefetch, bounds check
    run_cand("smem NW4 R4 minb1   (engine copy)", [&] { cand_kernel<8, 4, 4, 1, true, false, true><<<(n_out + 15) / 16, 128, shb, st>>>(W, X, dy, n_in, n_out); });
    run_cand("smem NW4 R4 minb1   nopref", [&] { cand_kernel<8, 4, 4, 1, true, false, false><<<n_out / 16, 128, shb, st>>>(W, X, dy, n_in, n_out); });
    run_cand("smem NW4 R4 minb4   nopref", [&] { cand_kernel<8, 4, 4, 4, true, false, false><<<n_out / 16, 128, shb, st>>>(W, X, dy, n_in, n_out); });
    run_cand("smem NW4 R4 minb8   nopref", [&] { cand_kernel<8, 4, 4, 8, true, false, false><<<n_out / 16, 128, shb, st>>>(W, X, dy, n_in, n_out); });
    run_cand("smem NW4 R4 minb16  nopref", [&] { cand_kernel<8, 4, 4, 16, true, false, false><<<n_out / 16, 128, shb, st>>>(W, X, dy, n_in, n_out); });
    run_cand("smem NW4 R4 minb4   prefetch", [&] { cand_kernel<8, 4, 4, 4, true, true, false><<<n_out / 16, 128, shb, st>>>(W, X, dy, n_in, n_out); });
    run_cand("smem NW4 R2 minb4   nopref", [&] { cand_kernel<8, 4, 2, 4, true, false, false><<<n_out / 8, 128, shb, st>>>(W, X, dy, n_in, n_out); });
    run_cand("smem NW4 R8 minb4   nopref", [&] { cand_kernel<8, 4, 8, 4, true, false, false><<<n_out / 32, 128, shb, st>>>(W, X, dy, n_in, n_out); });
    run_cand("smem NW8 R4 minb2   nopref", [&] { cand_kernel<8, 8, 4, 2, true, false, false><<<n_out / 32, 256, shb, st>>>(W, X, dy, n_in, n_out); });
    run_cand("smem NW8 R4 minb4   nopref", [&] { cand_kernel<8, 8, 4, 4, true, false, false><<<n_out / 32, 256, shb, st>>>(W, X, dy, n_in, n_out); });
    run_cand("smem NW16 R4 minb2  nopref", [&] { cand_kernel<8, 16, 4, 2, true, false, false><<<n_out / 64, 512, shb, st>>>(W, X, dy, n_in, n_out); });
    run_cand("global NW4 R4 minb1 nopref", [&] { cand_kernel<8, 4, 4, 1, false, false, false><<<n_out / 16, 128, 0, st>>>(W, X, dy, n_in, n_out); });
    run_cand("global NW4 R4 minb4 nopref", [&] { cand_kernel<8, 4, 4, 4, false, false, false><<<n_out / 16, 128, 0, st>>>(W, X, dy, n_in, n_out); });
    run_cand("global NW4 R2 minb4 nopref", [&] { cand_kernel<8, 4, 2, 4, false, false, false><<<n_out / 8, 128, 0, st>>>(W, X, dy, n_in, n_out); });
    run_cand("global NW4 R1 minb4 nopref", [&] { cand_kernel<8, 4, 1, 4, false, false, false><<<n_out / 4, 128, 0, st>>>(W, X, dy, n_in, n_out); });
    // --- pure streaming read of the same weight bytes, as the roofline for this size
    auto time_stream = [&](const char* name, int blocks, int threads) {
        const size_t n4 = wb / 16;
        auto launch = [&] { stream_read_kernel<<<blocks, threads, 0, st>>>((const uint4*) dw, n4, sink); };
        launch(); musaStreamSynchronize(st);
        double sum = 0;
        for (int i = 0; i < iters; ++i) {
            flush_kernel<<<64, 256, 0, st>>>(fbuf, fl / 16, sink);
            musaEventRecord(e0, st); launch(); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms = 0; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        const double ms = sum / iters;
        printf("  %-42s %8.3f ms  %7.1f GB/s\n", name, ms, (double) wb / (ms / 1e3) / 1e9);
    };
    time_stream("stream_read 320x128", 320, 128);
    time_stream("stream_read 1280x128", 1280, 128);
    time_stream("stream_read 2560x256", 2560, 256);
    return 0;
}
