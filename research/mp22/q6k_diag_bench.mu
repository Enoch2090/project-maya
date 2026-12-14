// Decomposition bench for the multi-column Q6_K GEMV on the output head: the engine kernel against copies with
// pieces removed (no compute / no weight loads / sync only), to locate the 46 GB/s limit.
// Build (from worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -DSTRATA_HAS_WMMA=0 -Iinclude -Iinclude/strata/musa_compat \
//       -I/usr/local/musa/include -Ithird_party/ggml -include include/strata/musa_compat/cuda_runtime.h -x musa \
//       research/mp22/q6k_diag_bench.mu -x none build-musa/libstrata_kernels.a build-musa/libstrata_mmq.a \
//       -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/q6kdiag
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/q6kdiag [n_out]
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
static constexpr int WARP = 32;
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, WARP);
    return x;
}
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    return (x[2 * i32] << 0) | (x[2 * i32 + 1] << 16);
}
struct W { int vi[2]; float d; const int8_t* scales; int bq8_offset; };
struct A { int u[2]; float d8[2]; };
__device__ __forceinline__ A loadact(const Q81Block* __restrict__ x, int bq8_offset, int iqs) {
    A a;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        a.u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        a.d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return a;
}
__device__ __forceinline__ float applya(const W& r, const A& a) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) s += a.d8[i] * (__dp4a(r.vi[i], a.u[i], 0) * r.scales[4 * i]);
    return r.d * s;
}
__device__ __forceinline__ W loadw(const Q6KBlock* __restrict__ w, int iqs, const int8_t* sbase) {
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
    r.scales = sbase + scale_offset;
    r.d = w->d;
    return r;
}
// MODE 0 full, 1 no-compute (loads only), 2 no-weight-loads (compute only), 3 sync-only
template<int MODE>
__launch_bounds__(128, 1)
__global__ void diag_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                            float* __restrict__ y, int n_in, int n_out, const int8_t* __restrict__ fake_scales) {
    constexpr int NCOLS = 8, ROWS = 4, WARPS = 4;
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * WARPS + warp) * ROWS;
    const int bpr = n_in / 256;
    const int x_stride = n_in / 32;
    extern __shared__ char shraw[];
    Q81Block* sh = reinterpret_cast<Q81Block*>(shraw);
    float s[ROWS][NCOLS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s[r][j] = 0.0f;
    int xi = 0;
    for (int k = lane; k < bpr * 32; k += WARP) {
        const int kbx = k / 32, kqs = k % 32;
        if (MODE == 3) {
            sh[threadIdx.x & 63].ds = make_half2(1.0f, 0.0f);
            __syncthreads(); __syncthreads();
            continue;
        }
        for (int i = (int) threadIdx.x; i < NCOLS * 8; i += WARPS * WARP) {
            const int col = i / 8, blk = i % 8;
            sh[i] = x[(size_t) col * x_stride + (size_t) kbx * 8 + blk];
        }
        __syncthreads();
        const int bq8 = 4 * (kqs / 16) + (kqs % 16) / 8;
        A a[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) a[j] = loadact(sh + j * 8, bq8, kqs);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (row0 + r >= n_out) continue;
            if (MODE == 2) {
                W wv;
                wv.vi[0] = (lane * 2654435761u + kbx * 97u + r * 13u) ^ 0x1234567;
                wv.vi[1] = (lane * 40503u + kbx * 31u + r * 7u) ^ 0x7654321;
                wv.d = 0.5f;
                wv.scales = fake_scales + (lane & 7);
                wv.bq8_offset = bq8;
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) s[r][j] += applya(wv, a[j]);
            } else {
                const W wv = loadw(w + (size_t) (row0 + r) * bpr + kbx, kqs, w[(size_t) (row0 + r) * bpr + kbx].scales);
                if (MODE == 1) {
                    xi ^= wv.vi[0] ^ wv.vi[1] ^ a[0].u[0] ^ a[0].u[1];
                    xi ^= (int) __float_as_uint(a[0].d8[0]) ^ (int) __float_as_uint(a[0].d8[1]);
                } else {
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) s[r][j] += applya(wv, a[j]);
                }
            }
        }
        __syncthreads();
    }
    if (MODE == 1) {
        if (xi == 0x7fffffff) y[0] = 1.0f;
        return;
    }
    if (MODE == 3) return;
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            s[r][j] = warp_sum(s[r][j]);
            if (lane == 0 && row0 + r < n_out) y[(size_t) j * n_out + row0 + r] = s[r][j];
        }
}
__global__ void empty_kernel() {}
static uint32_t g_rng = 123456789u;
static uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }
int main(int argc, char** argv) {
    int n_in = 2560, n_out = argc > 1 ? atoi(argv[1]) : 10240, ncols = 8;
    if (argc > 1 && !strcmp(argv[1], "head")) n_out = 248320;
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
    uint8_t* dw; float *dx, *dy; int8_t* dsc;
    musaMalloc((void**) &dw, wb); musaMemcpy(dw, hw, wb, musaMemcpyHostToDevice); free(hw);
    std::vector<float> hx((size_t) n_in * ncols);
    for (auto& v : hx) v = ((int) (rnd() % 2001) - 1000) / 500.0f;
    musaMalloc((void**) &dx, hx.size() * 4); musaMemcpy(dx, hx.data(), hx.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dy, (size_t) n_out * ncols * 4);
    musaMalloc((void**) &dsc, 256); musaMemset(dsc, 1, 256);
    uint8_t* xq; musaMalloc((void**) &xq, (size_t) n_in / 32 * 36 * ncols);
    musaStream_t st; musaStreamCreate(&st);
    strata::kernels::native_quantize_q8_1(dx, xq, n_in, ncols, st);
    const int iters = n_out > 50000 ? 8 : 30;
    size_t fl = 64ull << 20; uint4* fbuf; float* sink;
    musaMalloc((void**) &fbuf, fl); musaMemset(fbuf, 0x11, fl); musaMalloc((void**) &sink, 16);
    musaEvent_t e0, e1; musaEventCreate(&e0); musaEventCreate(&e1);
    auto time_arm = [&](const char* name, auto launch, int it) {
        launch(); musaStreamSynchronize(st);
        double sum = 0;
        for (int i = 0; i < it; ++i) {
            // flush the 24 MB L2 with a 64 MB memset before every timed launch
            musaMemsetAsync(fbuf, 0x11 + i, fl, st);
            musaEventRecord(e0, st); launch(); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms = 0; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        const double ms = sum / it;
        printf("  %-28s %8.3f ms  %7.1f GB/s  %.2f cyc/warp-instr-est\n", name, ms, (double) wb / (ms / 1e3) / 1e9, ms * 1e-3 * 1.79e9 * 48 / 62.0e6);
        return ms;
    };
    const int nblk = n_out / 16;
    const size_t shb = sizeof(Q81Block) * 64;
    time_arm("empty kernel (overhead)", [&] { empty_kernel<<<1, 1, 0, st>>>(); }, iters);
    time_arm("MODE 0 full (engine copy)", [&] { diag_kernel<0><<<nblk, 128, shb, st>>>((const Q6KBlock*) dw, (const Q81Block*) xq, dy, n_in, n_out, dsc); }, iters);
    time_arm("MODE 1 no compute", [&] { diag_kernel<1><<<nblk, 128, shb, st>>>((const Q6KBlock*) dw, (const Q81Block*) xq, dy, n_in, n_out, dsc); }, iters);
    time_arm("MODE 2 no weight loads", [&] { diag_kernel<2><<<nblk, 128, shb, st>>>((const Q6KBlock*) dw, (const Q81Block*) xq, dy, n_in, n_out, dsc); }, iters);
    time_arm("MODE 3 sync only", [&] { diag_kernel<3><<<nblk, 128, shb, st>>>((const Q6KBlock*) dw, (const Q81Block*) xq, dy, n_in, n_out, dsc); }, iters);
    return 0;
}
