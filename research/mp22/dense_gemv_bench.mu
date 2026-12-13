// Standalone bench for the decode's multi-column dense GEMV (Q6_K weights, 8 columns), the engine's shape:
// 10240 rows of a 2560-value row, four rows a warp, eight columns sharing one activation load.  The pass moves
// 2.33 GB a token in the engine and takes 6.67 ms - 350 GB/s against this card's 748 streaming.
//   mcc -O3 -std=c++17 --cuda-gpu-arch=mp_22 -I include/strata/musa_compat -I /usr/local/musa/include \
//       -I third_party/ggml -I include -x musa dense_gemv_bench.mu -L/usr/local/musa/lib -lmusart -o /tmp/dg && /tmp/dg
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include <musa_runtime.h>
#include <cstdio>

#define ggml_cuda_dp4a(a, b, c) __dp4a((a), (b), (c))
static const int NROWS = 10240, NEMB = 2560, NCOL = 8, WARPS = 8, T = 32, DIV = 256, KBY = 8;

__device__ __forceinline__ int q6k_bq8off(int iqs) { return 4 * (iqs / 16) + (iqs % 16) / 8; }

// the engine's multi-column loop, Q6_K only: one weight fragment a (row, k), shared by all eight columns
__global__ void __launch_bounds__(WARPS * 32, 1) gemv_multi(const block_q6_K* __restrict__ w,
                                                           const block_q8_1* __restrict__ x, float* __restrict__ y) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * WARPS + warp) * 4;
    const int bpr = NEMB / DIV, xstride = NEMB / 32;
    float s[4][NCOL];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int j = 0; j < NCOL; ++j) s[r][j] = 0.0f;
    for (int k = lane; k < bpr * T; k += 32) {
        const int kbx = k / T, kqs = k % T;
        const int bq8 = q6k_bq8off(kqs);
        int u[NCOL][2];
        float d8[NCOL][2];
#pragma unroll
        for (int j = 0; j < NCOL; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const block_q8_1* q = x + (size_t) j * xstride + kbx * KBY + bq8 + 2 * i;
                u[j][i] = reinterpret_cast<const int*>(q->qs)[kqs % 8];
                d8[j][i] = __low2float(q->ds);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const block_q6_K* wr = w + (size_t) (row0 + r) * bpr + kbx;
            const int scale_off = 8 * (kqs / 16) + (kqs % 16) / 4;
            const int vh_shift = 2 * ((kqs % 16) / 8);
            const int vl = reinterpret_cast<const int*>(wr->ql)[kqs / 2 + (kqs % 2) * 64];
            const int vh = reinterpret_cast<const int*>(wr->qh)[8 * (kqs / 16) + kqs % 8] >> vh_shift;
            int vi[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
                const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
                vi[i] = __vsubss4(vil | vih, 0x20202020);
            }
            const int8_t* sc = wr->scales + scale_off;
#pragma unroll
            for (int j = 0; j < NCOL; ++j) {
                float t = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) t += d8[j][i] * (ggml_cuda_dp4a(vi[i], u[j][i], 0) * sc[4 * i]);
                s[r][j] += __half2float(wr->d) * t;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int j = 0; j < NCOL; ++j) {
            float v = s[r][j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) y[(size_t) j * NROWS + row0 + r] = v;
        }
}

// the same traffic with the dot replaced by a byte sum: the pattern's ceiling
__global__ void __launch_bounds__(WARPS * 32, 1) gemv_loads(const block_q6_K* __restrict__ w, float* __restrict__ y) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * WARPS + warp) * 4;
    const int bpr = NEMB / DIV;
    int acc = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint4* row = (const uint4*) (w + (size_t) (row0 + r) * bpr);
        for (int i = lane; i < bpr * (int) sizeof(block_q6_K) / 16; i += 32) {
            const uint4 v = row[i];
            acc ^= (int) (v.x ^ v.y ^ v.z ^ v.w);
        }
    }
    if (acc == 1234567) y[0] = (float) acc;
}

int main() {
    const size_t wb = (size_t) NROWS * (NEMB / DIV) * sizeof(block_q6_K);
    const size_t xb = (size_t) NCOL * (NEMB / 32) * sizeof(block_q8_1);
    block_q6_K* w = nullptr; block_q8_1* x = nullptr; float* y = nullptr;
    musaMalloc((void**) &w, wb); musaMemset(w, 0x5a, wb);
    musaMalloc((void**) &x, xb); musaMemset(x, 0x11, xb);
    musaMalloc((void**) &y, (size_t) NCOL * NROWS * 4);
    musaEvent_t a, b; musaEventCreate(&a); musaEventCreate(&b);
    const dim3 g(NROWS / (WARPS * 4));
    auto bench = [&](const char* name, auto launch) {
        (void) musaDeviceSynchronize();
        for (int i = 0; i < 3; ++i) launch();
        (void) musaDeviceSynchronize();
        musaEventRecord(a, nullptr);
        const int it = 20;
        for (int i = 0; i < it; ++i) launch();
        musaEventRecord(b, nullptr); musaEventSynchronize(b);
        float ms = 0; musaEventElapsedTime(&ms, a, b);
        printf("%-16s %7.1f GB/s   (%.2f ms a pass over %.2f GB)\n", name,
               (double) wb * it / (ms / 1e3) / 1e9, ms / it, (double) wb / 1e9);
    };
    bench("loads only", [&] { gemv_loads<<<g, WARPS * 32>>>(w, y); });
    bench("real gemv",  [&] { gemv_multi<<<g, WARPS * 32>>>(w, x, y); });
    musaFree(w); musaFree(x); musaFree(y);
    return 0;
}
