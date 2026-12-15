// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. See docs/native-mmvq.md for exact scope.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <cstdlib>
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/kernels/dp4a.hpp"   // sm_60: __dp4a -> the vmad fallback

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QUANT_THREADS = 256;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q20Block {
    half d;
    uint8_t qs[16];
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q40Block {
    half d;
    uint8_t qs[16];
};
struct Q50Block {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    }
    return x;
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_quantize_q8_1_kernel(const float* __restrict__ x,
                                           Q81Block* __restrict__ y, int n_in) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = fminf(amax / 127.0f, 65504.0f);   // finite in FP16 (Strata #1448); below that nothing changes
    const int8_t q = amax == 0.0f ? 0 : fmaxf(-127.0f, fminf(127.0f, roundf(xi / d)));
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = __dp4a(v0i, u[2 * i], __dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = __dp4a(0x01010101, u[2 * i], __dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, sc, m, bq5->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q5_k_mmvq_kernel(const Q5KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
// The weight block is only 2-byte aligned, so qs is intentionally loaded as
// int16_t, unlike the naturally 4-byte aligned activation codes.
__device__ __forceinline__ float q2_q8_dot(const Q20Block* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const float d2 = w->d;
    const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
    const Q81Block* chunk = x + iqs;
    const int* q8 = reinterpret_cast<const int*>(chunk->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = q8[j * 2];
        const int v = q8[j * 2 + 1];
        const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
        const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = __dp4a(u, qx, sumi);
        sumi = __dp4a(v, qy, sumi);
    }
    const float d8 = __low2float(chunk->ds);
    return d2 * d8 * sumi;
}

// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
// Preserve the same outer accumulation and cross-warp reduction as the oracle.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q2_0_mmvq_kernel(const Q20Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Q3_K's 110-byte stride gives alternate blocks only two-byte alignment.
// Preserve the pinned helper's pair of 16-bit loads and little-endian combine.
__device__ __forceinline__ unsigned mmvq_udot(unsigned a, unsigned b, unsigned c) {
#if defined(STRATA_USE_MUSA)
    return __musa_dot8_u32(a, b, c);
#else
    unsigned r = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) r += (unsigned) ((a >> (8 * i)) & 0xffu) * (unsigned) ((b >> (8 * i)) & 0xffu);
    return r;
#endif
}

__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
#if defined(STRATA_USE_MUSA)
    int value = __ldg(&x[2 * i32]) << 0;
    value |= __ldg(&x[2 * i32 + 1]) << 16;
    return value;
#else
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
#endif
}

__device__ __forceinline__ float q3_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const uint8_t* __restrict__ scales,
                                              int scale_offset, float d3,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % 8;
        const int sc_shift_low = 4 * (isc / 8);
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
        const int isc_high = isc % 4;
        const int sc_shift_high = 2 * (isc / 4);
        const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf += d8[i] * (__dp4a(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}

__device__ __forceinline__ float q3_q8_dot(const Q3KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = w->d;
    const int vl = load_int_b2(w->qs, iqs);
    const int vh = ~load_int_b2(w->hmask, iqs % 8) >> bq8_offset;
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + i].ds);
    }
    return q3_q8_dot_impl(vl, vh, u, w->scales, scale_offset, d, d8);
}

// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q3_k_mmvq_kernel(const Q3KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The pinned nonlinear IQ4 codebook and its CUDA two-stage byte lookup. The
// explicit alignment satisfies the four 32-bit table loads; values are unchanged.
__device__ __align__(4) int8_t iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock,
// computes integer dot products, applies signed scale in the integer domain,
// then multiplies the two half scales and integer sum in the original order.
__device__ __forceinline__ float iq4_xs_q8_dot(const IQ4XSBlock* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const int2 v = iq4_table_lookup(aux_q4);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = __dp4a(v.x, u0, sumi);
        sumi = __dp4a(v.y, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(w->d) * __low2float(x[iqs / 4].ds);
    return d * sumi;
}

// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_iq4_xs_mmvq_kernel(const IQ4XSBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q4_q8_dot_impl(
    const int* __restrict__ v, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm4,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = __dp4a(v1i, u[2 * i + 1], __dp4a(v0i, u[2 * i], 0));
        const int dot2 = __dp4a(0x01010101, u[2 * i + 1], __dp4a(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q4_q8_dot(const Q4KBlock* __restrict__ bq4,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, sc, m, bq4->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q4_k_mmvq_kernel(const Q4KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const int8_t* __restrict__ scales,
                                              float d, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (__dp4a(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Q6_K with SIXTEEN bytes a lane (measured: four bytes a lane tops out at 127 GB/s on this card, sixteen
// reaches 483).  Eight lanes cover one super-block: a lane owns the dot calls 4c..4c+3, so the uint4 at
// ql + 16c IS its four `vl` ints (one load instead of four), and the uint4 at qh + 16*((c>>2)*2 + (c>>1)&1) is
// their four `vh` ints.  vh_shift, bq8_offset and the scale pair are one per chunk of four calls.
// Index arithmetic is exactly vec_dot_q6_K_q8_1's: iqs = 4c + j, bq8_offset = 4*(iqs/16) + (iqs%16)/8,
// scale_offset = 8*(iqs/16) + (iqs%16)/4, vh_shift = 2*((iqs%16)/8), u[i] = int (iqs%8) of block bq8+2i.
__global__ void __launch_bounds__(WARPS * WARP, 1) native_q6k_wide_kernel(
        const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y, int n_out,
        int blocks_per_row) {
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int row = int(blockIdx.x) * WARPS + warp;
    if (row >= n_out) return;
    const Q6KBlock* wr = w + (std::size_t) row * blocks_per_row;
    const int c = lane & 7, sub = lane >> 3;
    const int qh_chunk = (c >> 2) * 2 + (c & 1);   // idx 0..3,4..7,0..3,4..7,8..11,12..15,8..11,12..15
    const int shift = 2 * ((c >> 1) & 1);
    const int bq8 = 4 * (c >> 2) + ((c >> 1) & 1);
    const int sc_off = 8 * (c >> 2) + (c & 3);
    float s = 0.f;
    for (int base = 0; base < blocks_per_row; base += WARPS) {
        const int b = base + sub;
        if (b >= blocks_per_row) continue;
        const Q6KBlock* B = wr + b;
        const uint4 ql4 = *((const uint4*) ((const unsigned char*) B->ql + 16 * c));
        const uint4 qh4 = *((const uint4*) ((const unsigned char*) B->qh + 16 * qh_chunk));
        const int vl[4] = {(int) ql4.x, (int) ql4.y, (int) ql4.z, (int) ql4.w};
        const int vh[4] = {(int) qh4.x >> shift, (int) qh4.y >> shift, (int) qh4.z >> shift, (int) qh4.w >> shift};
        const int8_t* sc = B->scales + sc_off;
        const Q81Block* xb = x + (std::size_t) b * 8;
        const float d8a = __low2float(xb[bq8 + 0].ds);
        const float d8b = __low2float(xb[bq8 + 2].ds);
        float bs = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = ((const int*) xb[bq8 + 0].qs)[(4 * c + j) & 7];
            const int u1 = ((const int*) xb[bq8 + 2].qs)[(4 * c + j) & 7];
            const int vil = vl[j] & 0x0f0f0f0f;
            const int vih = (vh[j] << 4) & 0x30303030;
            const int vi = __vsubss4(vil | vih, 0x20202020);
            const int vil2 = (vl[j] >> 4) & 0x0f0f0f0f;
            const int vih2 = ((vh[j] >> 4) << 4) & 0x30303030;
            const int vi2 = __vsubss4(vil2 | vih2, 0x20202020);
            bs += d8a * (__dp4a(vi, u0, 0) * sc[0]) + d8b * (__dp4a(vi2, u1, 0) * sc[4]);
        }
        s += __half2float(B->d) * bs;
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// One warp a row, four rows a block: no shared memory and no __syncthreads, so the reduction is a warp
// shuffle and each lane issues the whole row's loads itself.  Used for ncols == 1 (decode).
template<typename F>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_mmvq_row_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                       float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row = int(blockIdx.x) * WARPS + warp;
    if (row >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const typename F::Block* wr = w + (std::size_t) row * blocks_per_row;
    float s = 0.0f;
    for (int k = lane; k < blocks_per_row * F::T; k += WARP) {
        const int kbx = k / F::T;
        const int kqs = F::kqs(k % F::T);
        const typename F::W wv = F::load(wr + kbx, kqs);
        s += F::apply(wv, x + (std::size_t) kbx * F::KBY, kqs);
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly
// as the pinned CUDA dot does; a signed-integer code substitution would differ.
__device__ __forceinline__ float small_q8_dot(const Q40Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = __dp4a(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = __dp4a(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 4 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q50Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = __dp4a(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = __dp4a(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 8 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q80Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#if defined(STRATA_USE_MUSA)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned va = (unsigned) load_int_b2(w->qs, iqs + i) ^ 0x80808080u;
        const unsigned ub = (unsigned) reinterpret_cast<const int*>(x->qs)[iqs + i] ^ 0x80808080u;
        const int sva = (int) mmvq_udot(va, 0x01010101u, 0u) - 512;
        const int sub = (int) mmvq_udot(ub, 0x01010101u, 0u) - 512;
        sumi += (int) mmvq_udot(va, ub, 0u) - 128 * (sva + sub) - 65536;
    }
    const uint16_t dw16 = __ldg(reinterpret_cast<const uint16_t*>(&w->d));
    const float d0 = __half2float(*reinterpret_cast<const __half*>(&dw16));
#else
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = __dp4a(v, u, sumi);
    }
    const float d0 = w->d;
#endif
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

__device__ __forceinline__ float small_q8_dot(const IQ4NLBlock* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        sumi = __dp4a(v.x, q8[i], sumi);
        sumi = __dp4a(v.y, q8[i + 4], sumi);
    }
    const float d = __half2float(w->d) * __low2float(x->ds);
    return d * sumi;
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template<typename Weight, int Qi, bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_small_mmvq_kernel(const Weight* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// ============================ plan v0.3 P3: ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by bench/micro/native_mmvq_multi.cpp). The ncols = 1 kernels are untouched.
constexpr int MAX_NCOLS = 8;

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q5_q8_dot_impl(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q4_q8_dot_impl(r.v, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    __device__ static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
            const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = __dp4a(q8[j * 2], r.qx[j], sumi);
            sumi = __dp4a(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return r.d2 * d8 * sumi;
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        r.vl = load_int_b2(w->qs, iqs);
        r.vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    static constexpr bool fast_q6k = true;   // has a dedicated kernel (native_q6k_fast_kernel)
    // The multi-column kernel can hand one loaded activation slice to several ROWS: the weights differ per row
    // but the activations do not, and re-reading them per row is what took it to 33 GB/s at seven columns.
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
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = __dp4a(r.v[j].x, u0, sumi);
            sumi = __dp4a(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(x[iqs / 4].ds);
        return d * sumi;
    }
};
// The four 32-element formats: `load` keeps the block pointer (their decode is a few integer ops) and `apply` is
// the unchanged small_q8_dot. Their per-column cost is small; the win above is for the K and IQ formats.
template<typename Weight, int Qi>
struct SmallTraits {
    using Block = Weight;
    static constexpr int DIV = 32, T = Qi / 2, KBY = 1, BPI = 2 * WARPS * WARP / Qi;
    __device__ static int kqs(int tid) { return 2 * (tid % (Qi / 2)); }
    struct W { const Weight* w; };
    __device__ static W load(const Block* __restrict__ w, int) { return W{w}; }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int k) { return small_q8_dot(r.w, x, k); }
};

// IQ4_NL with the weight block decoded ONCE for all columns (the min-variant of SmallTraits' small_q8_dot).
// `small_q8_dot` re-reads and re-decodes the 18-byte block for every column: with 8 columns that is 8x the
// integer work for a shared expert whose down projection is 0.92 MB and should cost tens of microseconds.  The
// W struct holds exactly the values the single-column kernel loads (the two table entries and the fp16 scale),
// and apply does the same four dp4a in the same order, so every column is bitwise the single-column result.
// MUSA's __dp4a is an emulated scalar loop (3.56 lane-dots/cycle/SM) while __musa_dot8_u32 is native (38.1).
// The signed 4-byte dot is exact in unsigned form: with a'=a^0x80 (=a+128), b'=b^0x80 (=b+128),
//   sum a*b = dot8(a',b',0) - 128*(sum a + sum b) - 4*128*128,
// and the integer sum is associative, so this is bitwise the four __dp4a.  research/mp22/shared_bench5.mu:
// down [640->2560] x8: 174.5 -> 151.2 us raw (net ~119 -> ~96 us), bitwise 0/20480 vs the engine.
__device__ __forceinline__ int iq4_signed_word_dot(unsigned vb, int sv, int qw, int sq) {
    return (int) __musa_dot8_u32(vb, (unsigned) qw ^ 0x80808080u, 0u) - 128 * (sv + sq) - 65536;
}
struct IQ4NLFastTraits {
    using Block = IQ4NLBlock;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { unsigned vb[4]; int sv[4]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
            r.vb[2 * i + 0] = (unsigned) v.x ^ 0x80808080u;
            r.vb[2 * i + 1] = (unsigned) v.y ^ 0x80808080u;
            r.sv[2 * i + 0] = (int) __musa_dot8_u32(r.vb[2 * i + 0], 0x01010101u, 0u) - 512;
            r.sv[2 * i + 1] = (int) __musa_dot8_u32(r.vb[2 * i + 1], 0x01010101u, 0u) - 512;
        }
        r.d = __half2float(w->d);
        return r;
    }
    __device__ static int word_sum(int qw) {
        return (int) __musa_dot8_u32((unsigned) qw ^ 0x80808080u, 0x01010101u, 0u) - 512;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
        int sumi = 0;
        sumi += iq4_signed_word_dot(r.vb[0], r.sv[0], q8[0], word_sum(q8[0]));
        sumi += iq4_signed_word_dot(r.vb[1], r.sv[1], q8[4], word_sum(q8[4]));
        sumi += iq4_signed_word_dot(r.vb[2], r.sv[2], q8[1], word_sum(q8[1]));
        sumi += iq4_signed_word_dot(r.vb[3], r.sv[3], q8[5], word_sum(q8[5]));
        const float d = r.d * __low2float(x->ds);
        return d * sumi;
    }
};

// NW warps per block and ROWS rows per block. The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is the
// ncols = 1 layout and keeps every column bitwise equal to a single-column call. The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block): faster,
// equal to ncols = 1 only to float rounding (the cross-warp reduction groups partial sums differently).
bool g_multi_exact = true;   // until the upstream layout is timed on an idle GPU (plan rule: default only what is measured)
// Diagnostic dispatch knobs (perf A/B; bitwise safe - both keep a column's accumulation order):
//   g_small_r:   small n_out (<=1024) with share_act -> one row a warp (160 blocks for n_out=640) instead of R=4.
//   g_small_row: small-K formats (IQ4_NL/Q4_0/...) -> one row a warp (640 blocks for n_out=2560) instead of the
//                exact WARPS-rows-a-block layout.
// 0 = R4 (rows-a-warp 4, 16 rows a block); 1 = one row a warp (no shared staging); 2 = R2 (8 rows a block);
// 3 = R1 (4 rows a block, shared staging).  All keep each column's lane accumulation order -> bitwise equal.
// Default: R4 for large n_out; for a small n_out in [512, 1024) the one-row-a-warp kernel (mode 1): the shared
// expert's [2560, 640] gate/up is 40 blocks at R4, fewer than the SMs; 160 blocks at R1 measured 0.177 -> 0.081
// ms a projection (bench /tmp/shared_bench2, T=8), and its per-column lane loop + warp_sum is the single-column
// layout's, so every column is bitwise the single-column result.  MAYA_MMVQ_SMALL_R forces a mode; -1 = R4.
int g_small_r_mode = [] { const char* v = std::getenv("MAYA_MMVQ_SMALL_R"); return v != nullptr ? std::atoi(v) : -1; }();
// Default ON: the shared expert's down projection ([2560, 640] IQ4_NL, 8 columns) reads 0.92 MB; the exact
// WARPS-rows-a-block layout (160 blocks, 40 of 128 threads active, ROWS=4 x NCOLS=8) measured 0.728 ms, the
// one-row-a-warp layout 0.108 ms (old per-column decode) and less with IQ4NLFastTraits.  MAYA_MMVQ_SMALL_ROW=0
// restores the exact layout (the two differ only in float summation order for these 32-element formats).
bool g_small_row = [] { const char* v = std::getenv("MAYA_MMVQ_SMALL_ROW"); return v == nullptr || std::atoi(v) != 0; }();

template<typename F, int NCOLS, int NW, int ROWS>
__launch_bounds__(NW * WARP, 1)
__global__ void native_mmvq_multi_kernel(const typename F::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPI = F::BPI * NW / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)                         // then per column
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

// One warp a row, every column applied to the same loaded weight block: the multi-column twin of
// native_mmvq_row_kernel.  The weight traffic is the same as the exact block-per-row layout (one load per
// (row, block)) with a warp shuffle for the reduction instead of shared memory and __syncthreads.
template<typename F, int NCOLS>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_mmvq_multi_row_kernel(const typename F::Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, float* __restrict__ y, int n_in,
                                             int n_out) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row = int(blockIdx.x) * WARPS + warp;
    if (row >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const typename F::Block* wr = w + (std::size_t) row * blocks_per_row;
    float s[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) s[j] = 0.0f;
    for (int k = lane; k < blocks_per_row * F::T; k += WARP) {
        const int kbx = k / F::T;
        const int kqs = F::kqs(k % F::T);
        const typename F::W wv = F::load(wr + kbx, kqs);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
            s[j] += F::apply(wv, x + (std::size_t) j * x_stride + (std::size_t) kbx * F::KBY, kqs);
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        s[j] = warp_sum(s[j]);
        if (lane == 0) y[(std::size_t) j * n_out + row] = s[j];
    }
}

// Several ROWS a warp, one activation slice loaded for all of them: the weight blocks differ per row, the
// activation does not.  This is the multi-column twin of native_mmvq_row_kernel for the formats whose traits
// split the activation load out (share_act).
template<typename F, int NCOLS, int ROWS>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_mmvq_multi_rows_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                              float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * WARPS + warp) * ROWS;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    // THE ACTIVATION BLOCK IS THE SAME FOR EVERY WARP OF THE BLOCK and does not fit in L1 (eight columns of a
    // 2560-value row is 72 KB), so it is staged in shared memory once an iteration instead of being re-read out of
    // L2 by every warp.  With ROWS rows a warp an SM re-reads it 2560/ROWS times a launch otherwise.
    extern __shared__ char shraw[];
    Q81Block* sh = reinterpret_cast<Q81Block*>(shraw);
    float s[ROWS][NCOLS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s[r][j] = 0.0f;
    for (int k = lane; k < blocks_per_row * F::T; k += WARP) {
        const int kbx = k / F::T;
        const int kqs = F::kqs(k % F::T);
        const int bq8 = F::bq8off(kqs);
        // (all threads of the block are at the same kbx: k = lane + 32*i and T = 32, so kbx = i)
        for (int i = (int) threadIdx.x; i < NCOLS * F::KBY; i += WARPS * WARP) {
            const int col = i / F::KBY, blk = i % F::KBY;
            sh[i] = x[(std::size_t) col * x_stride + (std::size_t) kbx * F::KBY + blk];
        }
        __syncthreads();
        typename F::A a[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) a[j] = F::loadact(sh + (std::size_t) j * F::KBY, bq8, kqs);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = row0 + r;
            if (row >= n_out) continue;
            const typename F::W wv = F::load(w + (std::size_t) row * blocks_per_row + kbx, kqs);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) s[r][j] += F::applya(wv, a[j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            s[r][j] = warp_sum(s[r][j]);
            if (lane == 0 && row0 + r < n_out) y[(std::size_t) j * n_out + row0 + r] = s[r][j];
        }
}


// ======================= Q6_K multi-column GEMV on the native unsigned byte-dot =======================
//
// On MUSA mp_22 the toolkit's `__dp4a` is a source-level scalar loop (mp_ext_61_intrinsics.hpp, the
// `__MUSA_ARCH__ > 310` branch: four byte extracts, four int multiplies, four adds), measured at 3.56
// lane-dots/cycle/SM; the native `__musa_dot8_u32(a, b, c)` does an unsigned 4-byte dot in 38.1 lane-dots/cycle/SM
// (10.7x).  Signed bytes are biased by +128 on both sides and corrected exactly:
//     sum_i a_i b_i = dot8_u32(a+128, b+128, 0) - 128*(sum a + sum b) - 4*128*128
//     sum a = dot8_u32(a+128, 0x01010101) - 512                    (same for b)
// The integer dot is therefore identical to `__dp4a`, and the float accumulation keeps the engine's order, so
// every column is bitwise equal to the engine's multi_rows kernel.  MODE 1 is an exact FP32 FMA variant (the
// integer sums stay below 2^24, so every partial sum is exact in float), also bitwise equal.
// MAYA_MMVQ_FAST=0 restores the old kernel; MAYA_MMVQ_FAST=2 selects the FP32 variant.
__device__ __forceinline__ unsigned q6k_udot(unsigned a, unsigned b, unsigned c) {
#if defined(STRATA_USE_MUSA)
    return __musa_dot8_u32(a, b, c);
#else
    unsigned r = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) r += (unsigned) ((a >> (8 * i)) & 0xffu) * (unsigned) ((b >> (8 * i)) & 0xffu);
    return r;
#endif
}

template<int NCOLS, int NW, int ROWS, int MODE>
__launch_bounds__(NW * WARP, 1)
__global__ void native_q6k_fast_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                       float* __restrict__ y, int n_in, int n_out) {
    constexpr unsigned ONES = 0x01010101u;
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * NW + warp) * ROWS;
    const int nblk = n_in / 256, x_stride = n_in / 32;
    extern __shared__ char shraw[];
    Q81Block* sh = reinterpret_cast<Q81Block*>(shraw);
    float s[ROWS][NCOLS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s[r][j] = 0.0f;
    for (int k = lane; k < nblk * 32; k += WARP) {
        const int kbx = k / 32, kqs = k % 32;
        const int bq8 = 4 * (kqs / 16) + (kqs % 16) / 8;
        const int scale_offset = 8 * (kqs / 16) + (kqs % 16) / 4;
        const int vh_shift = 2 * ((kqs % 16) / 8);
        const int qh_idx = 8 * (kqs / 16) + kqs % 8;
        // Load this k-block's weight fragments for every row BEFORE staging the activations and the barrier, so
        // their latency overlaps the activation copies, the barrier and the activation prep.  The arithmetic is
        // untouched (research/mp22/q6k_v2_bench.mu HOIST: bitwise the same values; q -6%, qkv -6%, gate -6%,
        // out -10% cold-L2 net).
        int hvl[ROWS], hvh[ROWS];
        const int8_t* hsc[ROWS];
        float hd[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const Q6KBlock* B = w + (size_t) (row0 + r) * nblk + kbx;
            hvl[r] = load_int_b2(B->ql, kqs);
            hvh[r] = load_int_b2(B->qh, qh_idx) >> vh_shift;
            hsc[r] = B->scales + scale_offset;
            hd[r] = __half2float(B->d);
        }
        for (int i = (int) threadIdx.x; i < NCOLS * 8; i += NW * WARP) {
            const int col = i / 8, blk = i % 8;
            sh[i] = x[(size_t) col * x_stride + (size_t) kbx * 8 + blk];
        }
        __syncthreads();
        // activation once per column (reused by every row), with its biased form
        int u[NCOLS][2];
        float d8[NCOLS][2];
        unsigned ub[NCOLS][2];
        int sb[NCOLS][2];
        float af[NCOLS][8];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                u[j][i] = reinterpret_cast<const int*>(sh[j * 8 + bq8 + 2 * i].qs)[kqs % 8];
                d8[j][i] = __low2float(sh[j * 8 + bq8 + 2 * i].ds);
                if (MODE == 0) {
                    ub[j][i] = (unsigned) u[j][i] ^ 0x80808080u;
                    sb[j][i] = (int) q6k_udot(ub[j][i], ONES, 0u) - 512;
                }
            }
            if (MODE == 1) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int v = u[j][h];
                    af[j][4 * h + 0] = (float) (signed char) (v);
                    af[j][4 * h + 1] = (float) (signed char) (v >> 8);
                    af[j][4 * h + 2] = (float) (signed char) (v >> 16);
                    af[j][4 * h + 3] = (float) (signed char) (v >> 24);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int vl = hvl[r];
            const int vh = hvh[r];
            const int8_t* sc = hsc[r];
            const float d = hd[r];
            if (MODE == 0) {
                const int code0 = ((vl >> 0) & 0x0f0f0f0f) | ((vh << 4) & 0x30303030);
                const int code1 = ((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030);
                const unsigned ab0 = (unsigned) (code0 + 0x60606060);   // (code - 32) + 128
                const unsigned ab1 = (unsigned) (code1 + 0x60606060);
                const int sa0 = (int) q6k_udot(ab0, ONES, 0u) - 512;
                const int sa1 = (int) q6k_udot(ab1, ONES, 0u) - 512;
                const int rc0 = -128 * sa0 - 65536, rc1 = -128 * sa1 - 65536;
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int U0 = (int) q6k_udot(ab0, ub[j][0], 0u);
                    const int U1 = (int) q6k_udot(ab1, ub[j][1], 0u);
                    const int dp0 = U0 + rc0 - 128 * sb[j][0];
                    const int dp1 = U1 + rc1 - 128 * sb[j][1];
                    float ss = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int dp = i == 0 ? dp0 : dp1;
                        ss += d8[j][i] * (dp * sc[4 * i]);
                    }
                    s[r][j] += d * ss;
                }
            } else {
                int vi[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
                    const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
                    vi[i] = __vsubss4(vil | vih, 0x20202020);
                }
                float wf[8];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int v = vi[h];
                    wf[4 * h + 0] = (float) (signed char) (v);
                    wf[4 * h + 1] = (float) (signed char) (v >> 8);
                    wf[4 * h + 2] = (float) (signed char) (v >> 16);
                    wf[4 * h + 3] = (float) (signed char) (v >> 24);
                }
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const float g0 = fmaf(wf[0], af[j][0], fmaf(wf[1], af[j][1], fmaf(wf[2], af[j][2], wf[3] * af[j][3])));
                    const float g1 = fmaf(wf[4], af[j][4], fmaf(wf[5], af[j][5], fmaf(wf[6], af[j][6], wf[7] * af[j][7])));
                    const int dp0 = (int) g0, dp1 = (int) g1;
                    float ss = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int dp = i == 0 ? dp0 : dp1;
                        ss += d8[j][i] * (dp * sc[4 * i]);
                    }
                    s[r][j] += d * ss;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            s[r][j] = warp_sum(s[r][j]);
            if (lane == 0 && row0 + r < n_out) y[(size_t) j * n_out + row0 + r] = s[r][j];
        }
}


// ---- two Q6_K matrices (gate + up) in one kernel: same row layout and arithmetic as the R1 fast kernel --------
// The shared expert's gate and up are two [2560, 640] Q6_K matrices read by the same q8_1 activations: one
// launch over both halves the activation staging and the barriers, and lets each warp interleave two
// independent weight rows (ILP) while the weight loads of both are hoisted before the staging barrier.  Every
// output is bitwise the standalone R1 fast kernel (same per-row code, same accumulation order).
template<int NCOLS, int NW>
__launch_bounds__(NW * WARP, 1)
__global__ void native_q6k_fast2_kernel(const Q6KBlock* __restrict__ wg, const Q6KBlock* __restrict__ wu,
                                        const Q81Block* __restrict__ x, float* __restrict__ yg,
                                        float* __restrict__ yu, int n_in, int n_out) {
    constexpr unsigned ONES = 0x01010101u;
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row = int(blockIdx.x) * NW + warp;
    if (row >= n_out) return;
    const int nblk = n_in / 256, x_stride = n_in / 32;
    extern __shared__ char shraw[];
    Q81Block* sh = reinterpret_cast<Q81Block*>(shraw);
    float sg[NCOLS], su[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) { sg[j] = 0.0f; su[j] = 0.0f; }
    for (int k = lane; k < nblk * 32; k += WARP) {
        const int kbx = k / 32, kqs = k % 32;
        const int bq8 = 4 * (kqs / 16) + (kqs % 16) / 8;
        const int scale_offset = 8 * (kqs / 16) + (kqs % 16) / 4;
        const int vh_shift = 2 * ((kqs % 16) / 8);
        const int qh_idx = 8 * (kqs / 16) + kqs % 8;
        const Q6KBlock* Bg = wg + (size_t) row * nblk + kbx;
        const Q6KBlock* Bu = wu + (size_t) row * nblk + kbx;
        const int gvl = load_int_b2(Bg->ql, kqs), gvh = load_int_b2(Bg->qh, qh_idx) >> vh_shift;
        const int8_t* gsc = Bg->scales + scale_offset;
        const float gd = __half2float(Bg->d);
        const int uvl = load_int_b2(Bu->ql, kqs), uvh = load_int_b2(Bu->qh, qh_idx) >> vh_shift;
        const int8_t* usc = Bu->scales + scale_offset;
        const float ud = __half2float(Bu->d);
        for (int i = (int) threadIdx.x; i < NCOLS * 8; i += NW * WARP) {
            const int col = i / 8, blk = i % 8;
            sh[i] = x[(size_t) col * x_stride + (size_t) kbx * 8 + blk];
        }
        __syncthreads();
        int u[NCOLS][2];
        float d8[NCOLS][2];
        unsigned ub[NCOLS][2];
        int sb[NCOLS][2];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                u[j][i] = reinterpret_cast<const int*>(sh[j * 8 + bq8 + 2 * i].qs)[kqs % 8];
                d8[j][i] = __low2float(sh[j * 8 + bq8 + 2 * i].ds);
                ub[j][i] = (unsigned) u[j][i] ^ 0x80808080u;
                sb[j][i] = (int) q6k_udot(ub[j][i], ONES, 0u) - 512;
            }
        }
        auto dotrow = [&](int vl, int vh, const int8_t* sc, float d, float* s) {
            const int code0 = ((vl >> 0) & 0x0f0f0f0f) | ((vh << 4) & 0x30303030);
            const int code1 = ((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030);
            const unsigned ab0 = (unsigned) (code0 + 0x60606060);
            const unsigned ab1 = (unsigned) (code1 + 0x60606060);
            const int sa0 = (int) q6k_udot(ab0, ONES, 0u) - 512;
            const int sa1 = (int) q6k_udot(ab1, ONES, 0u) - 512;
            const int rc0 = -128 * sa0 - 65536, rc1 = -128 * sa1 - 65536;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int U0 = (int) q6k_udot(ab0, ub[j][0], 0u);
                const int U1 = (int) q6k_udot(ab1, ub[j][1], 0u);
                const int dp0 = U0 + rc0 - 128 * sb[j][0];
                const int dp1 = U1 + rc1 - 128 * sb[j][1];
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int dp = i == 0 ? dp0 : dp1;
                    ss += d8[j][i] * (dp * sc[4 * i]);
                }
                s[j] += d * ss;
            }
        };
        dotrow(gvl, gvh, gsc, gd, sg);
        dotrow(uvl, uvh, usc, ud, su);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        sg[j] = warp_sum(sg[j]);
        su[j] = warp_sum(su[j]);
        if (lane == 0) {
            yg[(size_t) j * n_out + row] = sg[j];
            yu[(size_t) j * n_out + row] = su[j];
        }
    }
}


// Shared-memory multi-column Q6_K staging and block dot helpers (NCOLS = 2..4, n_in <= 4096).
template<int NCOLS>
__device__ __forceinline__ void q6k_stage_multi(const Q81Block* __restrict__ x, int nb8, int tid, int nthreads,
                                                uint4* __restrict__ s_ub4, int* __restrict__ s_su16,
                                                float* __restrict__ s_dx) {
    for (int i = tid; i < NCOLS * nb8 * 2; i += nthreads) {
        const int col = i / (nb8 * 2), rem = i % (nb8 * 2);
        const int b8 = rem >> 1, h = rem & 1;
        const int* q = reinterpret_cast<const int*>(x[(std::size_t) col * nb8 + b8].qs) + h * 4;
        const unsigned u0 = (unsigned) q[0] ^ 0x80808080u;
        const unsigned u1 = (unsigned) q[1] ^ 0x80808080u;
        const unsigned u2 = (unsigned) q[2] ^ 0x80808080u;
        const unsigned u3 = (unsigned) q[3] ^ 0x80808080u;
        s_ub4[i] = make_uint4(u0, u1, u2, u3);
        unsigned s = mmvq_udot(u0, 0x01010101u, 0u);
        s = mmvq_udot(u1, 0x01010101u, s);
        s = mmvq_udot(u2, 0x01010101u, s);
        s = mmvq_udot(u3, 0x01010101u, s);
        s_su16[i] = -32 * ((int) s - 2048);
    }
    for (int i = tid; i < NCOLS * nb8; i += nthreads) {
        const int col = i / nb8, b8 = i % nb8;
        s_dx[i] = __low2float(x[(std::size_t) col * nb8 + b8].ds);
    }
    __syncthreads();
}

template<int NCOLS>
__device__ __forceinline__ void q6k_multi_block_dot(const Q6KBlock* __restrict__ B, int b, int nb8, int c,
                                                    int qh_chunk, int shift, int bq8, int half_idx, int sc_off,
                                                    const uint4* __restrict__ s_ub4, const int* __restrict__ s_su16,
                                                    const float* __restrict__ s_dx, float* __restrict__ acc) {
#if defined(STRATA_USE_MUSA)
    const uint16_t* pql = reinterpret_cast<const uint16_t*>(B->ql + 16 * c);
    const uint16_t* pqh = reinterpret_cast<const uint16_t*>(B->qh + 16 * qh_chunk);
    unsigned vl[4], vh[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        vl[j] = (uint32_t) __ldg(pql + 2 * j) | ((uint32_t) __ldg(pql + 2 * j + 1) << 16);
        vh[j] = ((uint32_t) __ldg(pqh + 2 * j) | ((uint32_t) __ldg(pqh + 2 * j + 1) << 16)) >> shift;
    }
    const int sc0 = (int) (int8_t) __ldg(reinterpret_cast<const uint8_t*>(B->scales + sc_off));
    const int sc4 = (int) (int8_t) __ldg(reinterpret_cast<const uint8_t*>(B->scales + sc_off + 4));
    const uint16_t dh16 = __ldg(reinterpret_cast<const uint16_t*>(&B->d));
    const float d = __half2float(*reinterpret_cast<const __half*>(&dh16));
#else
    const int* pql = reinterpret_cast<const int*>(B->ql + 16 * c);
    const int* pqh = reinterpret_cast<const int*>(B->qh + 16 * qh_chunk);
    unsigned vl[4], vh[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { vl[j] = (unsigned) pql[j]; vh[j] = (unsigned) pqh[j] >> shift; }
    const int sc0 = (int) B->scales[sc_off];
    const int sc4 = (int) B->scales[sc_off + 4];
    const float d = __half2float(B->d);
#endif
    unsigned code0[4], code1[4];
    unsigned sumc0 = 0, sumc1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        code0[j] = ((vl[j] >> 0) & 0x0f0f0f0fu) | ((vh[j] << 4) & 0x30303030u);
        code1[j] = ((vl[j] >> 4) & 0x0f0f0f0fu) | (((vh[j] >> 4) << 4) & 0x30303030u);
        sumc0 = mmvq_udot(code0[j], 0x01010101u, sumc0);
        sumc1 = mmvq_udot(code1[j], 0x01010101u, sumc1);
    }
    const int sc0_sh = (int) sumc0 << 7, sc1_sh = (int) sumc1 << 7;
    const int x_base0 = (b * 8 + bq8) * 2 + half_idx;
    const int x_base1 = (b * 8 + bq8 + 2) * 2 + half_idx;
    const int dx0_idx = b * 8 + bq8, dx1_idx = b * 8 + bq8 + 2;
#pragma unroll
    for (int col = 0; col < NCOLS; ++col) {
        const uint4 ub0 = s_ub4[col * nb8 * 2 + x_base0];
        const uint4 ub1 = s_ub4[col * nb8 * 2 + x_base1];
        const int su0 = s_su16[col * nb8 * 2 + x_base0];
        const int su1 = s_su16[col * nb8 * 2 + x_base1];
        const float d8a = s_dx[col * nb8 + dx0_idx];
        const float d8b = s_dx[col * nb8 + dx1_idx];
        unsigned dot0 = 0, dot1 = 0;
        dot0 = mmvq_udot(code0[0], ub0.x, dot0); dot0 = mmvq_udot(code0[1], ub0.y, dot0);
        dot0 = mmvq_udot(code0[2], ub0.z, dot0); dot0 = mmvq_udot(code0[3], ub0.w, dot0);
        dot1 = mmvq_udot(code1[0], ub1.x, dot1); dot1 = mmvq_udot(code1[1], ub1.y, dot1);
        dot1 = mmvq_udot(code1[2], ub1.z, dot1); dot1 = mmvq_udot(code1[3], ub1.w, dot1);
        const int dp0 = (int) dot0 - sc0_sh + su0;
        const int dp1 = (int) dot1 - sc1_sh + su1;
        acc[col] += d * (d8a * (float) (dp0 * sc0) + d8b * (float) (dp1 * sc4));
    }
}

template<int NW, int LPR, int NCOLS>
__launch_bounds__(NW * WARP, 2)
__global__ void native_q6k_multi_smem_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                             float* __restrict__ y, int n_in, int n_out) {
    static_assert(WARP % LPR == 0 && LPR >= 8);
    constexpr int RPW = WARP / LPR;
    const int nb8 = n_in >> 5, nblk = n_in >> 8, tid = int(threadIdx.x);
    extern __shared__ char shraw[];
    uint4* s_ub4 = reinterpret_cast<uint4*>(shraw);
    int* s_su16 = reinterpret_cast<int*>(s_ub4 + NCOLS * nb8 * 2);
    float* s_dx = reinterpret_cast<float*>(s_su16 + NCOLS * nb8 * 2);
    q6k_stage_multi<NCOLS>(x, nb8, tid, NW * WARP, s_ub4, s_su16, s_dx);

    const int warp = tid >> 5, lane = tid & 31;
    const int r_in_w = lane / LPR, l_in_r = lane & (LPR - 1);
    const int row = (int(blockIdx.x) * NW + warp) * RPW + r_in_w;
    if (row >= n_out) return;
    const int c = l_in_r & 7, qh_chunk = (c >> 2) * 2 + (c & 1), shift = 2 * ((c >> 1) & 1);
    const int bq8 = 4 * (c >> 2) + ((c >> 1) & 1), half_idx = c & 1, sc_off = 8 * (c >> 2) + (c & 3);
    const int b_step = LPR >> 3, b_init = l_in_r >> 3;

    const Q6KBlock* wr = w + (std::size_t) row * nblk;
    float acc[NCOLS];
#pragma unroll
    for (int col = 0; col < NCOLS; ++col) acc[col] = 0.0f;
    for (int b = b_init; b < nblk; b += b_step)
        q6k_multi_block_dot<NCOLS>(wr + b, b, nb8, c, qh_chunk, shift, bq8, half_idx, sc_off, s_ub4, s_su16, s_dx, acc);
#pragma unroll
    for (int col = 0; col < NCOLS; ++col) {
#pragma unroll
        for (int o = 1; o < LPR; o <<= 1) acc[col] += __shfl_xor_sync(0xffffffffu, acc[col], o, WARP);
        if (l_in_r == 0) y[(std::size_t) col * n_out + row] = acc[col];
    }
}

template<int NW, int LPR, int NCOLS>
__launch_bounds__(NW * WARP, 2)
__global__ void native_q6k_pair_multi_smem_kernel(const Q6KBlock* __restrict__ wg, const Q6KBlock* __restrict__ wu,
                                                  const Q81Block* __restrict__ x, float* __restrict__ yg,
                                                  float* __restrict__ yu, int n_in, int n_out) {
    static_assert(WARP % LPR == 0 && LPR >= 8);
    constexpr int RPW = WARP / LPR;
    const int nb8 = n_in >> 5, nblk = n_in >> 8, tid = int(threadIdx.x);
    extern __shared__ char shraw[];
    uint4* s_ub4 = reinterpret_cast<uint4*>(shraw);
    int* s_su16 = reinterpret_cast<int*>(s_ub4 + NCOLS * nb8 * 2);
    float* s_dx = reinterpret_cast<float*>(s_su16 + NCOLS * nb8 * 2);
    q6k_stage_multi<NCOLS>(x, nb8, tid, NW * WARP, s_ub4, s_su16, s_dx);

    const int warp = tid >> 5, lane = tid & 31;
    const int r_in_w = lane / LPR, l_in_r = lane & (LPR - 1);
    const int row = (int(blockIdx.x) * NW + warp) * RPW + r_in_w;
    if (row >= n_out) return;
    const int c = l_in_r & 7, qh_chunk = (c >> 2) * 2 + (c & 1), shift = 2 * ((c >> 1) & 1);
    const int bq8 = 4 * (c >> 2) + ((c >> 1) & 1), half_idx = c & 1, sc_off = 8 * (c >> 2) + (c & 3);
    const int b_step = LPR >> 3, b_init = l_in_r >> 3;

    const Q6KBlock* wgr = wg + (std::size_t) row * nblk;
    const Q6KBlock* wur = wu + (std::size_t) row * nblk;
    float accg[NCOLS], accu[NCOLS];
#pragma unroll
    for (int col = 0; col < NCOLS; ++col) { accg[col] = 0.0f; accu[col] = 0.0f; }
    for (int b = b_init; b < nblk; b += b_step) {
        q6k_multi_block_dot<NCOLS>(wgr + b, b, nb8, c, qh_chunk, shift, bq8, half_idx, sc_off, s_ub4, s_su16, s_dx, accg);
        q6k_multi_block_dot<NCOLS>(wur + b, b, nb8, c, qh_chunk, shift, bq8, half_idx, sc_off, s_ub4, s_su16, s_dx, accu);
    }
#pragma unroll
    for (int col = 0; col < NCOLS; ++col) {
#pragma unroll
        for (int o = 1; o < LPR; o <<= 1) {
            accg[col] += __shfl_xor_sync(0xffffffffu, accg[col], o, WARP);
            accu[col] += __shfl_xor_sync(0xffffffffu, accu[col], o, WARP);
        }
        if (l_in_r == 0) { yg[(std::size_t) col * n_out + row] = accg[col]; yu[(std::size_t) col * n_out + row] = accu[col]; }
    }
}

template<int NW, int LPR, int NCOLS>
__launch_bounds__(NW * WARP, 2)
__global__ void native_iq4_nl_multi_smem_kernel(const IQ4NLBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                                float* __restrict__ y, int n_in, int n_out) {
    static_assert(WARP % LPR == 0);
    constexpr int RPW = WARP / LPR;
    const int nb = n_in / 32;
    extern __shared__ char shraw[];
    uint32_t* s_tab32 = reinterpret_cast<uint32_t*>(shraw);
    unsigned* s_ub = reinterpret_cast<unsigned*>(s_tab32 + 256);
    int* s_su2 = reinterpret_cast<int*>(s_ub + NCOLS * nb * 8);
    float* s_dx = reinterpret_cast<float*>(s_su2 + NCOLS * nb * 2);

    const int tid = int(threadIdx.x);
    for (int i = tid; i < 256; i += NW * WARP) {
        const uint32_t lo = (uint8_t) (iq4nl_values[i & 15] + 128);
        const uint32_t hi = (uint8_t) (iq4nl_values[i >> 4] + 128);
        s_tab32[i] = lo | (hi << 16);
    }
    for (int i = tid; i < NCOLS * nb * 8; i += NW * WARP) {
        const int col = i / (nb * 8), rem = i % (nb * 8);
        const int kbx = rem >> 3, j = rem & 7;
        s_ub[i] = (unsigned) reinterpret_cast<const int*>(x[(std::size_t) col * nb + kbx].qs)[j] ^ 0x80808080u;
    }
    for (int i = tid; i < NCOLS * nb; i += NW * WARP) {
        const int col = i / nb, kbx = i % nb;
        s_dx[i] = __low2float(x[(std::size_t) col * nb + kbx].ds);
    }
    __syncthreads();
    for (int i = tid; i < NCOLS * nb * 2; i += NW * WARP) {
        const int col = i / (nb * 2), k = i % (nb * 2);
        const int kbx = k >> 1, iqs = 2 * (k & 1);
        const unsigned* ub = s_ub + col * nb * 8;
        unsigned su = mmvq_udot(ub[kbx * 8 + iqs + 0], 0x01010101u, 0u);
        su = mmvq_udot(ub[kbx * 8 + iqs + 1], 0x01010101u, su);
        su = mmvq_udot(ub[kbx * 8 + iqs + 4], 0x01010101u, su);
        su = mmvq_udot(ub[kbx * 8 + iqs + 5], 0x01010101u, su);
        s_su2[i] = -128 * ((int) su - 2048);
    }
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
    const int r_in_w = lane / LPR, l_in_r = lane & (LPR - 1);
    const int row = (int(blockIdx.x) * NW + warp) * RPW + r_in_w;
    if (row >= n_out) return;
    const IQ4NLBlock* wr = w + (std::size_t) row * nb;
    float acc[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

    for (int k = l_in_r; k < nb * 2; k += LPR) {
        const int kbx = k >> 1, iqs = 2 * (k & 1);
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(wr + kbx);
#if defined(STRATA_USE_MUSA)
        const uint16_t dh16 = __ldg(p16);
#else
        const uint16_t dh16 = *p16;
#endif
        const float df = __half2float(*reinterpret_cast<const __half*>(&dh16));
        unsigned vbx[2], vby[2];
        unsigned sv = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
#if defined(STRATA_USE_MUSA)
            const uint16_t w0 = __ldg(p16 + 1 + 2 * (iqs + l));
            const uint16_t w1 = __ldg(p16 + 2 + 2 * (iqs + l));
#else
            const uint16_t w0 = p16[1 + 2 * (iqs + l)];
            const uint16_t w1 = p16[2 + 2 * (iqs + l)];
#endif
            const uint32_t p01 = s_tab32[w0 & 0xff] | (s_tab32[w0 >> 8] << 8);
            const uint32_t p23 = s_tab32[w1 & 0xff] | (s_tab32[w1 >> 8] << 8);
            vbx[l] = (p01 & 0x0000ffffu) | (p23 << 16);
            vby[l] = (p01 >> 16) | (p23 & 0xffff0000u);
            sv = mmvq_udot(vbx[l], 0x01010101u, sv);
            sv = mmvq_udot(vby[l], 0x01010101u, sv);
        }
        const int sv7 = ((int) sv << 7);
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const unsigned* ub = s_ub + c * nb * 8;
            unsigned dot = 0;
            dot = mmvq_udot(vbx[0], ub[kbx * 8 + iqs + 0], dot);
            dot = mmvq_udot(vby[0], ub[kbx * 8 + iqs + 4], dot);
            dot = mmvq_udot(vbx[1], ub[kbx * 8 + iqs + 1], dot);
            dot = mmvq_udot(vby[1], ub[kbx * 8 + iqs + 5], dot);
            const int sumi = (int) dot - sv7 + s_su2[c * nb * 2 + k];
            acc[c] += df * s_dx[c * nb + kbx] * (float) sumi;
        }
    }
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
#pragma unroll
        for (int o = 1; o < LPR; o <<= 1) acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], o, WARP);
        if (l_in_r == 0) y[(std::size_t) c * n_out + row] = acc[c];
    }
}

template<int NW, int LPR>
__launch_bounds__(NW * WARP, 2)
__global__ void native_q8_0_c1_kernel(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                      float* __restrict__ y, int n_in, int n_out) {
    static_assert(WARP % LPR == 0);
    constexpr int RPW = WARP / LPR;
    const int nb = n_in / 32;
    extern __shared__ char shraw[];
    float* s_dx = reinterpret_cast<float*>(shraw);
    unsigned* s_ub = reinterpret_cast<unsigned*>(s_dx + nb);
    int* s_su = reinterpret_cast<int*>(s_ub + nb * 8);

    const int tid = int(threadIdx.x);
    for (int i = tid; i < nb * 8; i += NW * WARP) {
        const int kbx = i >> 3, j = i & 7;
        const unsigned ub = (unsigned) reinterpret_cast<const int*>(x[kbx].qs)[j] ^ 0x80808080u;
        s_ub[i] = ub;
        s_su[i] = (int) mmvq_udot(ub, 0x01010101u, 0u) - 512;
    }
    for (int i = tid; i < nb; i += NW * WARP) s_dx[i] = __low2float(x[i].ds);
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
    const int r_in_w = lane / LPR, l_in_r = lane & (LPR - 1);
    const int row = (int(blockIdx.x) * NW + warp) * RPW + r_in_w;
    if (row >= n_out) return;
    const Q80Block* wr = w + (std::size_t) row * nb;
    float acc = 0.0f;
    for (int k = l_in_r; k < nb * 4; k += LPR) {
        const int kbx = k >> 2, iq = (k & 3) * 2;
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(wr + kbx);
#if defined(STRATA_USE_MUSA)
        const uint16_t dw16 = __ldg(p16);
        const unsigned w0 = (uint32_t) __ldg(p16 + 1 + iq * 2) | ((uint32_t) __ldg(p16 + 2 + iq * 2) << 16);
        const unsigned w1 = (uint32_t) __ldg(p16 + 3 + iq * 2) | ((uint32_t) __ldg(p16 + 4 + iq * 2) << 16);
#else
        const uint16_t dw16 = p16[0];
        const unsigned w0 = (uint32_t) p16[1 + iq * 2] | ((uint32_t) p16[2 + iq * 2] << 16);
        const unsigned w1 = (uint32_t) p16[3 + iq * 2] | ((uint32_t) p16[4 + iq * 2] << 16);
#endif
        const unsigned va = w0 ^ 0x80808080u;
        const unsigned vb = w1 ^ 0x80808080u;
        const int sva = (int) mmvq_udot(va, 0x01010101u, 0u) - 512;
        const int svb = (int) mmvq_udot(vb, 0x01010101u, 0u) - 512;
        const int dot0 = (int) mmvq_udot(va, s_ub[kbx * 8 + iq + 0], 0u) - 128 * (sva + s_su[kbx * 8 + iq + 0]) - 65536;
        const int dot1 = (int) mmvq_udot(vb, s_ub[kbx * 8 + iq + 1], 0u) - 128 * (svb + s_su[kbx * 8 + iq + 1]) - 65536;
        acc += __half2float(*reinterpret_cast<const __half*>(&dw16)) * s_dx[kbx] * (float) (dot0 + dot1);
    }
#pragma unroll
    for (int o = 1; o < LPR; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o, WARP);
    if (l_in_r == 0) y[row] = acc;
}

template<typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + 1) / 2);
        native_mmvq_multi_kernel<F, NCOLS, NW, 2><<<blocks, dim3(WARP, NW), 0, s>>>(w, x, y, n_in, n_out);
        return;
    }
    if constexpr (requires { F::fast_q6k; }) {
        static const int fast_mode = [] {
            const char* v = std::getenv("MAYA_MMVQ_FAST");
            return v != nullptr ? std::atoi(v) : 1;
        }();
        if constexpr (NCOLS >= 2 && NCOLS <= 4) {
            if (fast_mode == 1 && n_in <= 4096) {
                const auto* wq = reinterpret_cast<const Q6KBlock*>(w);
                const int nb8 = n_in >> 5;
                const size_t shbytes = (size_t) NCOLS * (size_t) nb8 * 44;
                if (n_out >= 65536) {
                    constexpr int NW = 8, LPR = 8, RPW = WARP / LPR;
                    const unsigned blocks = unsigned(((std::size_t) n_out + NW * RPW - 1) / (NW * RPW));
                    native_q6k_multi_smem_kernel<NW, LPR, NCOLS><<<blocks, NW * WARP, shbytes, s>>>(wq, x, y, n_in, n_out);
                } else {
                    constexpr int NW = 8, LPR = 16, RPW = WARP / LPR;
                    const unsigned blocks = unsigned(((std::size_t) n_out + NW * RPW - 1) / (NW * RPW));
                    native_q6k_multi_smem_kernel<NW, LPR, NCOLS><<<blocks, NW * WARP, shbytes, s>>>(wq, x, y, n_in, n_out);
                }
                return;
            }
        }
        if (fast_mode != 0 && n_out % (WARPS * 4) == 0) {
            // ROWS rows a warp (research/mp22/q6k_v2_bench.mu, cold L2, net of the ~60us launch/event overhead):
            //   head 248320, qkv 10240, gate 6144, q 12288: R2 0.342 ms on qkv vs R1 0.378 / R4 0.411 (R2 best);
            //   out-proj [6144,2560] (n_out 2560): R1 0.244 ms vs R4 0.297 vs R2 0.356 (R1 best, 18% over R4);
            //   shared-expert gate/up [2560,640]: R1 0.057 ms vs R2 0.094 vs R4 0.156 (R1 best).
            // So: two rows a warp when the matrix is large (n_out >= MAYA_MMVQ_R2_MIN, default 6144), one row a
            // warp otherwise.  All three are the same kernel arithmetic and stay bitwise identical.
            static const int r2_min = [] {
                const char* v = std::getenv("MAYA_MMVQ_R2_MIN");
                return v != nullptr ? std::atoi(v) : 6144;
            }();
            const size_t shbytes = sizeof(Q81Block) * (size_t) NCOLS * F::KBY;
            const auto* wq = reinterpret_cast<const Q6KBlock*>(w);
            if (n_out >= r2_min) {
                constexpr int R = 2;
                const unsigned blocks = unsigned(n_out / (WARPS * R));
                if (fast_mode == 2)
                    native_q6k_fast_kernel<NCOLS, WARPS, R, 1><<<blocks, WARPS * WARP, shbytes, s>>>(wq, x, y, n_in, n_out);
                else
                    native_q6k_fast_kernel<NCOLS, WARPS, R, 0><<<blocks, WARPS * WARP, shbytes, s>>>(wq, x, y, n_in, n_out);
            } else {
                constexpr int R = 1;
                const unsigned blocks = unsigned(n_out / (WARPS * R));
                if (fast_mode == 2)
                    native_q6k_fast_kernel<NCOLS, WARPS, R, 1><<<blocks, WARPS * WARP, shbytes, s>>>(wq, x, y, n_in, n_out);
                else
                    native_q6k_fast_kernel<NCOLS, WARPS, R, 0><<<blocks, WARPS * WARP, shbytes, s>>>(wq, x, y, n_in, n_out);
            }
            return;
        }
    }
    const dim3 threads(WARP, WARPS);
    static const bool row_shape = [] {   // MAYA_MMVQ_ROW=0 restores llama.cpp's layouts
        const char* v = std::getenv("MAYA_MMVQ_ROW");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (row_shape && n_in / F::DIV >= F::BPI) {
        if constexpr (requires { F::share_act; }) {
            const int mode = g_small_r_mode >= 0 ? g_small_r_mode : (n_out >= 512 && n_out < 1024 ? 1 : 0);
            if (mode != 0 && n_out <= 1024) {
                if (mode == 1) {
                    const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
                    native_mmvq_multi_row_kernel<F, NCOLS><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out);
                    return;
                }
                if (mode == 2) {
                    constexpr int R2 = 2;
                    const unsigned blocks = unsigned((std::size_t(n_out) + WARPS * R2 - 1) / (WARPS * R2));
                    const size_t shbytes = sizeof(Q81Block) * (size_t) NCOLS * F::KBY;
                    native_mmvq_multi_rows_kernel<F, NCOLS, R2><<<blocks, WARPS * WARP, shbytes, s>>>(w, x, y, n_in, n_out);
                    return;
                }
                constexpr int R1 = 1;
                const unsigned blocks = unsigned((std::size_t(n_out) + WARPS * R1 - 1) / (WARPS * R1));
                const size_t shbytes = sizeof(Q81Block) * (size_t) NCOLS * F::KBY;
                native_mmvq_multi_rows_kernel<F, NCOLS, R1><<<blocks, WARPS * WARP, shbytes, s>>>(w, x, y, n_in, n_out);
                return;
            }
            constexpr int R = 4;   // rows a warp (4 warps a block, so 16 rows a block)
            const unsigned blocks = unsigned((std::size_t(n_out) + WARPS * R - 1) / (WARPS * R));
            const size_t shbytes = sizeof(Q81Block) * (size_t) NCOLS * F::KBY;
            native_mmvq_multi_rows_kernel<F, NCOLS, R><<<blocks, WARPS * WARP, shbytes, s>>>(w, x, y, n_in, n_out);
        } else {
            const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
            native_mmvq_multi_row_kernel<F, NCOLS><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out);
        }
    } else if (n_in / F::DIV < F::BPI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        if (g_small_row)
            native_mmvq_multi_row_kernel<F, NCOLS><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out);
        else
            native_mmvq_multi_kernel<F, NCOLS, WARPS, WARPS><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_mmvq_multi_kernel<F, NCOLS, WARPS, 1><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
}


// Single-column IQ4_NL GEMV fast path: stages the single Q8_1 activation row (biased u8, word sums, block scales)
// and the 256-entry 2-nibble IQ4 codebook in shared memory, then maps 16 lanes per output row with __musa_dot8_u32.
template<int NW, int LPR>
__launch_bounds__(NW * WARP, 2)
__global__ void native_iq4_nl_c1_kernel(const IQ4NLBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    static_assert(WARP % LPR == 0);
    constexpr int RPW = WARP / LPR;
    const int nb = n_in / 32;
    extern __shared__ char shraw[];
    float* s_dx = reinterpret_cast<float*>(shraw);
    unsigned* s_ub = reinterpret_cast<unsigned*>(s_dx + nb);
    int* s_su = reinterpret_cast<int*>(s_ub + nb * 8);
    uint16_t* s_tab = reinterpret_cast<uint16_t*>(s_su + nb * 8);

    const int tid = int(threadIdx.x);
    for (int i = tid; i < 256; i += NW * WARP) {
        const uint8_t lo = (uint8_t) (iq4nl_values[i & 15] + 128);
        const uint8_t hi = (uint8_t) (iq4nl_values[i >> 4] + 128);
        s_tab[i] = (uint16_t) lo | ((uint16_t) hi << 8);
    }
    for (int i = tid; i < nb * 8; i += NW * WARP) {
        const int kbx = i >> 3, j = i & 7;
        const unsigned ub = (unsigned) reinterpret_cast<const int*>(x[kbx].qs)[j] ^ 0x80808080u;
        s_ub[i] = ub;
        s_su[i] = (int) __musa_dot8_u32(ub, 0x01010101u, 0u) - 512;
    }
    for (int i = tid; i < nb; i += NW * WARP) s_dx[i] = __low2float(x[i].ds);
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
    const int r_in_w = lane / LPR, l_in_r = lane % LPR;
    const int row = (int(blockIdx.x) * NW + warp) * RPW + r_in_w;
    if (row >= n_out) return;
    const IQ4NLBlock* wr = w + (std::size_t) row * nb;
    float acc = 0.0f;

    for (int k = l_in_r; k < nb * 4; k += LPR) {
        const int kbx = k >> 2, iq = k & 3;
        const IQ4NLBlock* b = wr + kbx;
        const int q4 = load_int_b2(b->qs, iq);
        const uint32_t t01 = (uint32_t) s_tab[q4 & 0xff] | ((uint32_t) s_tab[(q4 >> 8) & 0xff] << 16);
        const uint32_t t23 = (uint32_t) s_tab[(q4 >> 16) & 0xff] | ((uint32_t) s_tab[(q4 >> 24) & 0xff] << 16);
        const unsigned vbx = __byte_perm(t01, t23, 0x6420);
        const unsigned vby = __byte_perm(t01, t23, 0x7531);
        const int svx = (int) __musa_dot8_u32(vbx, 0x01010101u, 0u) - 512;
        const int svy = (int) __musa_dot8_u32(vby, 0x01010101u, 0u) - 512;
        const int sumi = (int) __musa_dot8_u32(vbx, s_ub[kbx * 8 + iq], 0u) - 128 * (svx + s_su[kbx * 8 + iq])
                       + (int) __musa_dot8_u32(vby, s_ub[kbx * 8 + iq + 4], 0u) - 128 * (svy + s_su[kbx * 8 + iq + 4]) - 131072;
        acc += __half2float(b->d) * s_dx[kbx] * (float) sumi;
    }
#pragma unroll
    for (int o = 1; o < LPR; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o, WARP);
    if (l_in_r == 0) y[row] = acc;
}

__device__ __forceinline__ void q6k_stage_c1(const Q81Block* __restrict__ x, int nb8, int tid, int nthreads,
                                             uint4* __restrict__ s_ub4, int* __restrict__ s_su16,
                                             float* __restrict__ s_dx) {
    for (int i = tid; i < nb8 * 2; i += nthreads) {
        const int b8 = i >> 1;
        const int h = i & 1;
        const int* q = reinterpret_cast<const int*>(x[b8].qs) + h * 4;
        const unsigned u0 = (unsigned) q[0] ^ 0x80808080u;
        const unsigned u1 = (unsigned) q[1] ^ 0x80808080u;
        const unsigned u2 = (unsigned) q[2] ^ 0x80808080u;
        const unsigned u3 = (unsigned) q[3] ^ 0x80808080u;
        s_ub4[i] = make_uint4(u0, u1, u2, u3);
        unsigned s = q6k_udot(u0, 0x01010101u, 0u);
        s = q6k_udot(u1, 0x01010101u, s);
        s = q6k_udot(u2, 0x01010101u, s);
        s = q6k_udot(u3, 0x01010101u, s);
        s_su16[i] = -32 * ((int) s - 2048);
    }
    for (int i = tid; i < nb8; i += nthreads) s_dx[i] = __low2float(x[i].ds);
    __syncthreads();
}

__device__ __forceinline__ float q6k_c1_block_dot(const Q6KBlock* __restrict__ B, int c, int qh_chunk, int shift,
                                                  int sc_off, const uint4& ub0, const uint4& ub1, int su0, int su1,
                                                  float d8a, float d8b) {
    const uint4 ql4 = *reinterpret_cast<const uint4*>(B->ql + 16 * c);
    const uint4 qh4 = *reinterpret_cast<const uint4*>(B->qh + 16 * qh_chunk);
    const unsigned vl[4] = {ql4.x, ql4.y, ql4.z, ql4.w};
    const unsigned vh[4] = {qh4.x >> shift, qh4.y >> shift, qh4.z >> shift, qh4.w >> shift};
    const unsigned u0a[4] = {ub0.x, ub0.y, ub0.z, ub0.w};
    const unsigned u1a[4] = {ub1.x, ub1.y, ub1.z, ub1.w};
    unsigned dot0 = 0, sumc0 = 0, dot1 = 0, sumc1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned code0 = ((vl[j] >> 0) & 0x0f0f0f0fu) | ((vh[j] << 4) & 0x30303030u);
        const unsigned code1 = ((vl[j] >> 4) & 0x0f0f0f0fu) | (((vh[j] >> 4) << 4) & 0x30303030u);
        dot0 = q6k_udot(code0, u0a[j], dot0);
        sumc0 = q6k_udot(code0, 0x01010101u, sumc0);
        dot1 = q6k_udot(code1, u1a[j], dot1);
        sumc1 = q6k_udot(code1, 0x01010101u, sumc1);
    }
    const int dp0 = (int) dot0 - ((int) sumc0 << 7) + su0;
    const int dp1 = (int) dot1 - ((int) sumc1 << 7) + su1;
    const int8_t* sc = B->scales + sc_off;
    return __half2float(B->d) * (d8a * (float) (dp0 * (int) sc[0]) + d8b * (float) (dp1 * (int) sc[4]));
}

// Single-column Q6_K GEMV fast path: stages the single Q8_1 activation row (biased u8, 16-byte word sums,
// block scales) in shared memory, loads 16-byte ql/qh chunks, and uses __musa_dot8_u32.
template<int NW, int LPR>
__launch_bounds__(NW * WARP, 1)
__global__ void native_q6k_c1_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                     float* __restrict__ y, int n_in, int n_out) {
    static_assert(WARP % LPR == 0 && LPR >= 8);
    constexpr int RPW = WARP / LPR;
    const int nb8 = n_in >> 5, nblk = n_in >> 8, tid = int(threadIdx.x);
    extern __shared__ char shraw[];
    uint4* s_ub4 = reinterpret_cast<uint4*>(shraw);
    int* s_su16 = reinterpret_cast<int*>(s_ub4 + nb8 * 2);
    float* s_dx = reinterpret_cast<float*>(s_su16 + nb8 * 2);
    q6k_stage_c1(x, nb8, tid, NW * WARP, s_ub4, s_su16, s_dx);

    const int warp = tid >> 5, lane = tid & 31;
    const int r_in_w = lane / LPR, l_in_r = lane & (LPR - 1);
    const int row = (int(blockIdx.x) * NW + warp) * RPW + r_in_w;
    const int c = l_in_r & 7, qh_chunk = (c >> 2) * 2 + (c & 1), shift = 2 * ((c >> 1) & 1);
    const int bq8 = 4 * (c >> 2) + ((c >> 1) & 1), half_idx = c & 1, sc_off = 8 * (c >> 2) + (c & 3);
    const int b_step = LPR >> 3, b_init = l_in_r >> 3;

    float acc = 0.0f;
    if (row < n_out) {
        const Q6KBlock* wr = w + (std::size_t) row * nblk;
        for (int b = b_init; b < nblk; b += b_step) {
            const int x_base0 = (b * 8 + bq8) * 2 + half_idx;
            const int x_base1 = (b * 8 + bq8 + 2) * 2 + half_idx;
            acc += q6k_c1_block_dot(wr + b, c, qh_chunk, shift, sc_off, s_ub4[x_base0], s_ub4[x_base1],
                                    s_su16[x_base0], s_su16[x_base1], s_dx[b * 8 + bq8], s_dx[b * 8 + bq8 + 2]);
        }
    }
#pragma unroll
    for (int o = 1; o < LPR; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o, WARP);
    if (l_in_r == 0 && row < n_out) y[row] = acc;
}

template<int NW, int LPR>
__launch_bounds__(NW * WARP, 1)
__global__ void native_q6k_pair_c1_kernel(const Q6KBlock* __restrict__ wg, const Q6KBlock* __restrict__ wu,
                                          const Q81Block* __restrict__ x, float* __restrict__ yg,
                                          float* __restrict__ yu, int n_in, int n_out) {
    static_assert(WARP % LPR == 0 && LPR >= 8);
    constexpr int RPW = WARP / LPR;
    const int nb8 = n_in >> 5, nblk = n_in >> 8, tid = int(threadIdx.x);
    extern __shared__ char shraw[];
    uint4* s_ub4 = reinterpret_cast<uint4*>(shraw);
    int* s_su16 = reinterpret_cast<int*>(s_ub4 + nb8 * 2);
    float* s_dx = reinterpret_cast<float*>(s_su16 + nb8 * 2);
    q6k_stage_c1(x, nb8, tid, NW * WARP, s_ub4, s_su16, s_dx);

    const int warp = tid >> 5, lane = tid & 31;
    const int r_in_w = lane / LPR, l_in_r = lane & (LPR - 1);
    const int row = (int(blockIdx.x) * NW + warp) * RPW + r_in_w;
    const int c = l_in_r & 7, qh_chunk = (c >> 2) * 2 + (c & 1), shift = 2 * ((c >> 1) & 1);
    const int bq8 = 4 * (c >> 2) + ((c >> 1) & 1), half_idx = c & 1, sc_off = 8 * (c >> 2) + (c & 3);
    const int b_step = LPR >> 3, b_init = l_in_r >> 3;

    float accg = 0.0f, accu = 0.0f;
    if (row < n_out) {
        const Q6KBlock* wgr = wg + (std::size_t) row * nblk;
        const Q6KBlock* wur = wu + (std::size_t) row * nblk;
        for (int b = b_init; b < nblk; b += b_step) {
            const int x_base0 = (b * 8 + bq8) * 2 + half_idx;
            const int x_base1 = (b * 8 + bq8 + 2) * 2 + half_idx;
            const uint4 ub0 = s_ub4[x_base0], ub1 = s_ub4[x_base1];
            const int su0 = s_su16[x_base0], su1 = s_su16[x_base1];
            const float d8a = s_dx[b * 8 + bq8], d8b = s_dx[b * 8 + bq8 + 2];
            accg += q6k_c1_block_dot(wgr + b, c, qh_chunk, shift, sc_off, ub0, ub1, su0, su1, d8a, d8b);
            accu += q6k_c1_block_dot(wur + b, c, qh_chunk, shift, sc_off, ub0, ub1, su0, su1, d8a, d8b);
        }
    }
#pragma unroll
    for (int o = 1; o < LPR; o <<= 1) {
        accg += __shfl_xor_sync(0xffffffffu, accg, o, WARP);
        accu += __shfl_xor_sync(0xffffffffu, accu, o, WARP);
    }
    if (l_in_r == 0 && row < n_out) { yg[row] = accg; yu[row] = accu; }
}

template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= 8");
    }
}

void validate_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_NCOLS) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + cudaGetErrorString(error));
    }
}

template<typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_small_mmvq_kernel<Weight, Qi, true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_small_mmvq_kernel<Weight, Qi, false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

template<typename Weight, int Qi>
void small_f32(const void* weights, const float* x, void* scratch_q8_1,
               float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    small_mmvq<Weight, Qi>(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

} // namespace

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
void native_mmvq_set_small_r(bool on) { g_small_r_mode = on ? 1 : 0; }
void native_mmvq_set_small_r_mode(int mode) { g_small_r_mode = mode; }
void native_mmvq_set_small_row(bool on) { g_small_row = on; }
bool native_mmvq_multi_exact() { return g_multi_exact; }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    native_quantize_q8_1_kernel<<<blocks, QUANT_THREADS, 0,
                                 static_cast<cudaStream_t>(stream)>>>(x, static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / QK < VDR * WARPS * WARP / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q5_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q5_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    // Validate all outputs before enqueueing the first operation.
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q5_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q2_0_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q2_0_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q2_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q3_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q3_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q3_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < 4 * WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_iq4_xs_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_iq4_xs_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_iq4_xs_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q4_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q4_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q4_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    static const bool row_shape = [] {   // MAYA_MMVQ_ROW=0 restores llama.cpp's layout
        const char* v = std::getenv("MAYA_MMVQ_ROW");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // The 16-byte kernel is 1.24x faster in isolation (157.6 against 126.9 GB/s) and bit-equal in accuracy
    // (teacher-forced 35/39, the same as the 4-byte mapping), but end to end it measured neutral
    // (69.4 against 69.6 ms/token at 32K): the dense projections are 37% of a layer and in the engine they are
    // not load-width bound.  Off by default; MAYA_MMVQ_WIDE=1 enables it.
    static const bool wide = [] {
        const char* v = std::getenv("MAYA_MMVQ_WIDE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static const int fast_mode = [] {
        const char* v = std::getenv("MAYA_MMVQ_FAST");
        return v != nullptr ? std::atoi(v) : 1;
    }();
    if (row_shape && wide) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6k_wide_kernel<<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_out, (int) (n_in / 256));
    } else if (row_shape && fast_mode == 1 && n_in / 32 <= 512) {
        const int nb8 = n_in >> 5;
        const size_t shbytes = (size_t) nb8 * 2 * sizeof(uint4) + (size_t) nb8 * 2 * sizeof(int) + (size_t) nb8 * sizeof(float);
        if (n_out <= 1024 || n_in >= 4096) {
            const unsigned blocks = unsigned((std::size_t(n_out) + 7) / 8);
            native_q6k_c1_kernel<8, 32><<<blocks, 8 * WARP, shbytes, s>>>(w, x, y, n_in, n_out);
        } else if (n_out >= 65536) {
            const unsigned blocks = unsigned((std::size_t(n_out) + 15) / 16);
            native_q6k_c1_kernel<8, 16><<<blocks, 8 * WARP, shbytes, s>>>(w, x, y, n_in, n_out);
        } else {
            const unsigned blocks = unsigned((std::size_t(n_out) + 31) / 32);
            native_q6k_c1_kernel<16, 16><<<blocks, 16 * WARP, shbytes, s>>>(w, x, y, n_in, n_out);
        }
    } else if (row_shape) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_mmvq_row_kernel<Q6KTraits><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out);
    } else if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q6_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q40Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q50Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    static const int fast_mode = [] {
        const char* v = std::getenv("MAYA_MMVQ_FAST");
        return v != nullptr ? std::atoi(v) : 1;
    }();
    if (fast_mode == 1 && ncols == 1 && n_in % 32 == 0 && n_in / 32 <= 256 && n_out >= 512) {
        validate_shape(n_in, ncols, 32);
        validate_pointer(weights);
        validate_pointer(x_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        constexpr int NW = 4, LPR = 16, RPW = WARP / LPR;
        const unsigned blocks = unsigned((std::size_t(n_out) + NW * RPW - 1) / (NW * RPW));
        const std::size_t shbytes = std::size_t(n_in / 32) * 68;
        native_q8_0_c1_kernel<NW, LPR><<<blocks, NW * WARP, shbytes, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const Q80Block*>(weights), static_cast<const Q81Block*>(x_q8_1), y, n_in, n_out);
        launch_check();
        return;
    }
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q80Block, 8>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_q6k_pair_mmvq(const void* w_gate, const void* w_up, const void* x_q8_1, float* y_gate, float* y_up,
                          int n_in, int n_out, int ncols, void* stream) {
    static const int fast_mode = [] {
        const char* v = std::getenv("MAYA_MMVQ_FAST");
        return v != nullptr ? std::atoi(v) : 1;
    }();
    if (fast_mode != 1 || n_in <= 0 || n_in % 256 != 0 || n_out <= 0 || ncols < 1 || ncols > 8)
        return false;
    if (w_gate == nullptr || w_up == nullptr || x_q8_1 == nullptr || y_gate == nullptr || y_up == nullptr) return false;
    const auto* wg = reinterpret_cast<const Q6KBlock*>(w_gate);
    const auto* wu = reinterpret_cast<const Q6KBlock*>(w_up);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncols == 1) {
        if (n_in / 32 > 512) return false;
        const int nb8 = n_in >> 5;
        const size_t shbytes = (size_t) nb8 * 2 * sizeof(uint4) + (size_t) nb8 * 2 * sizeof(int) + (size_t) nb8 * sizeof(float);
        const unsigned blocks = unsigned((std::size_t(n_out) + 7) / 8);
        native_q6k_pair_c1_kernel<8, 32><<<blocks, 8 * WARP, shbytes, s>>>(wg, wu, xq, y_gate, y_up, n_in, n_out);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("native_q6k_pair_mmvq: ") + cudaGetErrorString(e));
        return true;
    }
    if (ncols >= 2 && ncols <= 4 && n_in <= 4096) {
        constexpr int NW = 8, LPR = 32, RPW = WARP / LPR;
        const unsigned blocks = unsigned(((std::size_t) n_out + NW * RPW - 1) / (NW * RPW));
        const size_t shbytes = (size_t) ncols * (size_t) (n_in >> 5) * 44;
        switch (ncols) {
            case 2: native_q6k_pair_multi_smem_kernel<NW, LPR, 2><<<blocks, NW * WARP, shbytes, s>>>(wg, wu, xq, y_gate, y_up, n_in, n_out); break;
            case 3: native_q6k_pair_multi_smem_kernel<NW, LPR, 3><<<blocks, NW * WARP, shbytes, s>>>(wg, wu, xq, y_gate, y_up, n_in, n_out); break;
            default: native_q6k_pair_multi_smem_kernel<NW, LPR, 4><<<blocks, NW * WARP, shbytes, s>>>(wg, wu, xq, y_gate, y_up, n_in, n_out); break;
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("native_q6k_pair_mmvq: ") + cudaGetErrorString(e));
        return true;
    }
    if (n_out % WARPS != 0) return false;
    const unsigned blocks = unsigned(n_out / WARPS);
    const size_t shbytes = sizeof(Q81Block) * (size_t) ncols * 8;
    switch (ncols) {
        case 2: native_q6k_fast2_kernel<2, WARPS><<<blocks, WARPS * WARP, shbytes, s>>>(wg, wu, xq, y_gate, y_up, n_in, n_out); break;
        case 3: native_q6k_fast2_kernel<3, WARPS><<<blocks, WARPS * WARP, shbytes, s>>>(wg, wu, xq, y_gate, y_up, n_in, n_out); break;
        case 4: native_q6k_fast2_kernel<4, WARPS><<<blocks, WARPS * WARP, shbytes, s>>>(wg, wu, xq, y_gate, y_up, n_in, n_out); break;
        case 5: native_q6k_fast2_kernel<5, WARPS><<<blocks, WARPS * WARP, shbytes, s>>>(wg, wu, xq, y_gate, y_up, n_in, n_out); break;
        case 6: native_q6k_fast2_kernel<6, WARPS><<<blocks, WARPS * WARP, shbytes, s>>>(wg, wu, xq, y_gate, y_up, n_in, n_out); break;
        case 7: native_q6k_fast2_kernel<7, WARPS><<<blocks, WARPS * WARP, shbytes, s>>>(wg, wu, xq, y_gate, y_up, n_in, n_out); break;
        default: native_q6k_fast2_kernel<8, WARPS><<<blocks, WARPS * WARP, shbytes, s>>>(wg, wu, xq, y_gate, y_up, n_in, n_out); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native_q6k_pair_mmvq: ") + cudaGetErrorString(e));
    return true;
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    static const bool iq4_old = [] { const char* v = std::getenv("MAYA_MMVQ_IQ4_OLD"); return v != nullptr && std::atoi(v) != 0; }();
    if (!iq4_old) {
        validate_shape(n_in, ncols, 32);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        if (ncols == 1) {
            if (n_in / 32 <= 256) {
                constexpr int NW = 4, LPR = 16, RPW = WARP / LPR;
                const unsigned blocks = unsigned((std::size_t(n_out) + NW * RPW - 1) / (NW * RPW));
                const std::size_t shbytes = std::size_t(n_in / 32) * 68 + 512;
                native_iq4_nl_c1_kernel<NW, LPR><<<blocks, NW * WARP, shbytes, static_cast<cudaStream_t>(stream)>>>(
                    static_cast<const IQ4NLBlock*>(weights), static_cast<const Q81Block*>(x_q8_1), y, n_in, n_out);
            } else {
                launch_multi_n<IQ4NLFastTraits, 1>(weights, x_q8_1, y, n_in, n_out, static_cast<cudaStream_t>(stream));
            }
        } else if (ncols >= 2 && ncols <= 4 && 1024 + (std::size_t) ncols * (std::size_t) (n_in / 32) * 44 <= 46 * 1024) {
            constexpr int NW = 8, LPR = 8, RPW = WARP / LPR;
            const unsigned blocks = unsigned((std::size_t(n_out) + NW * RPW - 1) / (NW * RPW));
            const std::size_t shbytes = 1024 + (std::size_t) ncols * (std::size_t) (n_in / 32) * 44;
            const auto* wq = static_cast<const IQ4NLBlock*>(weights);
            const auto* xq = static_cast<const Q81Block*>(x_q8_1);
            const auto cs = static_cast<cudaStream_t>(stream);
            switch (ncols) {
                case 2: native_iq4_nl_multi_smem_kernel<NW, LPR, 2><<<blocks, NW * WARP, shbytes, cs>>>(wq, xq, y, n_in, n_out); break;
                case 3: native_iq4_nl_multi_smem_kernel<NW, LPR, 3><<<blocks, NW * WARP, shbytes, cs>>>(wq, xq, y, n_in, n_out); break;
                default: native_iq4_nl_multi_smem_kernel<NW, LPR, 4><<<blocks, NW * WARP, shbytes, cs>>>(wq, xq, y, n_in, n_out); break;
            }
        } else {
            launch_multi<IQ4NLFastTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        }
        launch_check();
        return;
    }
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<IQ4NLBlock, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 8 || ggml_type == 11 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 16: case 17: case 18: case 19: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
    switch (ggml_type) {
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 16: case 17: case 18: case 19: case 21: case 22: case 29:
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}

} // namespace strata::kernels
