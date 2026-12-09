// src/kernels/cuda/dequant_bf16.cu - see include/strata/kernels/dequant_bf16.hpp.
//
// Arithmetic transcribed from ggml/src/ggml-quants.c at the pinned llama.cpp (MIT License, Copyright (c) 2023-2026
// The ggml authors): dequantize_row_q2_0/q4_0/q5_0/q8_0/q3_K/q4_K/q5_K/q6_K/iq4_nl/iq4_xs.
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/musa_fast.hpp"

#include <cuda_fp16.h>
#ifdef STRATA_USE_MUSA
#include <mma.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#endif
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float h2f(const uint8_t* p) {
    return __half2float(__ushort_as_half((uint16_t) (p[0] | (p[1] << 8))));
}
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);          // round to nearest even
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ void put(uint16_t* o, int i, float v) { o[i] = f2bf(v); }
struct H16 { uint16_t v; };
__device__ __forceinline__ void put(H16* o, int i, float v) { o[i].v = __half_as_ushort(__float2half_rn(v)); }
__device__ __forceinline__ void put(float* o, int i, float v) { o[i] = v; }

__constant__ int8_t kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// One 32-element group `g` (row-major over the whole slice); `out` points at that group's 32 outputs.
template <int TYPE, typename T>
__device__ __forceinline__ void group32(const uint8_t* row_blocks, int gi_in_row, T* out) {
    if constexpr (TYPE == 42) {                                   // Q2_0: 64 per block of 18 B
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 2) * 18;
        const float d = h2f(b);
        const int e0 = (gi_in_row % 2) * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int e = e0 + j;
            const int q = (b[2 + e / 4] >> ((e % 4) * 2)) & 3;
            put(out, j, (float) (q - 1) * d);
        }
    } else if constexpr (TYPE == 2) {                              // Q4_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 18;
        const float d = h2f(b);
        for (int j = 0; j < 16; ++j) {
            put(out, j, (float) ((b[2 + j] & 0x0F) - 8) * d);
            put(out, j + 16, (float) ((b[2 + j] >> 4) - 8) * d);
        }
    } else if constexpr (TYPE == 6) {                              // Q5_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 22;
        const float d = h2f(b);
        const uint32_t qh = (uint32_t) b[2] | ((uint32_t) b[3] << 8) | ((uint32_t) b[4] << 16) | ((uint32_t) b[5] << 24);
        for (int j = 0; j < 16; ++j) {
            const int xh0 = ((qh >> j) << 4) & 0x10;
            const int xh1 = (qh >> (j + 12)) & 0x10;
            put(out, j, (float) (((b[6 + j] & 0x0F) | xh0) - 16) * d);
            put(out, j + 16, (float) (((b[6 + j] >> 4) | xh1) - 16) * d);
        }
    } else if constexpr (TYPE == 8) {                              // Q8_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 34;
        const float d = h2f(b);
        for (int j = 0; j < 32; ++j) put(out, j, (float) (int8_t) b[2 + j] * d);
    } else if constexpr (TYPE == 20) {                             // IQ4_NL
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 18;
        const float d = h2f(b);
        for (int j = 0; j < 16; ++j) {
            put(out, j, d * (float) kv_iq4nl[b[2 + j] & 0xf]);
            put(out, j + 16, d * (float) kv_iq4nl[b[2 + j] >> 4]);
        }
    } else if constexpr (TYPE == 11) {                             // Q3_K: hmask[32] qs[64] scales[12] d
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 110;
        const int gi = gi_in_row % 8, n = gi / 4, jj = gi % 4;
        const uint8_t* hm = b;
        const uint8_t* q = b + 32 + n * 32;
        const uint8_t* sc = b + 96;
        const float d_all = h2f(b + 108);
        uint32_t aux[4];
        memcpy(aux, sc, 12);
        const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu, tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
        const int shift = 2 * jj;
        const uint8_t m = (uint8_t) (1u << (n * 4 + jj));
        for (int t = 0; t < 32; ++t) {
            const int is = n * 8 + jj * 2 + (t >= 16 ? 1 : 0);
            const float dl = d_all * (float) (scales[is] - 32);
            put(out, t, dl * (float) ((int) ((q[t] >> shift) & 3) - ((hm[t] & m) ? 0 : 4)));
        }
    } else if constexpr (TYPE == 12) {                             // Q4_K: d dmin scales[12] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 144;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* q = b + 16 + 32 * j64;
        for (int l = 0; l < 32; ++l) put(out, l, d1 * (float) (hi ? (q[l] >> 4) : (q[l] & 0xF)) - m1);
    } else if constexpr (TYPE == 13) {                             // Q5_K: d dmin scales[12] qh[32] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 176;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + 32 * j64;
        const uint8_t u = (uint8_t) (1u << (2 * j64 + hi));
        for (int l = 0; l < 32; ++l) {
            const int nib = hi ? (ql[l] >> 4) : (ql[l] & 0xF);
            put(out, l, d1 * (float) (nib + ((qh[l] & u) ? 16 : 0)) - m1);
        }
    } else if constexpr (TYPE == 14) {                             // Q6_K: ql[128] qh[64] scales[16] d
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 210;
        const int gi = gi_in_row % 8, n = gi / 4, qu = gi % 4;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f(b + 208);
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            int q;
            if (qu == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (qu == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (qu == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            put(out, l, d * (float) sc[is + 2 * qu] * (float) (q - 32));
        }
    } else if constexpr (TYPE == 23) {                             // IQ4_XS: d scales_h scales_l[4] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 136;
        const int ib = gi_in_row % 8;
        const float d = h2f(b);
        const uint16_t scales_h = (uint16_t) (b[2] | (b[3] << 8));
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib;
        for (int j = 0; j < 16; ++j) {
            put(out, j, dl * (float) kv_iq4nl[qs[j] & 0xf]);
            put(out, j + 16, dl * (float) kv_iq4nl[qs[j] >> 4]);
        }
    }
}

template <int TYPE, typename T>
__global__ void dequant_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, int64_t rows,
                               int64_t groups_per_row, T* __restrict__ out) {
    const int64_t g = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= rows * groups_per_row) return;
    const int64_t r = g / groups_per_row, gi = g % groups_per_row;
    group32<TYPE>(blocks + (row0 + r) * row_bytes, (int) gi, out + r * groups_per_row * 32 + gi * 32);
}

// Q8_0 -> f16, 8 values a thread: one 16-byte store each, so a warp writes 512 contiguous bytes (the generic kernel's
// thread wrote a whole 64-byte group alone - 32 scattered segments per warp store, ~6x off the bandwidth; the prompt
// path's dense GEMMs dequantize every 256-token sub-batch).  Same arithmetic as group32<8>.
__global__ void dequant_q8_0_f16_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, int64_t rows,
                                        int64_t runs_per_row, uint4* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * runs_per_row) return;
    const int64_t r = i / runs_per_row, c8 = i % runs_per_row;
    const uint8_t* b = blocks + (row0 + r) * row_bytes + (c8 / 4) * 34;
    const float d = __half2float(__ushort_as_half(*(const uint16_t*) b));
    const uint16_t* q = (const uint16_t*) (b + 2 + (c8 % 4) * 8);
    uint32_t h[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint16_t w = q[k];
        const __half lo = __float2half_rn((float) (int8_t) (w & 0xff) * d);
        const __half hi = __float2half_rn((float) (int8_t) (w >> 8) * d);
        h[k] = (uint32_t) __half_as_ushort(lo) | ((uint32_t) __half_as_ushort(hi) << 16);
    }
    out[i] = make_uint4(h[0], h[1], h[2], h[3]);
}

// Q4_K / Q5_K / Q6_K -> f16 the same way: 8 values (a quarter of one 32-value group) a thread, one 16-byte store; the
// expressions are group32's, value for value.  (The prompt path's KDA/DSA projections are Q5_K: ~2 s of a 2.6k prompt
// per GPU went to the generic kernel; a Q4_K attention cost 13-19% of prefill there.)
template <int TYPE>
__global__ void dequant_k_f16_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, int64_t rows,
                                     int64_t runs_per_row, uint4* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * runs_per_row) return;
    const int64_t r = i / runs_per_row, c8 = i % runs_per_row;
    const int k = (int) (c8 % 32), gi = k / 4, l0 = (k % 4) * 8;
    __half v[8];
    if constexpr (TYPE == 12) {
        const uint8_t* b = blocks + (row0 + r) * row_bytes + (c8 / 32) * 144;
        const int j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* q = b + 16 + 32 * j64;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int l = l0 + t;
            v[t] = __float2half_rn(d1 * (float) (hi ? (q[l] >> 4) : (q[l] & 0xF)) - m1);
        }
    } else if constexpr (TYPE == 13) {
        const uint8_t* b = blocks + (row0 + r) * row_bytes + (c8 / 32) * 176;
        const int j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + 32 * j64;
        const uint8_t u = (uint8_t) (1u << (2 * j64 + hi));
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int l = l0 + t;
            const int nib = hi ? (ql[l] >> 4) : (ql[l] & 0xF);
            v[t] = __float2half_rn(d1 * (float) (nib + ((qh[l] & u) ? 16 : 0)) - m1);
        }
    } else {   // 14: Q6_K
        const uint8_t* b = blocks + (row0 + r) * row_bytes + (c8 / 32) * 210;
        const int n = gi / 4, qu = gi % 4;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f(b + 208);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int l = l0 + t;
            const int is = l / 16;
            int q;
            if (qu == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (qu == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (qu == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            v[t] = __float2half_rn(d * (float) sc[is + 2 * qu] * (float) (q - 32));
        }
    }
    uint32_t h[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
        h[t] = (uint32_t) __half_as_ushort(v[2 * t]) | ((uint32_t) __half_as_ushort(v[2 * t + 1]) << 16);
    out[i] = make_uint4(h[0], h[1], h[2], h[3]);
}

bool geometry(int type, int& block_elems, int& block_bytes) {
    switch (type) {
    case 2: block_elems = 32; block_bytes = 18; return true;
    case 6: block_elems = 32; block_bytes = 22; return true;
    case 8: block_elems = 32; block_bytes = 34; return true;
    case 20: block_elems = 32; block_bytes = 18; return true;
    case 11: block_elems = 256; block_bytes = 110; return true;
    case 12: block_elems = 256; block_bytes = 144; return true;
    case 13: block_elems = 256; block_bytes = 176; return true;
    case 14: block_elems = 256; block_bytes = 210; return true;
    case 23: block_elems = 256; block_bytes = 136; return true;
    case 42: block_elems = 64; block_bytes = 18; return true;
    default: return false;
    }
}

template <typename T>
void launch(int type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, T* out, void* stream) {
    int be = 0, bb = 0;
    if (!geometry(type, be, bb) || cols % be != 0 || rows <= 0) {
        std::fprintf(stderr, "dequant: unsupported type %d or shape %lld x %lld\n", type, (long long) rows,
                     (long long) cols);
        std::exit(1);
    }
    const int64_t row_bytes = cols / be * bb, gpr = cols / 32, total = rows * gpr;
    const unsigned grid = (unsigned) ((total + 255) / 256);
    const uint8_t* p = (const uint8_t*) blocks;
    cudaStream_t st = (cudaStream_t) stream;
#define STRATA_DQ(TY) dequant_kernel<TY, T><<<grid, 256, 0, st>>>(p, row_bytes, row0, rows, gpr, out); break
    switch (type) {
    case 2: STRATA_DQ(2);
    case 6: STRATA_DQ(6);
    case 8: STRATA_DQ(8);
    case 11: STRATA_DQ(11);
    case 12: STRATA_DQ(12);
    case 13: STRATA_DQ(13);
    case 14: STRATA_DQ(14);
    case 20: STRATA_DQ(20);
    case 23: STRATA_DQ(23);
    case 42: STRATA_DQ(42);
    }
#undef STRATA_DQ
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "dequant launch: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

}  // namespace

bool dequant_bf16_supported(int ggml_type) noexcept {
    int a, b;
    return geometry(ggml_type, a, b);
}

namespace {
// plan v0.3 P6: the i-quant formats (llama.cpp's dequantizers, iq_kernels.cu)
bool iq_only(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29; }
}  // namespace

void dequant_bf16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                  void* stream) {
    launch<uint16_t>(ggml_type, blocks, row0, rows, cols, out, stream);
}


// Coalesced 32-lane/block Q6_U8_288 -> FP16 dequant (2D grid: x=nb, y=ceil(rows/8), 256 thr):
// 256B coalesced uint2 loads + fmaf + 512B coalesced uint4 stores, zero 64-bit div/mod (2.56x, 621 GB/s, bit-exact).
__global__ void __launch_bounds__(256)
dequant_q6_u8_288_f16_coal32_kernel(const uint8_t* __restrict__ blocks, int64_t rb, int64_t row0,
                                    int64_t rows, int nb, uint4* __restrict__ out) {
    const int w = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int64_t r = (int64_t) blockIdx.y * 8 + w;
    if (r >= rows) return;
    const int bi = (int) blockIdx.x;
    const uint8_t* blk = blocks + (size_t) (row0 + r) * (size_t) rb + (size_t) bi * 288u;
    const int g = lane >> 1;
    const float ds = __half2float(*(const __half*) blk) * (float) ((const int8_t*) (blk + 16))[g];
    const float off = -32.0f * ds;
    const uint2 qw = ((const uint2*) (blk + 32))[lane];
    __half2 h0 = __floats2half2_rn(fmaf((float) ((qw.x >> 0) & 0xFFu), ds, off), fmaf((float) ((qw.x >> 8) & 0xFFu), ds, off));
    __half2 h1 = __floats2half2_rn(fmaf((float) ((qw.x >> 16) & 0xFFu), ds, off), fmaf((float) ((qw.x >> 24) & 0xFFu), ds, off));
    __half2 h2 = __floats2half2_rn(fmaf((float) ((qw.y >> 0) & 0xFFu), ds, off), fmaf((float) ((qw.y >> 8) & 0xFFu), ds, off));
    __half2 h3 = __floats2half2_rn(fmaf((float) ((qw.y >> 16) & 0xFFu), ds, off), fmaf((float) ((qw.y >> 24) & 0xFFu), ds, off));
    uint4 u;
    u.x = *(const uint32_t*) &h0; u.y = *(const uint32_t*) &h1;
    u.z = *(const uint32_t*) &h2; u.w = *(const uint32_t*) &h3;
    out[((size_t) r * (size_t) nb + (size_t) bi) * 32u + lane] = u;
}
__global__ void dequant_q6_u8_288_f32_kernel(const uint8_t* __restrict__ blocks, int64_t rb, int64_t row0,
                                             int64_t rows, int64_t runs, float4* __restrict__ out) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = rows * runs;
    if (idx >= total) return;
    const int64_t r = idx / runs, run = idx % runs;
    const int64_t bi = run >> 4;
    const int g = (int) (run & 15);
    const uint8_t* blk = blocks + (size_t) (row0 + r) * (size_t) rb + (size_t) bi * 288u;
    const float ds = __half2float(*(const __half*) blk) * (float) ((const int8_t*) (blk + 16))[g];
    const uint4 qw = *(const uint4*) (blk + 32 + 16 * g);
    auto mk = [&](uint32_t w) -> float4 {
        return make_float4(((int) ((w >> 0) & 0xFFu) - 32) * ds, ((int) ((w >> 8) & 0xFFu) - 32) * ds,
                           ((int) ((w >> 16) & 0xFFu) - 32) * ds, ((int) ((w >> 24) & 0xFFu) - 32) * ds);
    };
    out[idx * 4 + 0] = mk(qw.x); out[idx * 4 + 1] = mk(qw.y);
    out[idx * 4 + 2] = mk(qw.z); out[idx * 4 + 3] = mk(qw.w);
}

void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream) {
    if (ggml_type == 102 && cols % 256 == 0 && rows > 0 && ((uintptr_t) out & 15u) == 0) {
        const int nb = (int) (cols / 256);
        const int64_t rb = (int64_t) nb * 288;
        const dim3 grid((unsigned) nb, (unsigned) ((rows + 7) / 8));
        dequant_q6_u8_288_f16_coal32_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            (const uint8_t*) blocks, rb, row0, rows, nb, reinterpret_cast<uint4*>(out));
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "dequant q6_u8 launch: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    if (iq_only(ggml_type)) {
        iq_dequant_f16(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows * cols,
                       out, stream);
        return;
    }
    if (ggml_type == 8 && cols % 32 == 0 && rows > 0 && ((uintptr_t) out & 15u) == 0 && ((uintptr_t) blocks & 1u) == 0) {
        const int64_t runs = cols / 8, total = rows * runs;
        dequant_q8_0_f16_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            (const uint8_t*) blocks, cols / 32 * 34, row0, rows, runs, reinterpret_cast<uint4*>(out));
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "dequant launch: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    if ((ggml_type == 12 || ggml_type == 13 || ggml_type == 14) && cols % 256 == 0 && rows > 0 &&
        ((uintptr_t) out & 15u) == 0) {
        const int64_t runs = cols / 8, total = rows * runs,
                      rb = cols / 256 * (ggml_type == 12 ? 144 : ggml_type == 13 ? 176 : 210);
        const unsigned grid = (unsigned) ((total + 255) / 256);
        if (ggml_type == 12)
            dequant_k_f16_kernel<12><<<grid, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) blocks, rb, row0, rows,
                                                                            runs, reinterpret_cast<uint4*>(out));
        else if (ggml_type == 13)
            dequant_k_f16_kernel<13><<<grid, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) blocks, rb, row0, rows,
                                                                            runs, reinterpret_cast<uint4*>(out));
        else
            dequant_k_f16_kernel<14><<<grid, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) blocks, rb, row0, rows,
                                                                            runs, reinterpret_cast<uint4*>(out));
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "dequant launch: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    launch<H16>(ggml_type, blocks, row0, rows, cols, reinterpret_cast<H16*>(out), stream);
}

void dequant_f32(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, float* out, void* stream) {
    if (ggml_type == 102 && cols % 256 == 0 && rows > 0 && ((uintptr_t) out & 15u) == 0) {
        const int64_t runs = cols / 16, total = rows * runs, rb = cols / 256 * 288;
        dequant_q6_u8_288_f32_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            (const uint8_t*) blocks, rb, row0, rows, runs, reinterpret_cast<float4*>(out));
        return;
    }
    if (iq_only(ggml_type)) {
        iq_dequant_f32(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows * cols,
                       out, stream);
        return;
    }
    launch<float>(ggml_type, blocks, row0, rows, cols, out, stream);
}

}  // namespace strata::kernels

namespace strata::kernels::glmf {
namespace {

struct block_q8_1_res {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_1_res) == 36, "q8_1 size");

__device__ __forceinline__ float res_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float res_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ void res_q8_1_store_warp(float v, block_q8_1_res* dst, int lane) {
    const float amax = res_warp_max(fabsf(v));
    const float sum = res_warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

struct ResidentRouteArgs {
    const float* logits;
    const float* bias;
    int n_expert;
    int k;
    float w_scale;
    int norm_w;
    int layer;
    MoeDev d;
    const float* sh_gate;
    const float* sh_up;
    float sh_limit;
    int n_ff_sh;
    block_q8_1_res* sh_hq;
    int norm_mode;
    const int* skip;
};

constexpr int kResRouteThreads = 384;

__global__ void __launch_bounds__(kResRouteThreads)
moe_route_resident_kernel(const ResidentRouteArgs a) {
    if (a.skip != nullptr && *a.skip) return;
    const int tid = threadIdx.x, lane = tid & 31;
    if (blockIdx.x > 0) {
        const int i = (blockIdx.x - 1) * kResRouteThreads + tid;
        if (i >= a.n_ff_sh) return;
        const float g = fminf(a.sh_gate[i], a.sh_limit);
        const float u = fminf(fmaxf(a.sh_up[i], -a.sh_limit), a.sh_limit);
        res_q8_1_store_warp((g / (1.0f + expf(-g))) * u, a.sh_hq + i / 32, lane);
        return;
    }
    const int E = a.n_expert;
    __shared__ float s_p[512];
    __shared__ __align__(16) float s_sel[512];
    __shared__ int s_ids[8];
    __shared__ int bad;
    if (tid == 0) {
        bad = (a.d.route_err_d != nullptr && *a.d.route_err_d != 0) ? 1 : 0;
        if (a.d.cpu_flag != nullptr) *a.d.cpu_flag = 0;
    }
    if (tid < a.k) s_ids[tid] = -1;
    __syncthreads();
    for (int e = tid; e < E; e += kResRouteThreads) {
        const float lg = a.logits[e];
        const float p = 1.0f / (1.0f + expf(-lg));
        const float sel = a.bias ? p + a.bias[e] : p;
        s_p[e] = p;
        s_sel[e] = sel;
        if (!isfinite(lg) || !isfinite(sel)) atomicMax(&bad, 1);
    }
    __syncthreads();
    if (bad == 0) {
        if ((E & 31) == 0 && E <= kResRouteThreads) {
            if (tid < E) {
                const float v = s_sel[tid];
                const int wb = tid & ~31;
                int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
                const float4* s4 = (const float4*) s_sel;
#pragma unroll 4
                for (int q = 0; q < wb / 4; ++q) {
                    const float4 f = s4[q];
                    r0 += (f.x >= v); r1 += (f.y >= v); r2 += (f.z >= v); r3 += (f.w >= v);
                }
#pragma unroll 4
                for (int j = wb; j < wb + 32; ++j) {
                    const float o = s_sel[j];
                    r0 += (o > v) || (o == v && j < tid);
                }
#pragma unroll 4
                for (int q = (wb + 32) / 4; q < E / 4; ++q) {
                    const float4 f = s4[q];
                    r0 += (f.x > v); r1 += (f.y > v); r2 += (f.z > v); r3 += (f.w > v);
                }
                const int r = r0 + r1 + r2 + r3;
                if (r < a.k) s_ids[r] = tid;
            }
        } else if (tid < 32) {
            float v[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int e = lane + 32 * j;
                v[j] = e < E ? s_sel[e] : -INFINITY;
            }
            for (int r = 0; r < a.k; ++r) {
                float bv = -INFINITY;
                int bi = 0x7fffffff;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int e = lane + 32 * j;
                    if (e < E && (v[j] > bv || (v[j] == bv && e < bi))) { bv = v[j]; bi = e; }
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                const bool ok = bi >= 0 && bi < E && isfinite(bv);
                if (ok) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) if (lane + 32 * j == bi) v[j] = -INFINITY;
                }
                if (lane == 0) s_ids[r] = ok ? bi : -1;
            }
        }
    }
    __syncthreads();
    if (tid >= 32) return;
    const int my_id = (lane < a.k) ? s_ids[lane] : 0;
    const unsigned int bad_id = __ballot_sync(0xffffffffu, lane < a.k && (my_id < 0 || my_id >= E));
    if (bad != 0 || bad_id != 0u) {
        if (lane == 0) {
            if (a.d.route_error != nullptr && *a.d.route_error == 0) *a.d.route_error = 4 * a.layer + 1;
            if (a.d.route_err_d != nullptr && *a.d.route_err_d == 0) *a.d.route_err_d = 4 * a.layer + 1;
            __threadfence_system();
        }
        if (lane < a.k) {
            a.d.plan_ptr[lane] = 0ull;
            a.d.plan_w[lane] = 0.0f;
            a.d.plan_id[lane] = -1;
            if (a.d.exp_ptr != nullptr) a.d.exp_ptr[lane] = 0ull;
        }
        return;
    }
    if (lane < a.k) {
        double sum = 0.0;
        for (int i = 0; i < a.k; ++i) sum += (double) s_p[s_ids[i]];
        const float inv_w = (float) (!a.norm_w ? 1.0
                                               : a.norm_mode == kRouteNormHf ? 1.0 / (sum + 1e-20)
                                               : 1.0 / (sum > 6.103515625e-5 ? sum : 6.103515625e-5));
        const size_t key = (size_t) a.layer * (size_t) E + (size_t) my_id;
        a.d.plan_ptr[lane] = a.d.tab[key];
        a.d.plan_w[lane] = (float) ((double) s_p[my_id] * inv_w * a.w_scale);
        a.d.plan_id[lane] = my_id;
        if (a.d.exp_ptr != nullptr)
            a.d.exp_ptr[lane] = a.d.exp_table != nullptr ? a.d.exp_table[key] : 0ull;
    }
}

// Wave 19: Direct-pointer 3-way parallel moe_route_resident (4x864 for E=288, k<=8):
// Preserves addrspace(1) global loads and cuts O(288) rank scan from 72 -> 24 float4 iters (-0.42 ms/tok, bit-exact).
__global__ void __launch_bounds__(864)
moe_route_resident_pway3_musa_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                     int k, float w_scale, int norm_w, int layer, int norm_mode,
                                     const float* __restrict__ sh_gate, const float* __restrict__ sh_up,
                                     float sh_limit, int n_ff_sh, block_q8_1_res* __restrict__ sh_hq,
                                     const unsigned long long* __restrict__ tab,
                                     unsigned long long* __restrict__ plan_ptr,
                                     float* __restrict__ plan_w, int* __restrict__ plan_id,
                                     unsigned long long* __restrict__ exp_ptr,
                                     const unsigned long long* __restrict__ exp_table,
                                     int* __restrict__ cpu_flag, volatile int* __restrict__ route_error,
                                     int* __restrict__ route_err_d, const int* __restrict__ skip) {
    if (skip != nullptr && *skip) return;
    constexpr int E = 288, BS = 864, P = 3, Q_PER = 24;
    const int tid = (int) threadIdx.x, lane = tid & 31;
    if (blockIdx.x > 0) {
        const int i = ((int) blockIdx.x - 1) * BS + tid;
        if (i >= n_ff_sh) return;
        const float g = fminf(sh_gate[i], sh_limit);
        const float u = fminf(fmaxf(sh_up[i], -sh_limit), sh_limit);
        res_q8_1_store_warp((g / (1.0f + __expf(-g))) * u, sh_hq + (i >> 5), lane);
        return;
    }
    __shared__ float s_p[E];
    __shared__ __align__(16) float s_sel[E];
    __shared__ uint16_t s_rk[P][E];
    __shared__ int s_ids[8];
    __shared__ int bad;
    if (tid == 0) {
        bad = (route_err_d != nullptr && *route_err_d != 0) ? 1 : 0;
        if (cpu_flag != nullptr) *cpu_flag = 0;
    }
    if (tid < k) s_ids[tid] = -1;
    __syncthreads();
    if (tid < E) {
        const float lg = logits[tid];
        const float p = 1.0f / (1.0f + expf(-lg));
        const float sel = bias != nullptr ? p + bias[tid] : p;
        s_p[tid] = p;
        s_sel[tid] = sel;
        if (!isfinite(lg) || !isfinite(sel)) atomicMax(&bad, 1);
    }
    __syncthreads();
    if (bad == 0) {
        const int part = tid / E;
        const int e = tid - part * E;
        const float v = s_sel[e];
        const int q0 = part * Q_PER, q1 = q0 + Q_PER;
        const int e_q = e >> 2;
        int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        const float4* s4 = (const float4*) s_sel;
        if (e_q < q0) {
#pragma unroll 4
            for (int q = q0; q < q1; ++q) {
                const float4 f = s4[q];
                r0 += (f.x > v); r1 += (f.y > v); r2 += (f.z > v); r3 += (f.w > v);
            }
        } else if (e_q >= q1) {
#pragma unroll 4
            for (int q = q0; q < q1; ++q) {
                const float4 f = s4[q];
                r0 += (f.x >= v); r1 += (f.y >= v); r2 += (f.z >= v); r3 += (f.w >= v);
            }
        } else {
            for (int q = q0; q < e_q; ++q) {
                const float4 f = s4[q];
                r0 += (f.x >= v); r1 += (f.y >= v); r2 += (f.z >= v); r3 += (f.w >= v);
            }
            const int j0 = e_q * 4;
            for (int j = j0; j < j0 + 4; ++j) {
                const float o = s_sel[j];
                r0 += (o > v) || (o == v && j < e);
            }
            for (int q = e_q + 1; q < q1; ++q) {
                const float4 f = s4[q];
                r0 += (f.x > v); r1 += (f.y > v); r2 += (f.z > v); r3 += (f.w > v);
            }
        }
        s_rk[part][e] = (uint16_t) (r0 + r1 + r2 + r3);
        __syncthreads();
        if (tid < E) {
            const int tot = (int) s_rk[0][tid] + (int) s_rk[1][tid] + (int) s_rk[2][tid];
            if (tot < k) s_ids[tot] = tid;
        }
    }
    __syncthreads();
    if (tid >= 32) return;
    const int my_id = (lane < k) ? s_ids[lane] : 0;
    const unsigned int bad_id = __ballot_sync(0xffffffffu, lane < k && (my_id < 0 || my_id >= E));
    if (bad != 0 || bad_id != 0u) {
        if (lane == 0) {
            if (route_error != nullptr && *route_error == 0) *route_error = 4 * layer + 1;
            if (route_err_d != nullptr && *route_err_d == 0) *route_err_d = 4 * layer + 1;
            __threadfence_system();
        }
        if (lane < k) {
            plan_ptr[lane] = 0ull;
            plan_w[lane] = 0.0f;
            plan_id[lane] = -1;
            if (exp_ptr != nullptr) exp_ptr[lane] = 0ull;
        }
        return;
    }
    if (lane < k) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += (double) s_p[s_ids[i]];
        const float inv_w = (float) (!norm_w ? 1.0
                                             : norm_mode == kRouteNormHf ? 1.0 / (sum + 1e-20)
                                             : 1.0 / (sum > 6.103515625e-5 ? sum : 6.103515625e-5));
        const size_t key = (size_t) layer * (size_t) E + (size_t) my_id;
        plan_ptr[lane] = tab[key];
        plan_w[lane] = (float) ((double) s_p[my_id] * inv_w * w_scale);
        plan_id[lane] = my_id;
        if (exp_ptr != nullptr)
            exp_ptr[lane] = exp_table != nullptr ? exp_table[key] : 0ull;
    }
}

}  // namespace

void moe_route_resident(const float* logits, const float* bias, int n_expert, int k, float w_scale, bool norm_w,
                        int layer, const MoeDev& d, const float* sh_gate, const float* sh_up, float sh_limit,
                        int n_ff_sh, void* sh_hq, int norm_mode, const int* skip, cudaStream_t s) {
#ifdef STRATA_USE_MUSA
    if (n_expert == 288 && k <= 8) {
        const int nb = 1 + (n_ff_sh > 0 && sh_hq != nullptr ? (n_ff_sh + 863) / 864 : 0);
        moe_route_resident_pway3_musa_kernel<<<nb, 864, 0, s>>>(
            logits, bias, k, w_scale, norm_w ? 1 : 0, layer, norm_mode,
            sh_gate, sh_up, sh_limit, n_ff_sh, (block_q8_1_res*) sh_hq,
            d.tab, d.plan_ptr, d.plan_w, d.plan_id, d.exp_ptr, d.exp_table,
            d.cpu_flag, d.route_error, d.route_err_d, skip);
        return;
    }
#endif
    ResidentRouteArgs a{logits, bias, n_expert, k, w_scale, norm_w ? 1 : 0, layer, d,
                        sh_gate, sh_up, sh_limit, n_ff_sh, (block_q8_1_res*) sh_hq, norm_mode, skip};
    const int nb = 1 + (n_ff_sh > 0 && sh_hq != nullptr ? (n_ff_sh + kResRouteThreads - 1) / kResRouteThreads : 0);
    moe_route_resident_kernel<<<nb, kResRouteThreads, 0, s>>>(a);
}


// ================================================================
// Fused KDA prep + recurrence (1-token decode, head_dim == 128)
// 64 blocks x 1024 threads (32 warps, 4 rows/warp, float4 state I/O).
// ================================================================
namespace {

__device__ __forceinline__ float kda_dsigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float kda_half_warp_sum(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(1024)
kda_prep_rec_fused_u4_kernel(const float* __restrict__ p0, const float* __restrict__ p1, const float* __restrict__ p2,
                             const float* __restrict__ cw0, const float* __restrict__ cw1, const float* __restrict__ cw2,
                             float* __restrict__ conv_state, const float* __restrict__ fa, const float* __restrict__ ga,
                             const uint16_t* __restrict__ f_b, const uint16_t* __restrict__ g_b,
                             const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                             float lower_bound, int n_head, int d_conv,
                             const float* __restrict__ beta_raw, float* __restrict__ state,
                             const float* __restrict__ norm_w, float eps, block_q8_1_res* __restrict__ out) {
    constexpr int HD = 128;
    constexpr int NW = 32;
    constexpr int RPW = 4;
    const int h = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int j = t & 127, hf = t >> 7;
    const int d_inner = n_head * HD;

    __shared__ float sq[HD], sk[HD], sv[HD], sdec[HD], sg2[HD];
    __shared__ float sfa[HD], sga[HD], sdel[HD];
    __shared__ float4 sacc[NW][32];
    __shared__ float sred[3][4];

    if (hf == 3) {
        sfa[j] = fa[j];
        sga[j] = ga[j];
    } else if (hf < 3) {
        const int role = hf;
        const int c = h * HD + j;
        const int hist = d_conv - 1;
        const float* pr = role == 0 ? p0 : (role == 1 ? p1 : p2);
        const float* cw = role == 0 ? cw0 : (role == 1 ? cw1 : cw2);
        float* st = conv_state + (size_t) role * d_inner * hist + (size_t) hist * c;
        const float* w = cw + (size_t) d_conv * c;
        const float xp = pr[c];
        float acc = 0.0f;
        if (hist == 3) {
            acc = w[0] * st[0] + w[1] * st[1] + w[2] * st[2] + w[3] * xp;
            st[0] = st[1];
            st[1] = st[2];
            st[2] = xp;
        } else {
            for (int tap = 0; tap < hist; ++tap) acc += w[tap] * st[tap];
            acc += w[hist] * xp;
            for (int k = 0; k + 1 < hist; ++k) st[k] = st[k + 1];
            st[hist - 1] = xp;
        }
        const float y = acc / (1.0f + __expf(-acc));
        if (role == 0) {
            const float ss = res_warp_sum(y * y);
            if (lane == 0) sred[0][j >> 5] = ss;
            sq[j] = y;
        } else if (role == 1) {
            const float ss = res_warp_sum(y * y);
            if (lane == 0) sred[1][j >> 5] = ss;
            sk[j] = y;
        } else {
            sv[j] = y;
        }
    }
    const float b = 1.0f / (1.0f + __expf(-beta_raw[h]));
    const float ssma = ssm_a[h];
    __syncthreads();

    if (hf == 0) {
        sq[j] *= rsqrtf(sred[0][0] + sred[0][1] + sred[0][2] + sred[0][3] + 1e-6f);
    } else if (hf == 1) {
        sk[j] *= rsqrtf(sred[1][0] + sred[1][1] + sred[1][2] + sred[1][3] + 1e-6f);
    }

    const int hw = t >> 4, l16 = t & 15;
    const float4 xfa0 = ((const float4*) sfa)[2 * l16 + 0];
    const float4 xfa1 = ((const float4*) sfa)[2 * l16 + 1];
    const uint4* fb4 = (const uint4*) (f_b + (size_t) h * HD * HD);
    if (out != nullptr) {
        const float4 xga0 = ((const float4*) sga)[2 * l16 + 0];
        const float4 xga1 = ((const float4*) sga)[2 * l16 + 1];
        const uint4* gb4 = (const uint4*) (g_b + (size_t) h * HD * HD);
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int r = it * 64 + hw;
            const uint4 wv = fb4[r * 16 + l16];
            const uint4 gv = gb4[r * 16 + l16];
            float acc = __uint_as_float(wv.x << 16) * xfa0.x + __uint_as_float(wv.x & 0xffff0000u) * xfa0.y
                      + __uint_as_float(wv.y << 16) * xfa0.z + __uint_as_float(wv.y & 0xffff0000u) * xfa0.w
                      + __uint_as_float(wv.z << 16) * xfa1.x + __uint_as_float(wv.z & 0xffff0000u) * xfa1.y
                      + __uint_as_float(wv.w << 16) * xfa1.z + __uint_as_float(wv.w & 0xffff0000u) * xfa1.w;
            acc = kda_half_warp_sum(acc);
            if (l16 == 0) {
                const float v = acc + dt_bias[h * HD + r];
                sdec[r] = __expf(lower_bound * kda_dsigmoid(-v * ssma));
            }
            float gacc = __uint_as_float(gv.x << 16) * xga0.x + __uint_as_float(gv.x & 0xffff0000u) * xga0.y
                       + __uint_as_float(gv.y << 16) * xga0.z + __uint_as_float(gv.y & 0xffff0000u) * xga0.w
                       + __uint_as_float(gv.z << 16) * xga1.x + __uint_as_float(gv.z & 0xffff0000u) * xga1.y
                       + __uint_as_float(gv.w << 16) * xga1.z + __uint_as_float(gv.w & 0xffff0000u) * xga1.w;
            gacc = kda_half_warp_sum(gacc);
            if (l16 == 0) sg2[r] = gacc;
        }
    } else {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int r = it * 64 + hw;
            const uint4 wv = fb4[r * 16 + l16];
            float acc = __uint_as_float(wv.x << 16) * xfa0.x + __uint_as_float(wv.x & 0xffff0000u) * xfa0.y
                      + __uint_as_float(wv.y << 16) * xfa0.z + __uint_as_float(wv.y & 0xffff0000u) * xfa0.w
                      + __uint_as_float(wv.z << 16) * xfa1.x + __uint_as_float(wv.z & 0xffff0000u) * xfa1.y
                      + __uint_as_float(wv.w << 16) * xfa1.z + __uint_as_float(wv.w & 0xffff0000u) * xfa1.w;
            acc = kda_half_warp_sum(acc);
            if (l16 == 0) {
                const float v = acc + dt_bias[h * HD + r];
                sdec[r] = __expf(lower_bound * kda_dsigmoid(-v * ssma));
            }
        }
    }
    __syncthreads();

    float4* Sh4 = (float4*) (state + (size_t) h * HD * HD);
    float4 reg[RPW];
    float4 A = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int ii = 0; ii < RPW; ++ii) {
        const int i = warp * RPW + ii;
        const float dec = sdec[i], ki = sk[i];
        float4 s = Sh4[i * 32 + lane];
        s.x *= dec; s.y *= dec; s.z *= dec; s.w *= dec;
        reg[ii] = s;
        A.x += s.x * ki; A.y += s.y * ki; A.z += s.z * ki; A.w += s.w * ki;
    }
    sacc[warp][lane] = A;
    __syncthreads();

    if (hf == 0) {
        const float* sacc_f = (const float*) sacc;
        float At = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) At += sacc_f[w * 128 + j];
        sdel[j] = b * (sv[j] - At);
    }
    __syncthreads();

    const float4 dl = *(const float4*) (sdel + 4 * lane);
    float4 O = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int ii = 0; ii < RPW; ++ii) {
        const int i = warp * RPW + ii;
        const float ki = sk[i], qi = sq[i];
        float4 s2;
        s2.x = reg[ii].x + ki * dl.x;
        s2.y = reg[ii].y + ki * dl.y;
        s2.z = reg[ii].z + ki * dl.z;
        s2.w = reg[ii].w + ki * dl.w;
        Sh4[i * 32 + lane] = s2;
        if (out != nullptr) {
            O.x += s2.x * qi; O.y += s2.y * qi; O.z += s2.z * qi; O.w += s2.w * qi;
        }
    }
    if (out == nullptr) return;
    sacc[warp][lane] = O;
    __syncthreads();

    if (hf == 0) {
        const float* sacc_f = (const float*) sacc;
        float Ot = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) Ot += sacc_f[w * 128 + j];
        const float o = Ot * rsqrtf((float) HD);
        const float ss = res_warp_sum(o * o);
        if (lane == 0) sred[2][j >> 5] = ss;
        sv[j] = o;
    }
    __syncthreads();
    if (hf == 0) {
        const float tot = sred[2][0] + sred[2][1] + sred[2][2] + sred[2][3];
        const float inv = rsqrtf(tot / (float) HD + eps);
        const float gv = sv[j] * inv * norm_w[j] * kda_dsigmoid(sg2[j]);
        res_q8_1_store_warp(gv, out + h * 4 + (j >> 5), lane);
    }
}

}  // namespace

void kda_prep_rec_fused(const KdaPrepArgs& a, const float* beta_raw, float* state,
                        const float* norm_w, float eps, void* out_q8_1, cudaStream_t s) {
    kda_prep_rec_fused_u4_kernel<<<(unsigned) a.n_head, 1024, 0, s>>>(
        a.proj[0], a.proj[1], a.proj[2], a.conv_w[0], a.conv_w[1], a.conv_w[2],
        a.conv_state, a.fa, a.ga, a.f_b, a.g_b, a.dt_bias, a.ssm_a,
        a.lower_bound, a.n_head, a.d_conv, beta_raw, state, norm_w, eps, (block_q8_1_res*) out_q8_1);
}


// ================================================================
// Fast MUSA mp_22 moe_down kernels for IQ4_XS (type 23) and Q5_K (type 13).
// ================================================================
namespace {

struct block_iq4_xs_m {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};

struct block_q5_K_m {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

__constant__ int8_t kvalues_iq4nl_m[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// IQ4_XS moe_down: BS=256 (1 warp/expert -> 2 iters/lane for n_ff=2048), NR=2, uint2 weight loads, u16 smem tab.
__global__ void __launch_bounds__(256)
moe_down_iq4xs_musa_kernel(const MoeDev d, int k, int n_embd, int n_ff, size_t down_off,
                           const block_q8_1_res* __restrict__ hq,
                           const float* __restrict__ sh_out, float* __restrict__ out,
                           const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
    constexpr int NR = 2;
    __shared__ uint16_t s_tab[256];
    __shared__ unsigned long long s_ptr[8];
    __shared__ float s_w[8];
    __shared__ float s_part[8][NR];

    const int tid = (int) threadIdx.x;
    {
        const uint32_t u0 = (uint32_t) ((uint8_t) kvalues_iq4nl_m[tid & 15] ^ 0x80u);
        const uint32_t u1 = (uint32_t) ((uint8_t) kvalues_iq4nl_m[(tid >> 4) & 15] ^ 0x80u);
        s_tab[tid] = (uint16_t) (u0 | (u1 << 8));
    }
    if (tid < 8) {
        s_ptr[tid] = tid < k ? d.plan_ptr[tid] : 0ull;
        s_w[tid] = tid < k ? d.plan_w[tid] : 0.0f;
    }
    __syncthreads();

    const int lane = tid & 31, warp = tid >> 5;
    const int exp_id = warp;
    const int r0 = (int) blockIdx.x * NR;
    const int nb_q8 = n_ff >> 5;
    const size_t drb = (size_t) (n_ff >> 8) * sizeof(block_iq4_xs_m);

    float acc[NR] = {0.0f, 0.0f};
    if (exp_id < k && s_ptr[exp_id] != 0ull) {
        const uint8_t* base = gbase + (size_t) s_ptr[exp_id] + down_off;
        const block_q8_1_res* xbase = hq + (size_t) exp_id * nb_q8;
        for (int ki_all = lane; ki_all < nb_q8; ki_all += 32) {
            const int kbx = ki_all >> 3, ki = ki_all & 7;
            const block_q8_1_res* xb = xbase + ki_all;
            const int* q = (const int*) xb->qs;
            unsigned wp[8];
            int sw = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned lo = (unsigned) q[j] ^ 0x80808080u;
                const unsigned hi = (unsigned) q[j + 4] ^ 0x80808080u;
                wp[2 * j + 0] = (lo & 0x000000FFu) | ((hi & 0x000000FFu) << 8) |
                                ((lo & 0x0000FF00u) << 8) | ((hi & 0x0000FF00u) << 16);
                wp[2 * j + 1] = ((lo >> 16) & 0x000000FFu) | (((hi >> 16) & 0x000000FFu) << 8) |
                                ((lo >> 8) & 0x00FF0000u) | (hi & 0xFF000000u);
                sw = (int) __dp4a(lo, 0x01010101u, __dp4a(hi, 0x01010101u, (unsigned) sw));
            }
            const float xd = __low2float(xb->ds);
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const block_iq4_xs_m* bq4 = (const block_iq4_xs_m*) (base + (size_t) (r0 + r) * drb) + kbx;
                const uint2* q2 = (const uint2*) (bq4->qs + 16 * ki);
                const uint2 v0 = q2[0], v1 = q2[1];
                const uint32_t ws[4] = {v0.x, v0.y, v1.x, v1.y};
                unsigned sum_ab = 0u, sum_a = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w = ws[j];
                    const uint32_t p0 = (uint32_t) s_tab[(w >> 0) & 0xFFu] | ((uint32_t) s_tab[(w >> 8) & 0xFFu] << 16);
                    const uint32_t p1 = (uint32_t) s_tab[(w >> 16) & 0xFFu] | ((uint32_t) s_tab[(w >> 24) & 0xFFu] << 16);
                    sum_ab = __dp4a(p0, wp[2 * j + 0], sum_ab);
                    sum_ab = __dp4a(p1, wp[2 * j + 1], sum_ab);
                    sum_a  = __dp4a(p0, 0x01010101u, sum_a);
                    sum_a  = __dp4a(p1, 0x01010101u, sum_a);
                }
                const int sumi = (int) sum_ab - 128 * (int) sum_a - 128 * sw + 524288;
                const int ls = ((bq4->scales_l[ki >> 1] >> ((ki & 1) << 2)) & 0x0F) |
                               (((bq4->scales_h >> (2 * ki)) & 0x03) << 4);
                acc[r] += __half2float(bq4->d) * xd * (float) (sumi * (ls - 32));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const float v = res_warp_sum(acc[r]);
        if (lane == 0) s_part[warp][r] = v;
    }
    __syncthreads();
    if (tid < NR) {
        const int r = r0 + tid;
        float m = 0.0f;
        for (int i = 0; i < k; ++i) m += s_w[i] * s_part[i][tid];
        if (*d.cpu_flag) m += d.cpu_part[r];
        out[r] = m + (sh_out != nullptr ? sh_out[r] : 0.0f);
    }
}

// Same-expert 64-lane coherent IQ4_XS moe_down: BS=256 (4 groups x 64 lanes, NR=4 -> 16 rows/block).
// All 256 threads process the SAME expert e together across 128-lane physical warps, covering n_ff=2048 in 1 pass.
__global__ void __launch_bounds__(256)
moe_down_iq4xs_se64_musa_kernel(const MoeDev d, int k, int n_embd, int n_ff, size_t down_off,
                                const block_q8_1_res* __restrict__ hq,
                                const float* __restrict__ sh_out, float* __restrict__ out,
                                const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
    constexpr int NR = 4;
    constexpr int NG = 4;  // 256 / 64
    __shared__ uint16_t s_tab[256];
    __shared__ unsigned long long s_ptr[8];
    __shared__ float s_w[8];
    __shared__ float s_red[NG][NR][2];

    const int tid = (int) threadIdx.x;
    {
        const uint32_t u0 = (uint32_t) ((uint8_t) kvalues_iq4nl_m[tid & 15] ^ 0x80u);
        const uint32_t u1 = (uint32_t) ((uint8_t) kvalues_iq4nl_m[(tid >> 4) & 15] ^ 0x80u);
        s_tab[tid] = (uint16_t) (u0 | (u1 << 8));
    }
    if (tid < 8) {
        s_ptr[tid] = tid < k ? d.plan_ptr[tid] : 0ull;
        s_w[tid] = tid < k ? d.plan_w[tid] : 0.0f;
    }
    __syncthreads();

    const int grp = tid >> 6, l64 = tid & 63;
    const int kbx = l64 >> 3, ki = l64 & 7;
    const int r0 = ((int) blockIdx.x * NG + grp) * NR;
    const size_t drb = (size_t) (n_ff >> 8) * sizeof(block_iq4_xs_m);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int e = 0; e < k; ++e) {
        const unsigned long long ptr = s_ptr[e];
        if (ptr == 0ull) continue;
        const uint8_t* base = gbase + (size_t) ptr + down_off;
        const block_q8_1_res* xb = hq + (size_t) e * 64 + l64;
        const int* q = (const int*) xb->qs;
        unsigned wp[8];
        int sw = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = (unsigned) q[j] ^ 0x80808080u;
            const unsigned hi = (unsigned) q[j + 4] ^ 0x80808080u;
            wp[2 * j + 0] = (lo & 0x000000FFu) | ((hi & 0x000000FFu) << 8) |
                            ((lo & 0x0000FF00u) << 8) | ((hi & 0x0000FF00u) << 16);
            wp[2 * j + 1] = ((lo >> 16) & 0x000000FFu) | (((hi >> 16) & 0x000000FFu) << 8) |
                            ((lo >> 8) & 0x00FF0000u) | (hi & 0xFF000000u);
            sw = (int) __dp4a(lo, 0x01010101u, __dp4a(hi, 0x01010101u, (unsigned) sw));
        }
        const float wxd = s_w[e] * __low2float(xb->ds);
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const block_iq4_xs_m* bq4 = (const block_iq4_xs_m*) (base + (size_t) (r0 + r) * drb) + kbx;
            const uint2* q2 = (const uint2*) (bq4->qs + 16 * ki);
            const uint2 v0 = q2[0], v1 = q2[1];
            const uint32_t ws[4] = {v0.x, v0.y, v1.x, v1.y};
            unsigned sum_ab = 0u, sum_a = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t w = ws[j];
                const uint32_t p0 = (uint32_t) s_tab[(w >> 0) & 0xFFu] | ((uint32_t) s_tab[(w >> 8) & 0xFFu] << 16);
                const uint32_t p1 = (uint32_t) s_tab[(w >> 16) & 0xFFu] | ((uint32_t) s_tab[(w >> 24) & 0xFFu] << 16);
                sum_ab = __dp4a(p0, wp[2 * j + 0], sum_ab);
                sum_ab = __dp4a(p1, wp[2 * j + 1], sum_ab);
                sum_a  = __dp4a(p0, 0x01010101u, sum_a);
                sum_a  = __dp4a(p1, 0x01010101u, sum_a);
            }
            const int sumi = (int) sum_ab - 128 * (int) sum_a - 128 * sw + 524288;
            const uint2 hdr = *(const uint2*) bq4;
            const int ls = (int) (((hdr.y >> (4 * ki)) & 0x0Fu) |
                                  ((((hdr.x >> 16) >> (2 * ki)) & 0x03u) << 4));
            acc[r] += __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu))) * wxd * (float) (sumi * (ls - 32));
        }
    }
    const int subw = l64 >> 5, lane = l64 & 31;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const float v = res_warp_sum(acc[r]);
        if (lane == 0) s_red[grp][r][subw] = v;
    }
    __syncthreads();
    if (l64 < NR) {
        const int r = r0 + l64;
        out[r] = s_red[grp][l64][0] + s_red[grp][l64][1] + (sh_out != nullptr ? sh_out[r] : 0.0f);
    }
}

// Q5_K moe_down: BS=256 (1 warp/expert), NR=2, shared activation across both rows!
// 1-warp-per-row (WPB=8, NR=2, 16 rows/block) IQ4_XS moe_down with smem-staged hq (1.07x vs se64, bit-exact).
__global__ void __launch_bounds__(256)
moe_down_iq4xs_w32_musa_kernel(const MoeDev d, int k, int n_embd, int n_ff, size_t down_off,
                               const block_q8_1_res* __restrict__ hq,
                               const float* __restrict__ sh_out, float* __restrict__ out,
                               const uint8_t* __restrict__ gbase = nullptr) {
    (void) n_embd;
    if (d.skip != nullptr && *d.skip) return;
    __shared__ uint16_t s_tab[256];
    __shared__ unsigned long long s_ptr[8];
    __shared__ float s_w[8];
    __shared__ unsigned s_wp[64][8];
    __shared__ int s_sw[64];
    __shared__ float s_wxd[64];

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    {
        const uint32_t u0 = (uint32_t) ((uint8_t) kvalues_iq4nl_m[tid & 15] ^ 0x80u);
        const uint32_t u1 = (uint32_t) ((uint8_t) kvalues_iq4nl_m[(tid >> 4) & 15] ^ 0x80u);
        s_tab[tid] = (uint16_t) (u0 | (u1 << 8));
    }
    if (tid < 8) {
        s_ptr[tid] = tid < k ? d.plan_ptr[tid] : 0ull;
        s_w[tid] = tid < k ? d.plan_w[tid] : 0.0f;
    }
    __syncthreads();

    const int r0 = ((int) blockIdx.x * 8 + warp) * 2;
    const size_t drb = (size_t) (n_ff >> 8) * sizeof(block_iq4_xs_m);
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int e = 0; e < k; ++e) {
        const unsigned long long ptr = s_ptr[e];
        if (ptr == 0ull) continue;
        if (tid < 64) {
            const block_q8_1_res* xb = hq + (size_t) e * 64 + tid;
            const int* q = (const int*) xb->qs;
            int sw = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned lo = (unsigned) q[j] ^ 0x80808080u;
                const unsigned hi = (unsigned) q[j + 4] ^ 0x80808080u;
                s_wp[tid][2 * j + 0] = (lo & 0x000000FFu) | ((hi & 0x000000FFu) << 8) |
                                       ((lo & 0x0000FF00u) << 8) | ((hi & 0x0000FF00u) << 16);
                s_wp[tid][2 * j + 1] = ((lo >> 16) & 0x000000FFu) | (((hi >> 16) & 0x000000FFu) << 8) |
                                       ((lo >> 8) & 0x00FF0000u) | (hi & 0xFF000000u);
                sw = (int) __dp4a(lo, 0x01010101u, __dp4a(hi, 0x01010101u, (unsigned) sw));
            }
            s_sw[tid] = sw;
            s_wxd[tid] = s_w[e] * __low2float(xb->ds);
        }
        __syncthreads();

        const uint8_t* base = gbase + (size_t) ptr + down_off;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int l64 = half * 32 + lane;
            const int kbx = l64 >> 3, ki = l64 & 7;
            const int sw_reg = s_sw[l64];
            const float wxd_reg = s_wxd[l64];
            const unsigned wp0 = s_wp[l64][0], wp1 = s_wp[l64][1], wp2 = s_wp[l64][2], wp3 = s_wp[l64][3];
            const unsigned wp4 = s_wp[l64][4], wp5 = s_wp[l64][5], wp6 = s_wp[l64][6], wp7 = s_wp[l64][7];
            const unsigned wps[8] = {wp0, wp1, wp2, wp3, wp4, wp5, wp6, wp7};
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const block_iq4_xs_m* bq4 = (const block_iq4_xs_m*) (base + (size_t) (r0 + r) * drb) + kbx;
                const uint2* q2 = (const uint2*) (bq4->qs + 16 * ki);
                const uint2 v0 = q2[0], v1 = q2[1];
                const uint32_t ws[4] = {v0.x, v0.y, v1.x, v1.y};
                unsigned sum_ab = 0u, sum_a = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w = ws[j];
                    const uint32_t p0 = (uint32_t) s_tab[(w >> 0) & 0xFFu] | ((uint32_t) s_tab[(w >> 8) & 0xFFu] << 16);
                    const uint32_t p1 = (uint32_t) s_tab[(w >> 16) & 0xFFu] | ((uint32_t) s_tab[(w >> 24) & 0xFFu] << 16);
                    sum_ab = __dp4a(p0, wps[2 * j + 0], sum_ab);
                    sum_ab = __dp4a(p1, wps[2 * j + 1], sum_ab);
                    sum_a  = __dp4a(p0, 0x01010101u, sum_a);
                    sum_a  = __dp4a(p1, 0x01010101u, sum_a);
                }
                const int sumi = (int) sum_ab - 128 * (int) sum_a - 128 * sw_reg + 524288;
                const uint2 hdr = *(const uint2*) bq4;
                const int ls = (int) (((hdr.y >> (4 * ki)) & 0x0Fu) |
                                      ((((hdr.x >> 16) >> (2 * ki)) & 0x03u) << 4));
                const float term = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu))) * wxd_reg * (float) (sumi * (ls - 32));
                if (r == 0) acc0 += term; else acc1 += term;
            }
        }
        __syncthreads();
    }
    const float s0 = res_warp_sum(acc0);
    const float s1 = res_warp_sum(acc1);
    if (lane == 0) {
        out[r0 + 0] = s0 + (sh_out != nullptr ? sh_out[r0 + 0] : 0.0f);
        out[r0 + 1] = s1 + (sh_out != nullptr ? sh_out[r0 + 1] : 0.0f);
    }
}

__global__ void __launch_bounds__(256)
moe_down_q5k_musa_kernel(const MoeDev d, int k, int n_embd, int n_ff, size_t down_off,
                         const block_q8_1_res* __restrict__ hq,
                         const float* __restrict__ sh_out, float* __restrict__ out,
                         const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
    constexpr int NR = 2;
    __shared__ unsigned long long s_ptr[8];
    __shared__ float s_w[8];
    __shared__ float s_part[8][NR];

    const int tid = (int) threadIdx.x;
    if (tid < 8) {
        s_ptr[tid] = tid < k ? d.plan_ptr[tid] : 0ull;
        s_w[tid] = tid < k ? d.plan_w[tid] : 0.0f;
    }
    __syncthreads();

    const int lane = tid & 31, warp = tid >> 5;
    const int r0 = (int) blockIdx.x * NR;
    const int nb_q8 = n_ff >> 5;
    const int n_calls = (n_ff >> 8) * 16;
    const size_t drb = (size_t) (n_ff >> 8) * sizeof(block_q5_K_m);

    float acc[NR] = {0.0f, 0.0f};
    if (warp < k && s_ptr[warp] != 0ull) {
        const uint8_t* base = gbase + (size_t) s_ptr[warp] + down_off;
        const block_q8_1_res* xbase = hq + (size_t) warp * nb_q8;
        for (int kc = lane; kc < n_calls; kc += 32) {
            const int kbx = kc >> 4, iqs = 2 * (kc & 15);
            const int bq8_offset = 2 * (iqs / 8);
            const int qoff = (iqs / 2) % 4;
            unsigned wu[4];
            float d8[2];
            int dot2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const block_q8_1_res* bq8i = xbase + kbx * 8 + bq8_offset + i;
                d8[i] = __low2float(bq8i->ds);
                const int* q8 = (const int*) bq8i->qs + qoff;
                wu[2 * i] = (unsigned) q8[0] ^ 0x80808080u;
                wu[2 * i + 1] = (unsigned) q8[4] ^ 0x80808080u;
                dot2[i] = (int) __dp4a(0x01010101u, wu[2 * i], __dp4a(0x01010101u, wu[2 * i + 1], 0u)) - 1024;
            }
            const int j = bq8_offset / 2, jm = j & 1;
            const uint32_t hi = uint32_t(-int32_t(j >= 2));
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const block_q5_K_m* bq5 = (const block_q5_K_m*) (base + (size_t) (r0 + r) * drb) + kbx;
                const int* ql = (const int*) (bq5->qs + 16 * bq8_offset + 4 * qoff);
                const int* qh = (const int*) (bq5->qh + 4 * qoff);
                const int vl0 = ql[0], vl1 = ql[4];
                const int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
                const uint16_t* scales = (const uint16_t*) bq5->scales;
                const uint32_t s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
                uint16_t aux[2];
                aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
                aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
                const uint8_t* sc = (const uint8_t*) aux;
                const uint8_t* m = sc + 2;
                float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const unsigned uv0 = (unsigned) (((vl0 >> (4 * i)) & 0x0f0f0f0f) | (((vh0 >> i) << 4) & 0x10101010));
                    const unsigned uv1 = (unsigned) (((vl1 >> (4 * i)) & 0x0f0f0f0f) | (((vh1 >> i) << 4) & 0x10101010));
                    const int dot1 = (int) __dp4a(uv0, wu[2 * i], __dp4a(uv1, wu[2 * i + 1], 0u)) -
                                     128 * (int) __dp4a(uv0 + uv1, 0x01010101u, 0u);
                    sumf_d += d8[i] * (dot1 * sc[i]);
                    sumf_m += d8[i] * (dot2[i] * m[i]);
                }
                const float2 dmf = __half22float2(bq5->dm);
                acc[r] += dmf.x * sumf_d - dmf.y * sumf_m;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const float v = res_warp_sum(acc[r]);
        if (lane == 0) s_part[warp][r] = v;
    }
    __syncthreads();
    if (tid < NR) {
        const int r = r0 + tid;
        float m = 0.0f;
        for (int i = 0; i < k; ++i) m += s_w[i] * s_part[i][tid];
        if (*d.cpu_flag) m += d.cpu_part[r];
        out[r] = m + (sh_out != nullptr ? sh_out[r] : 0.0f);
    }
}

// Same-expert 128-lane coherent Q5_K moe_down: BS=256 (2 groups x 128 lanes, NR=4 -> 8 rows/block).
// 128 lanes cover all 8 superblocks of n_ff=2048 in 1 pass (16 lanes/superblock).
__global__ void __launch_bounds__(256)
moe_down_q5k_se128_musa_kernel(const MoeDev d, int k, int n_embd, int n_ff, size_t down_off,
                               const block_q8_1_res* __restrict__ hq,
                               const float* __restrict__ sh_out, float* __restrict__ out,
                               const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
    constexpr int NR = 4;
    constexpr int NG = 2;
    __shared__ unsigned long long s_ptr[8];
    __shared__ float s_w[8];
    __shared__ float s_red[NG][NR][4];

    const int tid = (int) threadIdx.x;
    if (tid < 8) {
        s_ptr[tid] = tid < k ? d.plan_ptr[tid] : 0ull;
        s_w[tid] = tid < k ? d.plan_w[tid] : 0.0f;
    }
    __syncthreads();

    const int grp = tid >> 7, l128 = tid & 127;
    const int kbx = l128 >> 4, l16 = l128 & 15;
    const int j = l16 >> 2, qoff = l16 & 3;
    const int bq8_offset = j * 2;
    const int jm = j & 1;
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    const int r0 = ((int) blockIdx.x * NG + grp) * NR;
    const size_t drb = (size_t) (n_ff >> 8) * sizeof(block_q5_K_m);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int e = 0; e < k; ++e) {
        const unsigned long long ptr = s_ptr[e];
        if (ptr == 0ull) continue;
        const uint8_t* base = gbase + (size_t) ptr + down_off;
        const float we = s_w[e];
        const block_q8_1_res* xbase = hq + (size_t) e * 64 + kbx * 8 + bq8_offset;
        unsigned wu[4];
        float d8[2];
        int dot2[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            d8[i] = we * __low2float(xbase[i].ds);
            const int* q8 = (const int*) xbase[i].qs + qoff;
            wu[2 * i] = (unsigned) q8[0] ^ 0x80808080u;
            wu[2 * i + 1] = (unsigned) q8[4] ^ 0x80808080u;
            dot2[i] = (int) __dp4a(0x01010101u, wu[2 * i], __dp4a(0x01010101u, wu[2 * i + 1], 0u)) - 1024;
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const block_q5_K_m* bq5 = (const block_q5_K_m*) (base + (size_t) (r0 + r) * drb) + kbx;
            const int* ql = (const int*) (bq5->qs + 16 * bq8_offset + 4 * qoff);
            const int* qh = (const int*) (bq5->qh + 4 * qoff);
            const int vl0 = ql[0], vl1 = ql[4];
            const int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
            const uint16_t* scales = (const uint16_t*) bq5->scales;
            const uint32_t s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
            uint16_t aux[2];
            aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
            aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
            const uint8_t* sc = (const uint8_t*) aux;
            const uint8_t* m = sc + 2;
            float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned uv0 = (unsigned) (((vl0 >> (4 * i)) & 0x0f0f0f0f) | (((vh0 >> i) << 4) & 0x10101010));
                const unsigned uv1 = (unsigned) (((vl1 >> (4 * i)) & 0x0f0f0f0f) | (((vh1 >> i) << 4) & 0x10101010));
                const int dot1 = (int) __dp4a(uv0, wu[2 * i], __dp4a(uv1, wu[2 * i + 1], 0u)) -
                                 128 * (int) __dp4a(uv0 + uv1, 0x01010101u, 0u);
                sumf_d += d8[i] * (dot1 * sc[i]);
                sumf_m += d8[i] * (dot2[i] * m[i]);
            }
            const float2 dmf = __half22float2(bq5->dm);
            acc[r] += dmf.x * sumf_d - dmf.y * sumf_m;
        }
    }
    const int subw = l128 >> 5, lane = l128 & 31;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const float v = res_warp_sum(acc[r]);
        if (lane == 0) s_red[grp][r][subw] = v;
    }
    __syncthreads();
    if (l128 < NR) {
        const int r = r0 + l128;
        float m = s_red[grp][l128][0] + s_red[grp][l128][1] + s_red[grp][l128][2] + s_red[grp][l128][3];
        if (*d.cpu_flag) m += d.cpu_part[r];
        out[r] = m + (sh_out != nullptr ? sh_out[r] : 0.0f);
    }
}

}  // namespace

// 1-warp/row smem-hq Q5_K moe_down (WPB=8, NR=1 -> 8 rows/block, 256 thr):
// 32 lanes = 8 superblocks x 4 lanes/sb (16B uint4 qs loads + smem hq -> 1.16x, bit-exact).
__global__ void __launch_bounds__(256)
moe_down_q5k_w32_musa_kernel(const MoeDev d, int k, int n_embd, int n_ff, size_t down_off,
                             const block_q8_1_res* __restrict__ hq,
                             const float* __restrict__ sh_out, float* __restrict__ out,
                             const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
    __shared__ unsigned long long s_ptr[8];
    __shared__ float s_w[8];
    __shared__ __align__(16) uint32_t s_wu[64][8];
    __shared__ float s_d8[64];
    __shared__ int s_dot2[64];

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid < 8) {
        s_ptr[tid] = tid < k ? d.plan_ptr[tid] : 0ull;
        s_w[tid] = tid < k ? d.plan_w[tid] : 0.0f;
    }
    __syncthreads();
    const int kbx = lane >> 2, j = lane & 3;
    const int bq8_offset = j * 2, jm = j & 1;
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    const int r = (int) blockIdx.x * 8 + warp;
    const size_t drb = (size_t) (n_ff >> 8) * sizeof(block_q5_K_m);
    float acc = 0.0f;

    for (int e = 0; e < k; ++e) {
        const int b64 = tid >> 2, q4 = tid & 3;
        const block_q8_1_res* xb = hq + (size_t) e * 64 + b64;
        const uint32_t w0 = ((const uint32_t*) xb->qs)[q4] ^ 0x80808080u;
        const uint32_t w1 = ((const uint32_t*) xb->qs)[q4 + 4] ^ 0x80808080u;
        s_wu[b64][q4] = w0;
        s_wu[b64][q4 + 4] = w1;
        int s8 = (int) __dp4a(0x01010101u, w0, __dp4a(0x01010101u, w1, 0u)) - 1024;
        s8 += __shfl_xor_sync(0xffffffffu, s8, 1);
        s8 += __shfl_xor_sync(0xffffffffu, s8, 2);
        if (q4 == 0) {
            s_d8[b64] = s_w[e] * __low2float(xb->ds);
            s_dot2[b64] = s8;
        }
        __syncthreads();
        const unsigned long long ptr = s_ptr[e];
        if (ptr != 0ull && r < n_embd) {
            const uint8_t* base = gbase + (size_t) ptr + down_off;
            const int b0 = kbx * 8 + bq8_offset;
            const uint4 wu0a = *(const uint4*) &s_wu[b0][0], wu0b = *(const uint4*) &s_wu[b0][4];
            const uint4 wu1a = *(const uint4*) &s_wu[b0 + 1][0], wu1b = *(const uint4*) &s_wu[b0 + 1][4];
            const float d80 = s_d8[b0], d81 = s_d8[b0 + 1];
            const int dot20 = s_dot2[b0], dot21 = s_dot2[b0 + 1];
            const block_q5_K_m* bq5 = (const block_q5_K_m*) (base + (size_t) r * drb) + kbx;
            const uint4 qla = *(const uint4*) (bq5->qs + 16 * bq8_offset);
            const uint4 qlb = *(const uint4*) (bq5->qs + 16 * bq8_offset + 16);
            const uint4 qha = *(const uint4*) (bq5->qh);
            const uint4 qhb = *(const uint4*) (bq5->qh + 16);
            const uint16_t* scales = (const uint16_t*) bq5->scales;
            const uint32_t s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
            uint16_t aux0 = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
            uint16_t aux1 = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
            const int sc0 = aux0 & 0xFF, sc1 = aux0 >> 8, m0 = aux1 & 0xFF, m1 = aux1 >> 8;
            auto dot4 = [&](uint32_t vl0, uint32_t vl1, uint32_t vh0, uint32_t vh1, uint32_t x0, uint32_t x1, int sh) -> int {
                const unsigned u0 = (unsigned) (((vl0 >> sh) & 0x0f0f0f0fu) | ((((vh0 >> bq8_offset) >> (sh >> 2)) << 4) & 0x10101010u));
                const unsigned u1 = (unsigned) (((vl1 >> sh) & 0x0f0f0f0fu) | ((((vh1 >> bq8_offset) >> (sh >> 2)) << 4) & 0x10101010u));
                return (int) __dp4a(u0, x0, __dp4a(u1, x1, 0u)) - 128 * (int) __dp4a(u0 + u1, 0x01010101u, 0u);
            };
            const int d_0 = dot4(qla.x, qlb.x, qha.x, qhb.x, wu0a.x, wu0b.x, 0)
                          + dot4(qla.y, qlb.y, qha.y, qhb.y, wu0a.y, wu0b.y, 0)
                          + dot4(qla.z, qlb.z, qha.z, qhb.z, wu0a.z, wu0b.z, 0)
                          + dot4(qla.w, qlb.w, qha.w, qhb.w, wu0a.w, wu0b.w, 0);
            const int d_1 = dot4(qla.x, qlb.x, qha.x, qhb.x, wu1a.x, wu1b.x, 4)
                          + dot4(qla.y, qlb.y, qha.y, qhb.y, wu1a.y, wu1b.y, 4)
                          + dot4(qla.z, qlb.z, qha.z, qhb.z, wu1a.z, wu1b.z, 4)
                          + dot4(qla.w, qlb.w, qha.w, qhb.w, wu1a.w, wu1b.w, 4);
            const float2 dmf = __half22float2(bq5->dm);
            acc += dmf.x * (d80 * (d_0 * sc0) + d81 * (d_1 * sc1))
                 - dmf.y * (d80 * (dot20 * m0) + d81 * (dot21 * m1));
        }
        if (e + 1 < k) __syncthreads();
    }
    const float v = res_warp_sum(acc);
    if (lane == 0 && r < n_embd) {
        float m = v;
        if (*d.cpu_flag) m += d.cpu_part[r];
        out[r] = m + (sh_out != nullptr ? sh_out[r] : 0.0f);
    }
}

bool moe_down_musa(int d_type, const MoeDev& d_in, int k, int n_embd, int n_ff, size_t down_off,
                   const void* hq, const float* sh_out, float* out, const int* skip, cudaStream_t s) {
    if (k <= 0 || k > 8 || (n_embd & 1) != 0 || (n_ff & 255) != 0 || (down_off & 7) != 0) return false;
    MoeDev d = d_in;
    d.skip = skip;
    if (d_type == 23) {
        if (n_ff == 2048 && (n_embd & 15) == 0 && k <= 8) {
            moe_down_iq4xs_w32_musa_kernel<<<(unsigned) (n_embd / 16), 256, 0, s>>>(
                d, k, n_embd, n_ff, down_off, (const block_q8_1_res*) hq, sh_out, out);
        } else {
            moe_down_iq4xs_musa_kernel<<<(unsigned) (n_embd / 2), 256, 0, s>>>(
                d, k, n_embd, n_ff, down_off, (const block_q8_1_res*) hq, sh_out, out);
        }
        return true;
    }
    if (d_type == 13) {
        if (n_ff == 2048 && (n_embd & 7) == 0 && k <= 8) {
            moe_down_q5k_w32_musa_kernel<<<(unsigned) (n_embd / 8), 256, 0, s>>>(
                d, k, n_embd, n_ff, down_off, (const block_q8_1_res*) hq, sh_out, out);
        } else {
            moe_down_q5k_musa_kernel<<<(unsigned) (n_embd / 2), 256, 0, s>>>(
                d, k, n_embd, n_ff, down_off, (const block_q8_1_res*) hq, sh_out, out);
        }
        return true;
    }
    return false;
}


// ================================================================
// Fast MUSA mp_22 decode DSA (WMMA score + fast parallel radix/rank select)
// and WMMA split-K FlashMLA + uint4 vectorized headwise BF16 projections.
// ================================================================
#ifdef STRATA_USE_MUSA
namespace {

__global__ void __launch_bounds__(128)
dsa_score_wmma_musa_kernel(const float* __restrict__ iq, const float* __restrict__ pooled,
                           const float* __restrict__ iw, int n_pools, float* __restrict__ score) {
    using namespace mtmusa::wmma;
    const int p0 = (int) blockIdx.x * 16;
    const int tid = (int) threadIdx.x;
    __shared__ __align__(16) __half s_p[16 * 128];
    __shared__ __align__(16) __half s_q[32 * 128];
    __shared__ __align__(16) float s_c[16 * 32];
    __shared__ float s_iw[32];

    const float4* iq4 = (const float4*) iq;
    const float4* p4 = (const float4*) pooled;
    for (int i = tid; i < 32 * 32; i += 128) {
        const float4 v = iq4[i];
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        ((uint2*) s_q)[i] = make_uint2(*(const uint32_t*) &h0, *(const uint32_t*) &h1);
    }
    for (int i = tid; i < 16 * 32; i += 128) {
        const int r = i >> 5, c = i & 31;
        const float4 v = (p0 + r < n_pools) ? p4[(size_t) (p0 + r) * 32 + c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        ((uint2*) s_p)[i] = make_uint2(*(const uint32_t*) &h0, *(const uint32_t*) &h1);
    }
    if (tid < 32) s_iw[tid] = iw[tid];
    __syncthreads();

    fragment<accumulator, 16, 16, 16, float> c0, c1;
    fill_fragment(c0, 0.0f);
    fill_fragment(c1, 0.0f);
    for (int k = 0; k < 128; k += 16) {
        fragment<matrix_a, 16, 16, 16, __half, row_major> fa;
        fragment<matrix_b, 16, 16, 16, __half, col_major> fb0, fb1;
        load_matrix_sync(fa, s_p + k, 128);
        load_matrix_sync(fb0, s_q + k, 128);
        load_matrix_sync(fb1, s_q + 16 * 128 + k, 128);
        mma_sync(c0, fa, fb0, c0);
        mma_sync(c1, fa, fb1, c1);
    }
    store_matrix_sync(s_c, c0, 32, mem_row_major);
    store_matrix_sync(s_c + 16, c1, 32, mem_row_major);
    __syncthreads();

    const int pr = tid >> 3, lane8 = tid & 7;
    if (p0 + pr < n_pools) {
        float acc = 0.0f;
#pragma unroll
        for (int h = lane8; h < 32; h += 8) acc += fmaxf(s_c[pr * 32 + h], 0.0f) * s_iw[h];
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (lane8 == 0) score[p0 + pr] = acc;
    }
}

__device__ __forceinline__ unsigned dsa_score_key(float f) {
    const unsigned u = __float_as_uint(f == 0.0f ? 0.0f : f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ int dsa_warp_scan_inc(int v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

// Fast exact dsa_select for ANY n_vis and top_pools <= 1024 (100% bit-identical to dsa_topk.cuh).
// Replaces serial 256-loop histogram scan, 20-barrier Hillis-Steele scan, 45-barrier bitonic sort,
// and strided cell writes with parallel warp scans + 1-barrier broadcast rank-sort + coalesced stores.
__global__ void __launch_bounds__(1024)
dsa_select_fast_musa_kernel(const float* __restrict__ sc, int n_vis, int kpool, int top_pools,
                            int n_sel, int pos, int* __restrict__ cells) {
    constexpr int NT = 1024;
    __shared__ unsigned s_hist[8][256];
    __shared__ int s_wgt[32], s_weq[32];
    __shared__ unsigned s_prefix, s_mask;
    __shared__ int s_need;
    __shared__ int s_top[1024];

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hbank = warp & 7;
    const int top = n_vis < top_pools ? n_vis : top_pools;

    if (top > 0) {
        if (tid == 0) {
            s_prefix = 0u;
            s_mask = 0u;
            s_need = top;
        }
        __syncthreads();

        // 1. 4-pass 8-bit radix select with 8-way replicated histogram + parallel 256-thread descending prefix sum
        for (int shift = 24; shift >= 0; shift -= 8) {
            s_hist[tid >> 8][tid & 255] = 0u;
            s_hist[(tid >> 8) + 4][tid & 255] = 0u;
            __syncthreads();
            const unsigned prefix = s_prefix, mask = s_mask;
            for (int i = tid; i < n_vis; i += NT) {
                const unsigned k = dsa_score_key(sc[i]);
                if ((k & mask) == prefix) atomicAdd(&s_hist[hbank][(k >> shift) & 255u], 1u);
            }
            __syncthreads();
            int c = 0, w_inc = 0;
            if (tid < 256) {
                const int bidx = 255 - tid;
                c = (int) (s_hist[0][bidx] + s_hist[1][bidx] + s_hist[2][bidx] + s_hist[3][bidx] +
                           s_hist[4][bidx] + s_hist[5][bidx] + s_hist[6][bidx] + s_hist[7][bidx]);
                w_inc = dsa_warp_scan_inc(c, lane);
                if (lane == 31) s_wgt[warp] = w_inc;
            }
            __syncthreads();
            if (tid < 8) {
                int v = s_wgt[tid];
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    const int n = __shfl_up_sync(0xffffffffu, v, off);
                    if (tid >= off) v += n;
                }
                s_wgt[tid] = v;
            }
            __syncthreads();
            if (tid < 256) {
                const int inc = w_inc + (warp > 0 ? s_wgt[warp - 1] : 0);
                const int exc = inc - c;
                const int need = s_need;
                if (exc < need && inc >= need) {
                    const unsigned b = (unsigned) (255 - tid);
                    s_prefix = prefix | (b << shift);
                    s_mask = mask | (255u << shift);
                    s_need = need - exc;
                }
            }
            __syncthreads();
        }

        const unsigned cut = s_prefix;
        const int need_eq = s_need;

        // 2. Collect winners using 2-barrier warp-level exclusive scan
        const int chunk = (n_vis + NT - 1) / NT;
        const int lo = tid * chunk < n_vis ? tid * chunk : n_vis;
        const int hi = lo + chunk < n_vis ? lo + chunk : n_vis;
        int gt = 0, eq = 0;
        for (int i = lo; i < hi; ++i) {
            const unsigned k = dsa_score_key(sc[i]);
            gt += (k > cut);
            eq += (k == cut);
        }
        const int w_gt = dsa_warp_scan_inc(gt, lane);
        const int w_eq = dsa_warp_scan_inc(eq, lane);
        if (lane == 31) {
            s_wgt[warp] = w_gt;
            s_weq[warp] = w_eq;
        }
        __syncthreads();
        if (warp == 0) {
            const int g_tot = dsa_warp_scan_inc(s_wgt[lane], lane);
            const int e_tot = dsa_warp_scan_inc(s_weq[lane], lane);
            s_wgt[lane] = g_tot;
            s_weq[lane] = e_tot;
        }
        __syncthreads();
        const int n_gt = s_wgt[31];
        int og = (w_gt - gt) + (warp > 0 ? s_wgt[warp - 1] : 0);
        int oe = (w_eq - eq) + (warp > 0 ? s_weq[warp - 1] : 0);
        for (int i = lo; i < hi; ++i) {
            const unsigned k = dsa_score_key(sc[i]);
            if (k > cut) {
                s_top[og++] = i;
            } else if (k == cut) {
                if (oe < need_eq) s_top[n_gt + oe] = i;
                ++oe;
            }
        }
        __syncthreads();
    }

    // 4. 100% coalesced cell write across all 1024 threads
    const int n_top_cells = top * kpool;
    const int tail_base = top_pools * kpool;
    for (int i = tid; i < n_sel; i += NT) {
        if (i < n_top_cells) {
            const int r = i / kpool, m = i - r * kpool;
            cells[i] = s_top[r] * kpool + m;
        } else if (i >= tail_base) {
            const int m = i - tail_base;
            const int cell = n_vis * kpool + m;
            cells[i] = (m < kpool - 1 && cell <= pos) ? cell : -1;
        } else {
            cells[i] = -1;
        }
    }
}

// Vectorized BF16 mla_q_abs (64 x [512, 256]) -> FP16 q16[64, 512] using 16B uint4 loads!
__global__ void __launch_bounds__(256)
mla_qabs_bf16_k256_to_f16_kernel(const uint16_t* __restrict__ W, const float* __restrict__ in,
                                 __half* __restrict__ out16) {
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int total = (int) blockIdx.x * 32;
    const int h = total >> 9, r0 = total & 511;
    __shared__ __align__(16) float sx[256];
    sx[tid] = in[(size_t) h * 256 + tid];
    __syncthreads();
    const float4 x0 = ((const float4*) sx)[2 * lane + 0];
    const float4 x1 = ((const float4*) sx)[2 * lane + 1];
    const uint4* wh4 = (const uint4*) (W + (size_t) h * 512 * 256);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = r0 + warp + p * 8;
        const uint4 w = wh4[(size_t) r * 32 + lane];
        float acc = __uint_as_float(w.x << 16) * x0.x + __uint_as_float(w.x & 0xffff0000u) * x0.y
                  + __uint_as_float(w.y << 16) * x0.z + __uint_as_float(w.y & 0xffff0000u) * x0.w
                  + __uint_as_float(w.z << 16) * x1.x + __uint_as_float(w.z & 0xffff0000u) * x1.y
                  + __uint_as_float(w.w << 16) * x1.z + __uint_as_float(w.w & 0xffff0000u) * x1.w;
        acc = res_warp_sum(acc);
        if (lane == 0) out16[(size_t) h * 512 + r] = __float2half_rn(acc);
    }
}

// 1-wave WMMA split-K FlashMLA: grid = (nsp, 4) with nsp <= 12 (<= 48 blocks on 48 SMs!), BS = 512 (4 wave128s)
__global__ void __launch_bounds__(512)
mla_wmma_h16_c32_kernel(const __half* __restrict__ q16, const uint16_t* __restrict__ lat,
                        const int* __restrict__ cells, int n_sel, int cblk, float scale,
                        float* __restrict__ part) {
    using namespace mtmusa::wmma;
    constexpr int KV = 512;
    extern __shared__ __align__(16) unsigned char sm[];
    __half* s_lat = (__half*) sm;                     // 32 * 512 * 2 = 32768 B
    float* s_sp = (float*) (s_lat + 32 * KV);         // 4 * 16 * 32 * 4 = 8192 B
    __half* s_p16 = (__half*) (s_sp + 4 * 16 * 32);   // 16 * 32 * 2 = 1024 B
    __shared__ float s_m[16], s_l[16], s_res[16];
    __shared__ int s_cell[32];

    const int sp = (int) blockIdx.x, h0 = (int) blockIdx.y * 16;
    const int tid = (int) threadIdx.x, wave = tid >> 7, l128 = tid & 127, lane = tid & 31;
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    fragment<accumulator, 16, 16, 16, float> o_frag[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) fill_fragment(o_frag[d], 0.0f);

    const int cb0 = sp * cblk;
    const int cb1 = n_sel < cb0 + cblk ? n_sel : cb0 + cblk;
    const __half* q_base = q16 + (size_t) h0 * KV + wave * 128;

    for (int c = cb0; c < cb1; c += 32) {
        const int nc = (cb1 - c) < 32 ? (cb1 - c) : 32;
        if (tid < 32) s_cell[tid] = (tid < nc) ? cells[c + tid] : -1;
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 512 + tid;
            const int r = idx >> 6, col8 = idx & 63;
            const int cell = s_cell[r];
            ((uint4*) s_lat)[idx] = (cell >= 0) ? ((const uint4*) (lat + (size_t) cell * KV))[col8]
                                                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        fragment<accumulator, 16, 16, 16, float> s0, s1;
        fill_fragment(s0, 0.0f);
        fill_fragment(s1, 0.0f);
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
            fragment<matrix_a, 16, 16, 16, __half, row_major> fa;
            fragment<matrix_b, 16, 16, 16, __half, col_major> fb0, fb1;
            load_matrix_sync(fa, q_base + k, KV);
            load_matrix_sync(fb0, s_lat + wave * 128 + k, KV);
            load_matrix_sync(fb1, s_lat + 16 * KV + wave * 128 + k, KV);
            mma_sync(s0, fa, fb0, s0);
            mma_sync(s1, fa, fb1, s1);
        }
        store_matrix_sync(s_sp + wave * 512, s0, 32, mem_row_major);
        store_matrix_sync(s_sp + wave * 512 + 16, s1, 32, mem_row_major);
        __syncthreads();

        {
            const int h = tid >> 5, col = lane;
            const float val = (s_cell[col] >= 0)
                ? (s_sp[0 * 512 + tid] + s_sp[1 * 512 + tid] + s_sp[2 * 512 + tid] + s_sp[3 * 512 + tid]) * scale
                : -INFINITY;
            float mx = val;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, mx);
            const float res = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
            const float p = (val == -INFINITY) ? 0.0f : __expf(val - m_new);
            const float lp = res_warp_sum(p);
            s_p16[tid] = __float2half_rn(p);
            if (col == 0) {
                s_res[h] = res;
                s_m[h] = m_new;
                s_l[h] = s_l[h] * res + lp;
            }
        }
        __syncthreads();

        if (l128 < 32) {
            const int r0 = lane >> 3;
            const float rs0 = s_res[r0 + 0], rs1 = s_res[r0 + 4], rs2 = s_res[r0 + 8], rs3 = s_res[r0 + 12];
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                o_frag[d].x[0] *= rs0; o_frag[d].x[1] *= rs0;
                o_frag[d].x[2] *= rs1; o_frag[d].x[3] *= rs1;
                o_frag[d].x[4] *= rs2; o_frag[d].x[5] *= rs2;
                o_frag[d].x[6] *= rs3; o_frag[d].x[7] *= rs3;
            }
        }
        fragment<matrix_a, 16, 16, 16, __half, row_major> fp0, fp1;
        load_matrix_sync(fp0, s_p16, 32);
        load_matrix_sync(fp1, s_p16 + 16, 32);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            fragment<matrix_b, 16, 16, 16, __half, row_major> fv0, fv1;
            load_matrix_sync(fv0, s_lat + wave * 128 + d * 16, KV);
            load_matrix_sync(fv1, s_lat + 16 * KV + wave * 128 + d * 16, KV);
            mma_sync(o_frag[d], fp0, fv0, o_frag[d]);
            mma_sync(o_frag[d], fp1, fv1, o_frag[d]);
        }
        __syncthreads();
    }

    float* pm = part + ((size_t) sp * 64 + h0) * (KV + 2);
#pragma unroll
    for (int d = 0; d < 8; ++d) store_matrix_sync(pm + wave * 128 + d * 16, o_frag[d], KV + 2, mem_row_major);
    if (tid < 16) {
        pm[(size_t) tid * (KV + 2) + KV] = s_m[tid];
        pm[(size_t) tid * (KV + 2) + KV + 1] = s_l[tid];
    }
}

__global__ void __launch_bounds__(512)
mla_wmma_h16_c16_regq_kernel(const __half* __restrict__ q16, const uint16_t* __restrict__ lat,
                             const int* __restrict__ cells, int n_sel, int cblk, float scale,
                             float* __restrict__ part) {
    using namespace mtmusa::wmma;
    constexpr int KV = 512;
    extern __shared__ __align__(16) unsigned char sm[];
    __half* s_lat = (__half*) sm;                     // 16 * 512 * 2 = 16384 B
    float* s_sp = (float*) (s_lat + 16 * KV);         // 4 * 256 * 4 = 4096 B
    __half* s_p16 = (__half*) (s_sp + 4 * 256);       // 256 * 2 = 512 B
    __shared__ float s_m[16], s_l[16], s_res[16];
    __shared__ int s_cell[16];

    const int sp = (int) blockIdx.x, h0 = (int) blockIdx.y * 16;
    const int tid = (int) threadIdx.x, wave = tid >> 7, l128 = tid & 127, lane = tid & 31;
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    const __half* q_base = q16 + (size_t) h0 * KV + wave * 128;
    fragment<matrix_a, 16, 16, 16, __half, row_major> fa[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) load_matrix_sync(fa[k], q_base + k * 16, KV);

    fragment<accumulator, 16, 16, 16, float> o_frag[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) fill_fragment(o_frag[d], 0.0f);

    const int cb0 = sp * cblk;
    const int cb1 = n_sel < cb0 + cblk ? n_sel : cb0 + cblk;

    for (int c = cb0; c < cb1; c += 16) {
        const int nc = (cb1 - c) < 16 ? (cb1 - c) : 16;
        if (tid < 16) s_cell[tid] = (tid < nc) ? cells[c + tid] : -1;
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 512 + tid;
            const int r = idx >> 6, col8 = idx & 63;
            const int cell = s_cell[r];
            ((uint4*) s_lat)[idx] = (cell >= 0) ? ((const uint4*) (lat + (size_t) cell * KV))[col8]
                                                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        fragment<accumulator, 16, 16, 16, float> s0;
        fill_fragment(s0, 0.0f);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            fragment<matrix_b, 16, 16, 16, __half, col_major> fb0;
            load_matrix_sync(fb0, s_lat + wave * 128 + k * 16, KV);
            mma_sync(s0, fa[k], fb0, s0);
        }
        store_matrix_sync(s_sp + wave * 256, s0, 16, mem_row_major);
        __syncthreads();

        if (tid < 256) {
            const int h = tid >> 4, col = tid & 15;
            const float val = (s_cell[col] >= 0)
                ? (s_sp[tid] + s_sp[256 + tid] + s_sp[512 + tid] + s_sp[768 + tid]) * scale
                : -INFINITY;
            float mx = val;
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, mx);
            const float res = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
            const float p = (val == -INFINITY) ? 0.0f : __expf(val - m_new);
            float lp = p;
            lp += __shfl_xor_sync(0xffffffffu, lp, 8);
            lp += __shfl_xor_sync(0xffffffffu, lp, 4);
            lp += __shfl_xor_sync(0xffffffffu, lp, 2);
            lp += __shfl_xor_sync(0xffffffffu, lp, 1);
            s_p16[tid] = __float2half_rn(p);
            if (col == 0) {
                s_res[h] = res;
                s_m[h] = m_new;
                s_l[h] = s_l[h] * res + lp;
            }
        }
        __syncthreads();

        if (l128 < 32) {
            const int r0 = lane >> 3;
            const float rs0 = s_res[r0 + 0], rs1 = s_res[r0 + 4], rs2 = s_res[r0 + 8], rs3 = s_res[r0 + 12];
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                o_frag[d].x[0] *= rs0; o_frag[d].x[1] *= rs0;
                o_frag[d].x[2] *= rs1; o_frag[d].x[3] *= rs1;
                o_frag[d].x[4] *= rs2; o_frag[d].x[5] *= rs2;
                o_frag[d].x[6] *= rs3; o_frag[d].x[7] *= rs3;
            }
        }
        fragment<matrix_a, 16, 16, 16, __half, row_major> fp0;
        load_matrix_sync(fp0, s_p16, 16);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            fragment<matrix_b, 16, 16, 16, __half, row_major> fv0;
            load_matrix_sync(fv0, s_lat + wave * 128 + d * 16, KV);
            mma_sync(o_frag[d], fp0, fv0, o_frag[d]);
        }
        __syncthreads();
    }

    float* pm = part + ((size_t) sp * 64 + h0) * (KV + 2);
#pragma unroll
    for (int d = 0; d < 8; ++d) store_matrix_sync(pm + wave * 128 + d * 16, o_frag[d], KV + 2, mem_row_major);
    if (tid < 16) {
        pm[(size_t) tid * (KV + 2) + KV] = s_m[tid];
        pm[(size_t) tid * (KV + 2) + KV + 1] = s_l[tid];
    }
}

// Wave 20: Warp-parallel float2 mla_wmma_combine (64x2 blocks, 128 threads -> 256 cols/block, 1.53x faster).
__global__ void __launch_bounds__(128)
mla_wmma_combine_kernel(const float* __restrict__ part, int n_splits, float* __restrict__ ctx) {
    constexpr int KV = 512;
    const int h = (int) blockIdx.x, col0 = (int) blockIdx.y * 256, tid = (int) threadIdx.x;
    __shared__ float s_w[16], s_invL;
    if (tid < 32) {
        const float m = (tid < n_splits) ? part[((size_t) tid * 64 + h) * (KV + 2) + KV] : -INFINITY;
        const float l = (tid < n_splits) ? part[((size_t) tid * 64 + h) * (KV + 2) + KV + 1] : 0.0f;
        float M = m;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        const float w = (tid < n_splits && m != -INFINITY) ? __expf(m - M) : 0.0f;
        if (tid < n_splits) s_w[tid] = w;
        float L = w * l;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) L += __shfl_xor_sync(0xffffffffu, L, o);
        if (tid == 0) s_invL = (L > 0.0f) ? __frcp_rn(L) : 0.0f;
    }
    __syncthreads();
    const int c = col0 + tid * 2;
    float a0 = 0.0f, a1 = 0.0f;
    const float* p = part + (size_t) h * (KV + 2) + c;
    constexpr size_t kStep = (size_t) 64 * (KV + 2);
    for (int sp = 0; sp < n_splits; ++sp, p += kStep) {
        const float w = s_w[sp];
        const float2 v = *reinterpret_cast<const float2*>(p);
        a0 += w * v.x;
        a1 += w * v.y;
    }
    const float invL = s_invL;
    *reinterpret_cast<float2*>(ctx + (size_t) h * KV + c) = make_float2(a0 * invL, a1 * invL);
}

// Vectorized BF16 mla_out (64 x [v_head, 512]) -> q8_1[64 * v_head / 32] using 16B uint4 loads + sx[512] smem.
__global__ void __launch_bounds__(256)
mla_out_bf16_q8_kernel(const uint16_t* __restrict__ W, const float* __restrict__ ctx,
                       int v_head, block_q8_1_res* __restrict__ out_q8) {
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = (int) blockIdx.x * 32;
    const int h = row0 / v_head;
    __shared__ __align__(16) float sx[512];
    __shared__ float s_o[32];
    const float4* c4 = (const float4*) (ctx + (size_t) h * 512);
    if (tid < 128) ((float4*) sx)[tid] = c4[tid];
    __syncthreads();

    const uint4* wbase = (const uint4*) (W + (size_t) row0 * 512);
    const float4* x4 = (const float4*) sx;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rloc = warp * 4 + j;
        const uint4* wr = wbase + (size_t) rloc * 64;
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int k = lane + p * 32;
            const uint4 w = wr[k];
            const float4 x0 = x4[2 * k + 0];
            const float4 x1 = x4[2 * k + 1];
            acc += __uint_as_float(w.x << 16) * x0.x + __uint_as_float(w.x & 0xffff0000u) * x0.y
                 + __uint_as_float(w.y << 16) * x0.z + __uint_as_float(w.y & 0xffff0000u) * x0.w
                 + __uint_as_float(w.z << 16) * x1.x + __uint_as_float(w.z & 0xffff0000u) * x1.y
                 + __uint_as_float(w.w << 16) * x1.z + __uint_as_float(w.w & 0xffff0000u) * x1.w;
        }
        acc = res_warp_sum(acc);
        if (lane == 0) s_o[rloc] = acc;
    }
    __syncthreads();
    if (warp == 0) res_q8_1_store_warp(s_o[lane], out_q8 + (row0 >> 5), lane);
}

struct MlaMusaScratch {
    __half* q16 = nullptr;
    float* ctx = nullptr;
    float* part = nullptr;
    bool attr_set = false;
};
MlaMusaScratch g_mla_musa[16];

}  // namespace
#endif

bool dsa_score_wmma_musa(const float* iq, const float* pooled, const float* iw,
                         int key_dim, int idx_heads, int n_pools, float* score, cudaStream_t s) {
#ifdef STRATA_USE_MUSA
    if (key_dim != 128 || idx_heads != 32 || n_pools <= 0) return false;
    const unsigned nb = (unsigned) ((n_pools + 15) / 16);
    dsa_score_wmma_musa_kernel<<<nb, 128, 0, s>>>(iq, pooled, iw, n_pools, score);
    return true;
#else
    (void) iq; (void) pooled; (void) iw; (void) key_dim; (void) idx_heads; (void) n_pools; (void) score; (void) s;
    return false;
#endif
}

bool dsa_select_fast_musa(const float* score, int n_vis, int kpool, int top_pools,
                          int n_sel, int pos, int* cells, cudaStream_t s) {
#ifdef STRATA_USE_MUSA
    if (n_vis < 0 || top_pools <= 0 || top_pools > 1024 || kpool <= 0 || n_sel <= 0) return false;
    dsa_select_fast_musa_kernel<<<1, 1024, 0, s>>>(score, n_vis, kpool, top_pools, n_sel, pos, cells);
    return true;
#else
    (void) score; (void) n_vis; (void) kpool; (void) top_pools; (void) n_sel; (void) pos; (void) cells; (void) s;
    return false;
#endif
}

bool mla_wmma_musa(const float* q, const uint16_t* wk_b, const uint16_t* wv_b, const uint16_t* lat,
                   const int* cells, int n_sel, int n_head, int qk_nope, int kv_lora, int v_head,
                   void* out_q8_1, cudaStream_t s, bool lat_q8, const MlaMarks* marks) {
#ifdef STRATA_USE_MUSA
    if (lat_q8 || n_head != 64 || qk_nope != 256 || kv_lora != 512 || (v_head & 31) != 0 || n_sel <= 0) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    MlaMusaScratch& sc = g_mla_musa[dev];
    if (!sc.attr_set) {
        if (cudaFuncSetAttribute(mla_wmma_h16_c32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 43008) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        sc.attr_set = true;
    }
    if (sc.part == nullptr) {
        if (cudaMalloc(&sc.q16, (size_t) 64 * 512 * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&sc.ctx, (size_t) 64 * 512 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&sc.part, (size_t) 12 * 64 * 514 * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    const auto mark = [marks](const char* nm) {
        if (marks) marks->fn(marks->ctx, nm);
    };
    mla_qabs_bf16_k256_to_f16_kernel<<<64 * 512 / 32, 256, 0, s>>>(wk_b, q, sc.q16);
    mark("mla_q_abs");
    int cblk = ((n_sel + 11) / 12 + 15) & ~15;
    if (cblk < 16) cblk = 16;
    const int nsp = (n_sel + cblk - 1) / cblk;
    mla_wmma_h16_c16_regq_kernel<<<dim3((unsigned) nsp, 4), 512, 21504, s>>>(
        sc.q16, lat, cells, n_sel, cblk, 1.0f / std::sqrt((float) qk_nope), sc.part);
    mla_wmma_combine_kernel<<<dim3(64, 2), 128, 0, s>>>(sc.part, nsp, sc.ctx);
    mark("mla_attend");
    mla_out_bf16_q8_kernel<<<(unsigned) (64 * v_head / 32), 256, 0, s>>>(
        wv_b, sc.ctx, v_head, (block_q8_1_res*) out_q8_1);
    mark("mla_out");
    return true;
#else
    (void) q; (void) wk_b; (void) wv_b; (void) lat; (void) cells; (void) n_sel; (void) n_head;
    (void) qk_nope; (void) kv_lora; (void) v_head; (void) out_q8_1; (void) s; (void) lat_q8; (void) marks;
    return false;
#endif
}


#ifdef STRATA_USE_MUSA
namespace {

struct block_q4_K_musa {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(block_q4_K_musa) == 144, "block_q4_K_musa");

struct __align__(16) block_q6_u8_musa {
    __half d;
    uint16_t pad[7];
    int8_t scales[16];
    uint8_t qs[256];
};
static_assert(sizeof(block_q6_u8_musa) == 288, "block_q6_u8_musa");

struct MusaMvBatch {
    static constexpr int kMax = 4;
    MvJob j[kMax];
    int blk_end[kMax];
    int n;
};

template<int WPB, int NC, int KT_BLK>
__global__ void __launch_bounds__(WPB * 32) mv_q4k_cols_musa_kernel(const MusaMvBatch b) {
    constexpr int KT_Q8 = KT_BLK * 8;
    __shared__ unsigned s_qs[NC][KT_Q8][8];
    __shared__ float2 s_ds[NC][KT_Q8];

    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bi_off = lane >> 3;    // 0..3
    const int q4_idx = lane & 7;     // 0..7
    const int j = q4_idx >> 1;       // 0..3
    const int hq = q4_idx & 1;       // 0..1
    const int row = (bid - blk0) * WPB + warp;
    const int nb = J.n_in >> 8;
    const int nc = J.ncol;
    const int is0 = 2 * j;
    const int is1 = 2 * j + 1;
    const int off4 = hq * 4;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    const block_q4_K_musa* __restrict__ wrow =
        (const block_q4_K_musa*) J.w + (size_t) (row < J.n_out ? row : 0) * nb;

    for (int b0 = 0; b0 < nb; b0 += KT_BLK) {
        const int b_lim = min(KT_BLK, nb - b0);
        const int q8_lim = b_lim * 8;
        const int total_q8 = NC * q8_lim;
        for (int idx = tid; idx < total_q8; idx += WPB * 32) {
            const int c = idx / q8_lim;
            const int q = idx % q8_lim;
            const int cc = min(c, nc - 1);
            const block_q8_1_res* xb =
                (const block_q8_1_res*) ((const uint8_t*) J.xq + (int64_t) cc * J.xq_cstride) + (b0 * 8 + q);
            s_ds[c][q] = make_float2(__low2float(xb->ds), __high2float(xb->ds));
            const int* qp = (const int*) xb->qs;
#pragma unroll
            for (int t = 0; t < 8; ++t) s_qs[c][q][t] = (unsigned) qp[t] ^ 0x80808080u;
        }
        __syncthreads();

        if (row < J.n_out) {
            for (int b_step = 0; b_step < b_lim; b_step += 4) {
                const int bi = b0 + b_step + bi_off;
                if (bi < nb) {
                    const int q8_base = (b_step + bi_off) * 8 + 2 * j;
                    const block_q4_K_musa* blk = wrow + bi;
                    uint4 hdr;
                    if (q4_idx == 0) hdr = *(const uint4*) blk;
                    hdr.x = __shfl_sync(0xffffffffu, hdr.x, bi_off * 8);
                    hdr.y = __shfl_sync(0xffffffffu, hdr.y, bi_off * 8);
                    hdr.z = __shfl_sync(0xffffffffu, hdr.z, bi_off * 8);
                    hdr.w = __shfl_sync(0xffffffffu, hdr.w, bi_off * 8);

                    const half2 dm = *(const half2*) &hdr.x;
                    const float d = __low2float(dm);
                    const float dmin = __high2float(dm);
                    const uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
                    uint32_t sc0, mn0, sc1, mn1;
                    if (j < 2) {
                        sc0 = (s0 >> (is0 * 8)) & 63u;
                        mn0 = (s1 >> (is0 * 8)) & 63u;
                        sc1 = (s0 >> (is1 * 8)) & 63u;
                        mn1 = (s1 >> (is1 * 8)) & 63u;
                    } else {
                        const int sh0 = (is0 - 4) * 8;
                        const int sh1 = (is1 - 4) * 8;
                        sc0 = ((s2 >> sh0) & 0xFu) | (((s0 >> (sh0 + 6)) & 3u) << 4);
                        mn0 = ((s2 >> (sh0 + 4)) & 0xFu) | (((s1 >> (sh0 + 6)) & 3u) << 4);
                        sc1 = ((s2 >> sh1) & 0xFu) | (((s0 >> (sh1 + 6)) & 3u) << 4);
                        mn1 = ((s2 >> (sh1 + 4)) & 0xFu) | (((s1 >> (sh1 + 6)) & 3u) << 4);
                    }
                    const float d_sc0 = d * (float) sc0;
                    const float d_sc1 = d * (float) sc1;
                    const float m0 = (hq == 0) ? (dmin * (float) mn0) : 0.0f;
                    const float m1 = (hq == 0) ? (dmin * (float) mn1) : 0.0f;

                    const uint4 qw = *(const uint4*) (blk->qs + 16 * q4_idx);
                    const unsigned lo0 = qw.x & 0x0F0F0F0Fu, hi0 = (qw.x >> 4) & 0x0F0F0F0Fu;
                    const unsigned lo1 = qw.y & 0x0F0F0F0Fu, hi1 = (qw.y >> 4) & 0x0F0F0F0Fu;
                    const unsigned lo2 = qw.z & 0x0F0F0F0Fu, hi2 = (qw.z >> 4) & 0x0F0F0F0Fu;
                    const unsigned lo3 = qw.w & 0x0F0F0F0Fu, hi3 = (qw.w >> 4) & 0x0F0F0F0Fu;

                    unsigned sum_lo = __dp4a(lo0, 0x01010101u, 0u);
                    sum_lo = __dp4a(lo1, 0x01010101u, sum_lo);
                    sum_lo = __dp4a(lo2, 0x01010101u, sum_lo);
                    sum_lo = __dp4a(lo3, 0x01010101u, sum_lo);
                    unsigned sum_hi = __dp4a(hi0, 0x01010101u, 0u);
                    sum_hi = __dp4a(hi1, 0x01010101u, sum_hi);
                    sum_hi = __dp4a(hi2, 0x01010101u, sum_hi);
                    sum_hi = __dp4a(hi3, 0x01010101u, sum_hi);
                    const int corr_lo = 128 * (int) sum_lo;
                    const int corr_hi = 128 * (int) sum_hi;

#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const uint4 x0 = *(const uint4*) (s_qs[c][q8_base] + off4);
                        const uint4 x1 = *(const uint4*) (s_qs[c][q8_base + 1] + off4);
                        unsigned udot0 = __dp4a(lo0, x0.x, 0u);
                        udot0 = __dp4a(lo1, x0.y, udot0);
                        udot0 = __dp4a(lo2, x0.z, udot0);
                        udot0 = __dp4a(lo3, x0.w, udot0);

                        unsigned udot1 = __dp4a(hi0, x1.x, 0u);
                        udot1 = __dp4a(hi1, x1.y, udot1);
                        udot1 = __dp4a(hi2, x1.z, udot1);
                        udot1 = __dp4a(hi3, x1.w, udot1);

                        const float2 ds0 = s_ds[c][q8_base];
                        const float2 ds1 = s_ds[c][q8_base + 1];
                        acc[c] += d_sc0 * ds0.x * (float) ((int) udot0 - corr_lo) - m0 * ds0.y;
                        acc[c] += d_sc1 * ds1.x * (float) ((int) udot1 - corr_hi) - m1 * ds1.y;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < J.n_out) {
        const float bias = J.bias ? J.bias[row] : 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = acc[c];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lane == 0 && c < nc) J.y[(int64_t) c * J.y_cstride + row] = J.alpha * v + bias;
        }
    }
}

template<int WPB, int NC, int KT_BLK>
__global__ void __launch_bounds__(WPB * 32) mv_q6u8_cols_musa_kernel(const MvJob J) {
    constexpr int KT_Q8 = KT_BLK * 8;
    constexpr int KT_G = KT_BLK * 16;
    __shared__ unsigned s_wu[NC][KT_G][4];
    __shared__ int s_sw16[NC][KT_G];
    __shared__ float s_xd[NC][KT_Q8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WPB + warp;
    const int nb = J.n_in >> 8;
    const int nc = J.ncol;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    const block_q6_u8_musa* __restrict__ wrow =
        (const block_q6_u8_musa*) J.w + (size_t) (row < J.n_out ? row : 0) * nb;

    for (int b0 = 0; b0 < nb; b0 += KT_BLK) {
        const int b_lim = min(KT_BLK, nb - b0);
        const int q8_lim = b_lim * 8;
        const int total_q8 = NC * q8_lim;
        for (int idx = tid; idx < total_q8; idx += WPB * 32) {
            const int c = idx / q8_lim;
            const int q = idx % q8_lim;
            const int cc = min(c, nc - 1);
            const block_q8_1_res* xb =
                (const block_q8_1_res*) ((const uint8_t*) J.xq + (int64_t) cc * J.xq_cstride) + (b0 * 8 + q);
            const int* qp = (const int*) xb->qs;
            unsigned sw0 = 0u, sw1 = 0u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned w0 = (unsigned) qp[t] ^ 0x80808080u;
                const unsigned w1 = (unsigned) qp[t + 4] ^ 0x80808080u;
                s_wu[c][2 * q + 0][t] = w0;
                s_wu[c][2 * q + 1][t] = w1;
                sw0 = __dp4a(w0, 0x01010101u, sw0);
                sw1 = __dp4a(w1, 0x01010101u, sw1);
            }
            s_sw16[c][2 * q + 0] = 32 * (int) sw0 - 65536;
            s_sw16[c][2 * q + 1] = 32 * (int) sw1 - 65536;
            s_xd[c][q] = __low2float(xb->ds);
        }
        __syncthreads();

        if (row < J.n_out) {
            const int ng_tile = b_lim * 16;
            for (int gg = lane; gg < ng_tile; gg += 32) {
                const int bi = b0 + (gg >> 4);
                const int g = gg & 15;
                const block_q6_u8_musa* blk = wrow + bi;
                const uint4 qw = *(const uint4*) (blk->qs + 16 * g);
                const unsigned sq = __dp4a(qw.x + qw.y + qw.z + qw.w, 0x01010101u, 0u);
                const int sq128 = (int) sq << 7;
                const float ds = __half2float(blk->d) * (float) blk->scales[g];
                const int q8_i = gg >> 1;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const uint4 wu = *(const uint4*) s_wu[c][gg];
                    unsigned dot = __dp4a(qw.x, wu.x, 0u);
                    dot = __dp4a(qw.y, wu.y, dot);
                    dot = __dp4a(qw.z, wu.z, dot);
                    dot = __dp4a(qw.w, wu.w, dot);
                    acc[c] += ds * s_xd[c][q8_i] * (float) ((int) dot - sq128 - s_sw16[c][gg]);
                }
            }
        }
        __syncthreads();
    }

    if (row < J.n_out) {
        const float bias = J.bias ? J.bias[row] : 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = acc[c];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lane == 0 && c < nc) J.y[(int64_t) c * J.y_cstride + row] = J.alpha * v + bias;
        }
    }
}

void launch_q4k_batch(const MusaMvBatch& b, int blocks, int nc, cudaStream_t s) {
    switch (nc) {
        case 1: mv_q4k_cols_musa_kernel<16, 1, 8><<<blocks, 512, 0, s>>>(b); break;
        case 2: mv_q4k_cols_musa_kernel<16, 2, 8><<<blocks, 512, 0, s>>>(b); break;
        case 3: mv_q4k_cols_musa_kernel<16, 3, 8><<<blocks, 512, 0, s>>>(b); break;
        case 4: mv_q4k_cols_musa_kernel<16, 4, 8><<<blocks, 512, 0, s>>>(b); break;
        case 5: mv_q4k_cols_musa_kernel<8, 5, 4><<<blocks, 256, 0, s>>>(b); break;
        case 6: mv_q4k_cols_musa_kernel<8, 6, 4><<<blocks, 256, 0, s>>>(b); break;
        case 7: mv_q4k_cols_musa_kernel<8, 7, 4><<<blocks, 256, 0, s>>>(b); break;
        default: mv_q4k_cols_musa_kernel<8, 8, 4><<<blocks, 256, 0, s>>>(b); break;
    }
}

void launch_q6u8_job(const MvJob& J, cudaStream_t s) {
    constexpr int WPB = 16;
    const int blocks = (J.n_out + WPB - 1) / WPB;
    switch (J.ncol) {
        case 1: mv_q6u8_cols_musa_kernel<WPB, 1, 8><<<blocks, WPB * 32, 0, s>>>(J); break;
        case 2: mv_q6u8_cols_musa_kernel<WPB, 2, 8><<<blocks, WPB * 32, 0, s>>>(J); break;
        case 3: mv_q6u8_cols_musa_kernel<WPB, 3, 8><<<blocks, WPB * 32, 0, s>>>(J); break;
        case 4: mv_q6u8_cols_musa_kernel<WPB, 4, 8><<<blocks, WPB * 32, 0, s>>>(J); break;
        case 5: mv_q6u8_cols_musa_kernel<WPB, 5, 4><<<blocks, WPB * 32, 0, s>>>(J); break;
        case 6: mv_q6u8_cols_musa_kernel<WPB, 6, 4><<<blocks, WPB * 32, 0, s>>>(J); break;
        case 7: mv_q6u8_cols_musa_kernel<WPB, 7, 4><<<blocks, WPB * 32, 0, s>>>(J); break;
        default: mv_q6u8_cols_musa_kernel<WPB, 8, 4><<<blocks, WPB * 32, 0, s>>>(J); break;
    }
}

}  // namespace
#endif

bool mv_cols_musa(const MvJob* jobs, int n, bool* done, cudaStream_t s) {
#ifdef STRATA_USE_MUSA
    for (int i = 0; i < n; ++i) {
        if (done[i]) continue;
        const MvJob& J0 = jobs[i];
        if (J0.type == 12 && J0.xq != nullptr && J0.ncol >= 1 && J0.ncol <= 8 && (J0.n_in & 255) == 0 &&
            (((uintptr_t) J0.w) & 15u) == 0) {
            const int nc = J0.ncol;
            const int wpb = nc <= 4 ? 16 : 8;
            MusaMvBatch b{};
            int acc = 0, m = 0;
            for (int k = i; k < n && m < MusaMvBatch::kMax; ++k) {
                if (done[k]) continue;
                const MvJob& Jk = jobs[k];
                if (Jk.type == 12 && Jk.xq != nullptr && Jk.ncol == nc && (Jk.n_in & 255) == 0 &&
                    (((uintptr_t) Jk.w) & 15u) == 0) {
                    b.j[m] = Jk;
                    acc += (Jk.n_out + wpb - 1) / wpb;
                    b.blk_end[m++] = acc;
                    done[k] = true;
                }
            }
            if (m > 0) {
                b.n = m;
                launch_q4k_batch(b, acc, nc, s);
            }
        } else if (J0.type == kTypeQ6_U8 && J0.xq != nullptr && J0.ncol >= 1 && J0.ncol <= 8 &&
                   (J0.n_in & 255) == 0 && (((uintptr_t) J0.w) & 15u) == 0) {
            launch_q6u8_job(J0, s);
            done[i] = true;
        }
    }
    return true;
#else
    (void) jobs; (void) n; (void) done; (void) s;
    return false;
#endif
}


#ifdef STRATA_USE_MUSA
namespace {

struct __align__(16) row_exp4_soa_m {
    uint8_t qs[2048];
    uint8_t scales[64];
    half d[16];
};
static_assert(sizeof(row_exp4_soa_m) == 2144, "row_exp4_soa_m size");

__device__ __forceinline__ int m_get_int_b2(const void* x, int i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    return (int) x16[2 * i32] | ((int) x16[2 * i32 + 1] << 16);
}

__device__ __forceinline__ uint4 m_hip_fast_signs(unsigned b) {
    b &= 255u;
    const unsigned lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    const unsigned hi = ((((b >> 4) & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return make_uint4(lo * 255u, lo, hi * 255u, hi);
}

__global__ void __launch_bounds__(256)
iq3_expand_soa_2144_kernel(const block_iq3_s* __restrict__ src, row_exp4_soa_m* __restrict__ dst, int nb) {
    __shared__ uint32_t s_grid[512];
    s_grid[threadIdx.x] = iq3s_grid[threadIdx.x];
    s_grid[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
    __syncthreads();
    const int sb = (int) blockIdx.x * 8 + (int) (threadIdx.x >> 5);
    if (sb >= nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int row = sb >> 4, kbx = sb & 15;
    const block_iq3_s& x = src[sb];
    row_exp4_soa_m& y = dst[row];
    if (lane == 0) {
        y.d[kbx] = x.d;
        ((uint32_t*) y.scales)[kbx] = *(const uint32_t*) x.scales;
    }
    const int g = lane & 7, p = lane >> 3;
    const uint8_t* qs = x.qs + 8 * g;
    const uint32_t qh = x.qh[g];
    const uint32_t g0 = s_grid[qs[2 * p + 0] | ((qh << (8 - 2 * p)) & 256u)];
    const uint32_t g1 = s_grid[qs[2 * p + 1] | ((qh << (7 - 2 * p)) & 256u)];
    const uint32_t sg = x.signs[4 * g + p];
    uint32_t word = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int a0 = (int) ((g0 >> (8 * j)) & 0xFFu);
        const int a1 = (int) ((g1 >> (8 * j)) & 0xFFu);
        const int v0 = ((sg >> (j + 0)) & 1u) ? -a0 : a0;
        const int v1 = ((sg >> (j + 4)) & 1u) ? -a1 : a1;
        const uint32_t n0 = (uint32_t) ((v0 + 15) >> 1);
        const uint32_t n1 = (uint32_t) ((v1 + 15) >> 1);
        word |= ((n0 | (n1 << 4)) << (8 * j));
    }
    ((uint32_t*) (y.qs + kbx * 128 + 16 * g))[p] = word;
}

__device__ __forceinline__ void
sh_down_q6u8_2048_body(const block_q6_u8_musa* __restrict__ sh_w, const block_q8_1_res* __restrict__ sh_xq,
                       float* __restrict__ sh_out, int row, int tid, int lane,
                       unsigned* s_wu, int* s_sw, float* s_xd) {
    if (tid < 64) {
        const block_q8_1_res* xb = sh_xq + tid;
        const int* q = (const int*) xb->qs;
        unsigned sw0 = 0u, sw1 = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned w0 = (unsigned) q[j] ^ 0x80808080u;
            const unsigned w1 = (unsigned) q[j + 4] ^ 0x80808080u;
            s_wu[(2 * tid + 0) * 4 + j] = w0;
            s_wu[(2 * tid + 1) * 4 + j] = w1;
            sw0 = __dp4a(w0, 0x01010101u, sw0);
            sw1 = __dp4a(w1, 0x01010101u, sw1);
        }
        s_sw[2 * tid + 0] = 32 * (int) sw0 - 65536;
        s_sw[2 * tid + 1] = 32 * (int) sw1 - 65536;
        s_xd[tid] = __low2float(xb->ds);
    }
    __syncthreads();
    if (row < 4096) {
        const block_q6_u8_musa* wrow = sh_w + (size_t) row * 8;
        float acc = 0.0f;
        for (int gg = lane; gg < 128; gg += 32) {
            const int bi = gg >> 4, g = gg & 15;
            const block_q6_u8_musa* blk = wrow + bi;
            const uint4 qw = *(const uint4*) (blk->qs + 16 * g);
            const unsigned* wu = s_wu + gg * 4;
            unsigned dot = __dp4a(qw.x, wu[0], 0u);
            dot = __dp4a(qw.y, wu[1], dot);
            dot = __dp4a(qw.z, wu[2], dot);
            dot = __dp4a(qw.w, wu[3], dot);
            const unsigned sq = __dp4a(qw.x + qw.y + qw.z + qw.w, 0x01010101u, 0u);
            const int sumi = ((int) dot - ((int) sq << 7) - s_sw[gg]) * (int) blk->scales[g];
            acc += __half2float(blk->d) * s_xd[gg >> 1] * sumi;
        }
        const float sv = res_warp_sum(acc);
        if (lane == 0) sh_out[row] = sv;
    }
}

__global__ void __launch_bounds__(1024)
moe_gate_up_exp4_soa_musa_kernel(const MoeDev d, int k, int n_ff, float limit,
                                 const block_q8_1_res* __restrict__ xq, block_q8_1_res* __restrict__ hq,
                                 const block_q6_u8_musa* __restrict__ sh_w,
                                 const block_q8_1_res* __restrict__ sh_xq,
                                 float* __restrict__ sh_out,
                                 const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
    const int ei = (int) blockIdx.y, chunk = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ unsigned s_wu[128 * 8];
    __shared__ float s_xd[128];
    __shared__ int s_sw[128];
    __shared__ float sg[32], su[32];

    if (ei >= k) {
        if (sh_w != nullptr) {
            const int row = (ei - k) * n_ff + chunk * 32 + warp;
            sh_down_q6u8_2048_body(sh_w, sh_xq, sh_out, row, tid, lane, s_wu, s_sw, s_xd);
        }
        return;
    }
    const unsigned long long ptr = d.plan_ptr[ei];
    if (ptr == 0ull) return;
    if (tid < 128) {
        const block_q8_1_res* xb = xq + tid;
        const int* q = (const int*) xb->qs;
        unsigned sw = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned w = (unsigned) q[i] ^ 0x80808080u;
            s_wu[tid * 8 + i] = w;
            sw = __dp4a(w, 0x01010101u, sw);
        }
        s_xd[tid] = __low2float(xb->ds);
        s_sw[tid] = (int) sw;
    }
    __syncthreads();

    const row_exp4_soa_m* blob = (const row_exp4_soa_m*) (gbase + (size_t) ptr);
    const int r = chunk * 32 + warp;
    const row_exp4_soa_m* rg = blob + r;
    const row_exp4_soa_m* ru = blob + (n_ff + r);
    float ag = 0.0f, au = 0.0f;
    for (int kk = lane; kk < 128; kk += 32) {
        const int kbx = kk >> 3;
        const unsigned* wu = s_wu + kk * 8;
        const unsigned w0 = wu[0], w1 = wu[1], w2 = wu[2], w3 = wu[3];
        const unsigned w4 = wu[4], w5 = wu[5], w6 = wu[6], w7 = wu[7];
        const float xd = s_xd[kk];
        const int sw15 = 61440 - 15 * s_sw[kk];

        const uint4 qg = ((const uint4*) rg->qs)[kk];
        unsigned snw = 0u, sn4 = 0u;
        unsigned n0 = qg.x & 0x0F0F0F0Fu, n1 = (qg.x >> 4) & 0x0F0F0F0Fu;
        snw = __dp4a(n0, w0, snw); snw = __dp4a(n1, w1, snw); sn4 += n0 + n1;
        n0 = qg.y & 0x0F0F0F0Fu; n1 = (qg.y >> 4) & 0x0F0F0F0Fu;
        snw = __dp4a(n0, w2, snw); snw = __dp4a(n1, w3, snw); sn4 += n0 + n1;
        n0 = qg.z & 0x0F0F0F0Fu; n1 = (qg.z >> 4) & 0x0F0F0F0Fu;
        snw = __dp4a(n0, w4, snw); snw = __dp4a(n1, w5, snw); sn4 += n0 + n1;
        n0 = qg.w & 0x0F0F0F0Fu; n1 = (qg.w >> 4) & 0x0F0F0F0Fu;
        snw = __dp4a(n0, w6, snw); snw = __dp4a(n1, w7, snw); sn4 += n0 + n1;
        int sumi = 2 * (int) snw - 256 * (int) __dp4a(sn4, 0x01010101u, 0u) + sw15;
        sumi *= 1 + 2 * ((rg->scales[kk >> 1] >> ((kk & 1) * 4)) & 0x0F);
        ag += __half2float(rg->d[kbx]) * xd * sumi;

        const uint4 qu = ((const uint4*) ru->qs)[kk];
        snw = 0u; sn4 = 0u;
        n0 = qu.x & 0x0F0F0F0Fu; n1 = (qu.x >> 4) & 0x0F0F0F0Fu;
        snw = __dp4a(n0, w0, snw); snw = __dp4a(n1, w1, snw); sn4 += n0 + n1;
        n0 = qu.y & 0x0F0F0F0Fu; n1 = (qu.y >> 4) & 0x0F0F0F0Fu;
        snw = __dp4a(n0, w2, snw); snw = __dp4a(n1, w3, snw); sn4 += n0 + n1;
        n0 = qu.z & 0x0F0F0F0Fu; n1 = (qu.z >> 4) & 0x0F0F0F0Fu;
        snw = __dp4a(n0, w4, snw); snw = __dp4a(n1, w5, snw); sn4 += n0 + n1;
        n0 = qu.w & 0x0F0F0F0Fu; n1 = (qu.w >> 4) & 0x0F0F0F0Fu;
        snw = __dp4a(n0, w6, snw); snw = __dp4a(n1, w7, snw); sn4 += n0 + n1;
        int sumu = 2 * (int) snw - 256 * (int) __dp4a(sn4, 0x01010101u, 0u) + sw15;
        sumu *= 1 + 2 * ((ru->scales[kk >> 1] >> ((kk & 1) * 4)) & 0x0F);
        au += __half2float(ru->d[kbx]) * xd * sumu;
    }
    const float s0 = res_warp_sum(ag);
    const float s1 = res_warp_sum(au);
    if (lane == 0) { sg[warp] = s0; su[warp] = s1; }
    __syncthreads();
    if (warp == 0) {
        const float g = fminf(sg[lane], limit);
        const float u = fminf(fmaxf(su[lane], -limit), limit);
        res_q8_1_store_warp((g / (1.0f + expf(-g))) * u, hq + (size_t) ei * (n_ff / 32) + chunk, lane);
    }
}

// Wave 18: 512-thread (16 warps x 2 rows/warp) sequential gate+up EXP4-SoA + fused Q6_U8 sh_down
// with __align__(16) uint4 s_wu loads & precomputed s_sw15 (145.1 us, 547 GB/s, bit-exact).
__global__ void __launch_bounds__(512)
moe_gate_up_exp4_soa_seq512_musa_kernel(const MoeDev d, int k, int n_ff, float limit,
                                        const block_q8_1_res* __restrict__ xq, block_q8_1_res* __restrict__ hq,
                                        const block_q6_u8_musa* __restrict__ sh_w,
                                        const block_q8_1_res* __restrict__ sh_xq,
                                        float* __restrict__ sh_out,
                                        const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
    const int ei = (int) blockIdx.y, chunk = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ __align__(16) unsigned s_wu[128][8];
    __shared__ float s_xd[128];
    __shared__ int s_sw[128];
    __shared__ float sg[32], su[32];

    if (ei >= k) {
        if (sh_w != nullptr) {
            if (tid < 64) {
                const block_q8_1_res* xb = sh_xq + tid;
                const int* q = (const int*) xb->qs;
                unsigned sw0 = 0u, sw1 = 0u;
                unsigned* wflat = &s_wu[0][0];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned w0 = (unsigned) q[j] ^ 0x80808080u;
                    const unsigned w1 = (unsigned) q[j + 4] ^ 0x80808080u;
                    wflat[(2 * tid + 0) * 4 + j] = w0;
                    wflat[(2 * tid + 1) * 4 + j] = w1;
                    sw0 = __dp4a(w0, 0x01010101u, sw0);
                    sw1 = __dp4a(w1, 0x01010101u, sw1);
                }
                s_sw[2 * tid + 0] = 32 * (int) sw0 - 65536;
                s_sw[2 * tid + 1] = 32 * (int) sw1 - 65536;
                s_xd[tid] = __low2float(xb->ds);
            }
            __syncthreads();
            const unsigned* wflat = &s_wu[0][0];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int row = (ei - k) * n_ff + chunk * 32 + warp + rr * 16;
                if (row < 4096) {
                    const block_q6_u8_musa* wrow = sh_w + (size_t) row * 8;
                    float acc = 0.0f;
                    for (int gg = lane; gg < 128; gg += 32) {
                        const int bi = gg >> 4, g = gg & 15;
                        const block_q6_u8_musa* blk = wrow + bi;
                        const uint4 qw = *(const uint4*) (blk->qs + 16 * g);
                        const uint4 wu = *(const uint4*) (wflat + gg * 4);
                        unsigned dot = __dp4a(qw.x, wu.x, __dp4a(qw.y, wu.y, __dp4a(qw.z, wu.z, __dp4a(qw.w, wu.w, 0u))));
                        const unsigned sq = __dp4a(qw.x + qw.y + qw.z + qw.w, 0x01010101u, 0u);
                        const int sumi = ((int) dot - ((int) sq << 7) - s_sw[gg]) * (int) blk->scales[g];
                        acc += __half2float(blk->d) * s_xd[gg >> 1] * sumi;
                    }
                    const float sv = res_warp_sum(acc);
                    if (lane == 0) sh_out[row] = sv;
                }
            }
        }
        return;
    }
    const unsigned long long ptr = d.plan_ptr[ei];
    if (ptr == 0ull) return;
    if (tid < 128) {
        const block_q8_1_res* xb = xq + tid;
        const int* q = (const int*) xb->qs;
        unsigned sw = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned w = (unsigned) q[i] ^ 0x80808080u;
            s_wu[tid][i] = w;
            sw = __dp4a(w, 0x01010101u, sw);
        }
        s_xd[tid] = __low2float(xb->ds);
        s_sw[tid] = 61440 - 15 * (int) sw;
    }
    __syncthreads();

    const row_exp4_soa_m* blob = (const row_exp4_soa_m*) (gbase + (size_t) ptr);
    auto dot_row = [&](const row_exp4_soa_m* rx) {
        float acc = 0.0f;
#pragma nounroll
        for (int kk = lane; kk < 128; kk += 32) {
            const int kbx = kk >> 3;
            const uint4 wa = *(const uint4*) &s_wu[kk][0];
            const uint4 wb = *(const uint4*) &s_wu[kk][4];
            const uint4 qv = ((const uint4*) rx->qs)[kk];
            unsigned snw = 0u, sn4 = 0u;
            unsigned n0 = qv.x & 0x0F0F0F0Fu, n1 = (qv.x >> 4) & 0x0F0F0F0Fu;
            snw = __dp4a(n0, wa.x, __dp4a(n1, wa.y, snw)); sn4 += n0 + n1;
            n0 = qv.y & 0x0F0F0F0Fu; n1 = (qv.y >> 4) & 0x0F0F0F0Fu;
            snw = __dp4a(n0, wa.z, __dp4a(n1, wa.w, snw)); sn4 += n0 + n1;
            n0 = qv.z & 0x0F0F0F0Fu; n1 = (qv.z >> 4) & 0x0F0F0F0Fu;
            snw = __dp4a(n0, wb.x, __dp4a(n1, wb.y, snw)); sn4 += n0 + n1;
            n0 = qv.w & 0x0F0F0F0Fu; n1 = (qv.w >> 4) & 0x0F0F0F0Fu;
            snw = __dp4a(n0, wb.z, __dp4a(n1, wb.w, snw)); sn4 += n0 + n1;
            int sumi = 2 * (int) snw - 256 * (int) __dp4a(sn4, 0x01010101u, 0u) + s_sw[kk];
            sumi *= 1 + 2 * ((rx->scales[kk >> 1] >> ((kk & 1) * 4)) & 0x0F);
            acc += __half2float(rx->d[kbx]) * s_xd[kk] * sumi;
        }
        return res_warp_sum(acc);
    };

#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int lr = warp + rr * 16;
        const float s0 = dot_row(blob + (chunk * 32 + lr));
        if (lane == 0) sg[lr] = s0;
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int lr = warp + rr * 16;
        const float s1 = dot_row(blob + (n_ff + chunk * 32 + lr));
        if (lane == 0) su[lr] = s1;
    }
    __syncthreads();
    if (warp == 0) {
        const float g = fminf(sg[lane], limit);
        const float u = fminf(fmaxf(su[lane], -limit), limit);
        res_q8_1_store_warp((g / (1.0f + __expf(-g))) * u, hq + (size_t) ei * (n_ff / 32) + chunk, lane);
    }
}

// Fast MUSA mp_22 Q4_K (type 12) moe_gate_up + fused Q6_U8 sh_down for MTP draft block (blk.45).
// BS=512 sequential gate/up loops with #pragma nounroll + direct L1 hdr broadcast (2.05x: 395.5 -> 192.7 us, bit-exact).
static __device__ __forceinline__ float q4k_dot_row_musa(const block_q4_K_musa* __restrict__ row,
                                                         const unsigned* __restrict__ s_wu,
                                                         const float2* __restrict__ s_ds,
                                                         int lane) {
    const int bi_off = lane >> 3, q4_idx = lane & 7, j = q4_idx >> 1, hq_half = q4_idx & 1;
    const int is0 = 2 * j, is1 = 2 * j + 1, off4 = hq_half * 4;
    float acc = 0.0f;
#pragma nounroll
    for (int b_step = 0; b_step < 16; b_step += 4) {
        const int bi = b_step + bi_off;
        const int q8_base = bi * 8 + 2 * j;
        const uint4 x0 = *(const uint4*) (s_wu + q8_base * 8 + off4);
        const uint4 x1 = *(const uint4*) (s_wu + (q8_base + 1) * 8 + off4);
        const float2 ds0 = s_ds[q8_base], ds1 = s_ds[q8_base + 1];
        const block_q4_K_musa* blk = row + bi;
        const uint4 hdr = *(const uint4*) blk;
        const half2 dm = *(const half2*) &hdr.x;
        const float dd = __low2float(dm), dmin = __high2float(dm);
        const uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
        uint32_t sc0, mn0, sc1, mn1;
        if (j < 2) {
            sc0 = (s0 >> (is0 * 8)) & 63u; mn0 = (s1 >> (is0 * 8)) & 63u;
            sc1 = (s0 >> (is1 * 8)) & 63u; mn1 = (s1 >> (is1 * 8)) & 63u;
        } else {
            const int sh0 = (is0 - 4) * 8, sh1 = (is1 - 4) * 8;
            sc0 = ((s2 >> sh0) & 0xFu) | (((s0 >> (sh0 + 6)) & 3u) << 4);
            mn0 = ((s2 >> (sh0 + 4)) & 0xFu) | (((s1 >> (sh0 + 6)) & 3u) << 4);
            sc1 = ((s2 >> sh1) & 0xFu) | (((s0 >> (sh1 + 6)) & 3u) << 4);
            mn1 = ((s2 >> (sh1 + 4)) & 0xFu) | (((s1 >> (sh1 + 6)) & 3u) << 4);
        }
        const uint4 qw = *(const uint4*) (blk->qs + 16 * q4_idx);
        const unsigned lo0 = qw.x & 0x0F0F0F0Fu, hi0 = (qw.x >> 4) & 0x0F0F0F0Fu;
        const unsigned lo1 = qw.y & 0x0F0F0F0Fu, hi1 = (qw.y >> 4) & 0x0F0F0F0Fu;
        const unsigned lo2 = qw.z & 0x0F0F0F0Fu, hi2 = (qw.z >> 4) & 0x0F0F0F0Fu;
        const unsigned lo3 = qw.w & 0x0F0F0F0Fu, hi3 = (qw.w >> 4) & 0x0F0F0F0Fu;
        const unsigned slo = __dp4a(lo0 + lo1 + lo2 + lo3, 0x01010101u, 0u);
        const unsigned shi = __dp4a(hi0 + hi1 + hi2 + hi3, 0x01010101u, 0u);
        unsigned udot0 = __dp4a(lo0, x0.x, 0u);
        udot0 = __dp4a(lo1, x0.y, udot0); udot0 = __dp4a(lo2, x0.z, udot0); udot0 = __dp4a(lo3, x0.w, udot0);
        unsigned udot1 = __dp4a(hi0, x1.x, 0u);
        udot1 = __dp4a(hi1, x1.y, udot1); udot1 = __dp4a(hi2, x1.z, udot1); udot1 = __dp4a(hi3, x1.w, udot1);
        const float m0 = (hq_half == 0) ? (dmin * (float) mn0) : 0.0f;
        const float m1 = (hq_half == 0) ? (dmin * (float) mn1) : 0.0f;
        acc += dd * (float) sc0 * ds0.x * (float) ((int) udot0 - 128 * (int) slo) - m0 * ds0.y
             + dd * (float) sc1 * ds1.x * (float) ((int) udot1 - 128 * (int) shi) - m1 * ds1.y;
    }
    return res_warp_sum(acc);
}

__global__ void __launch_bounds__(512)
moe_gate_up_q4k_fused_sh_musa_kernel(const MoeDev d, int k, int n_ff, float limit,
                                     const block_q8_1_res* __restrict__ xq, block_q8_1_res* __restrict__ hq,
                                     const block_q6_u8_musa* __restrict__ sh_w,
                                     const block_q8_1_res* __restrict__ sh_xq,
                                     float* __restrict__ sh_out,
                                     const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
    const int ei = (int) blockIdx.y, chunk = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ unsigned s_wu[128 * 8];
    __shared__ float2 s_ds[128];
    __shared__ float sg[32], su[32];

    if (ei >= k) {
        if (sh_w != nullptr) {
            __shared__ int s_sw_sh[128];
            __shared__ float s_xd_sh[64];
            if (tid < 64) {
                const block_q8_1_res* xb = sh_xq + tid;
                const int* q = (const int*) xb->qs;
                unsigned sw0 = 0u, sw1 = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned w0 = (unsigned) q[j] ^ 0x80808080u;
                    const unsigned w1 = (unsigned) q[j + 4] ^ 0x80808080u;
                    s_wu[(2 * tid + 0) * 4 + j] = w0;
                    s_wu[(2 * tid + 1) * 4 + j] = w1;
                    sw0 = __dp4a(w0, 0x01010101u, sw0);
                    sw1 = __dp4a(w1, 0x01010101u, sw1);
                }
                s_sw_sh[2 * tid + 0] = 32 * (int) sw0 - 65536;
                s_sw_sh[2 * tid + 1] = 32 * (int) sw1 - 65536;
                s_xd_sh[tid] = __low2float(xb->ds);
            }
            __syncthreads();
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int row = (ei - k) * n_ff + chunk * 32 + warp + rr * 16;
                if (row < 4096) {
                    const block_q6_u8_musa* wrow = sh_w + (size_t) row * 8;
                    float acc = 0.0f;
                    for (int gg = lane; gg < 128; gg += 32) {
                        const int bi = gg >> 4, g = gg & 15;
                        const block_q6_u8_musa* blk = wrow + bi;
                        const uint4 qw = *(const uint4*) (blk->qs + 16 * g);
                        const unsigned* wu = s_wu + gg * 4;
                        unsigned dot = __dp4a(qw.x, wu[0], 0u);
                        dot = __dp4a(qw.y, wu[1], dot);
                        dot = __dp4a(qw.z, wu[2], dot);
                        dot = __dp4a(qw.w, wu[3], dot);
                        const unsigned sq = __dp4a(qw.x + qw.y + qw.z + qw.w, 0x01010101u, 0u);
                        const int sumi = ((int) dot - ((int) sq << 7) - s_sw_sh[gg]) * (int) blk->scales[g];
                        acc += __half2float(blk->d) * s_xd_sh[gg >> 1] * sumi;
                    }
                    const float sv = res_warp_sum(acc);
                    if (lane == 0) sh_out[row] = sv;
                }
            }
        }
        return;
    }
    const unsigned long long ptr = d.plan_ptr[ei];
    if (ptr == 0ull) return;
    if (tid < 128) {
        const block_q8_1_res* xb = xq + tid;
        const int* q = (const int*) xb->qs;
#pragma unroll
        for (int i = 0; i < 8; ++i) s_wu[tid * 8 + i] = (unsigned) q[i] ^ 0x80808080u;
        s_ds[tid] = make_float2(__low2float(xb->ds), __high2float(xb->ds));
    }
    __syncthreads();

    const block_q4_K_musa* blob = (const block_q4_K_musa*) (gbase + (size_t) ptr);
#pragma nounroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r_loc = warp + rr * 16;
        const float ag = q4k_dot_row_musa(blob + (size_t) (chunk * 32 + r_loc) * 16, s_wu, s_ds, lane);
        if (lane == 0) sg[r_loc] = ag;
    }
#pragma nounroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r_loc = warp + rr * 16;
        const float au = q4k_dot_row_musa(blob + (size_t) (n_ff + chunk * 32 + r_loc) * 16, s_wu, s_ds, lane);
        if (lane == 0) su[r_loc] = au;
    }
    __syncthreads();
    if (warp == 0) {
        const float g = fminf(sg[lane], limit);
        const float u = fminf(fmaxf(su[lane], -limit), limit);
        res_q8_1_store_warp((g / (1.0f + expf(-g))) * u, hq + (size_t) ei * (n_ff / 32) + chunk, lane);
    }
}

__global__ void __launch_bounds__(1024)
moe_gate_up_iq3s_fused_sh_musa_kernel(const MoeDev d, int k, int n_ff, float limit,
                                      const block_q8_1_res* __restrict__ xq, block_q8_1_res* __restrict__ hq,
                                      const block_q6_u8_musa* __restrict__ sh_w,
                                      const block_q8_1_res* __restrict__ sh_xq,
                                      float* __restrict__ sh_out,
                                      const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
    const int ei = (int) blockIdx.y, chunk = (int) blockIdx.x;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ uint32_t s_tab[512];
    __shared__ uint2 s_stab2[256];
    __shared__ unsigned s_wu[128 * 8];
    __shared__ float s_xd[128];
    __shared__ int s_sw[128];
    __shared__ float sg[32], su[32];

    if (ei >= k) {
        if (sh_w != nullptr) {
            const int row = (ei - k) * n_ff + chunk * 32 + warp;
            sh_down_q6u8_2048_body(sh_w, sh_xq, sh_out, row, tid, lane, s_wu, s_sw, s_xd);
        }
        return;
    }
    const unsigned long long ptr = d.plan_ptr[ei];
    if (ptr == 0ull) return;
    if (tid < 512) s_tab[tid] = iq3s_grid[tid];
    if (tid < 256) {
        const uint4 sf = m_hip_fast_signs((unsigned) tid);
        s_stab2[tid] = make_uint2((sf.x & 0x1F1F1F1Fu) ^ 0x10101010u,
                                  (sf.z & 0x1F1F1F1Fu) ^ 0x10101010u);
    }
    if (tid < 128) {
        const block_q8_1_res* xb = xq + tid;
        const int* q = (const int*) xb->qs;
        unsigned sw = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned w = (unsigned) q[i] ^ 0x80808080u;
            s_wu[tid * 8 + i] = w;
            sw = __dp4a(w, 0x01010101u, sw);
        }
        s_xd[tid] = __low2float(xb->ds);
        s_sw[tid] = (int) sw;
    }
    __syncthreads();

    const uint8_t* __restrict__ blob = gbase + (size_t) ptr;
    const size_t rb = 16u * sizeof(block_iq3_s);
    const int r = chunk * 32 + warp;
    const uint8_t* __restrict__ rg = blob + (size_t) r * rb;
    const uint8_t* __restrict__ ru = blob + (size_t) (n_ff + r) * rb;

    auto dot_row = [&](const uint8_t* __restrict__ row) -> float {
        float acc = 0.0f;
        for (int kk = lane; kk < 128; kk += 32) {
            const int kbx = kk >> 3, iqs = 2 * (kk & 7);
            const block_iq3_s* bq3 = (const block_iq3_s*) row + kbx;
            const uint32_t q0 = (uint32_t) m_get_int_b2(bq3->qs, iqs);
            const uint32_t q1 = (uint32_t) m_get_int_b2(bq3->qs, iqs + 1);
            const uint32_t qh = bq3->qh[iqs >> 1];
            const uint32_t sp = (uint32_t) m_get_int_b2(bq3->signs, iqs >> 1);
            const unsigned* wu = s_wu + kk * 8;
            unsigned sum_ab = 0u, sum_a4 = 0u;
#pragma unroll
            for (int l0 = 0; l0 < 8; l0 += 2) {
                const uint32_t qw = (l0 < 4) ? q0 : q1;
                const int sh = (l0 & 2) * 8;
                const uint32_t b0 = (qw >> sh) & 0xFFu;
                const uint32_t b1 = (qw >> (sh + 8)) & 0xFFu;
                const uint32_t g0 = s_tab[b0 | ((qh << (8 - l0)) & 0x100u)];
                const uint32_t g1 = s_tab[b1 | ((qh << (7 - l0)) & 0x100u)];
                const uint2 sgn = s_stab2[(sp >> (4 * l0)) & 0xFFu];
                const unsigned al = (g0 ^ sgn.x) + (sgn.x & 0x01010101u);
                const unsigned ah = (g1 ^ sgn.y) + (sgn.y & 0x01010101u);
                sum_ab = __dp4a(al, wu[l0], sum_ab);
                sum_ab = __dp4a(ah, wu[l0 + 1], sum_ab);
                sum_a4 += al + ah;
            }
            const unsigned sum_a = __dp4a(sum_a4, 0x01010101u, 0u);
            int sumi = (int) sum_ab - 128 * (int) sum_a - 16 * s_sw[kk] + 65536;
            sumi *= 1 + 2 * ((bq3->scales[iqs >> 2] >> ((iqs << 1) & 4)) & 0x0F);
            acc += __half2float(bq3->d) * s_xd[kk] * sumi;
        }
        return res_warp_sum(acc);
    };

    const float s0 = dot_row(rg);
    const float s1 = dot_row(ru);
    if (lane == 0) { sg[warp] = s0; su[warp] = s1; }
    __syncthreads();
    if (warp == 0) {
        const float g = fminf(sg[lane], limit);
        const float u = fminf(fmaxf(su[lane], -limit), limit);
        res_q8_1_store_warp((g / (1.0f + expf(-g))) * u, hq + (size_t) ei * (n_ff / 32) + chunk, lane);
    }
}


struct MusaFusedMvJob {
    const void* w;
    const void* xq;
    const float* xf;
    float* y;
    const float* bias;
    float alpha;
    int type;
    int n_in;
    int n_out;
};

struct MusaFusedMvBatch {
    int n_jobs;
    int bf16_wide;
    int blk_end[8];
    const int* skip;
    MusaFusedMvJob j[8];
};

__global__ void __launch_bounds__(256)
mv_q6u8_bf16_musa_kernel(const MusaFusedMvBatch b) {
    if (b.skip != nullptr && *b.skip) return;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int ji = 0;
    while (ji < b.n_jobs - 1 && bid >= b.blk_end[ji]) ++ji;
    const MusaFusedMvJob& J = b.j[ji];
    const int local_bid = bid - (ji > 0 ? b.blk_end[ji - 1] : 0);

    if (J.type == kTypeQ6_U8) {
        // WPB=8, KT_BLK=16, NR=2 (16 rows/block, 256 thr/block, 5.5 KB smem):
        // K <= 4096 executes in a single tile with ONE __syncthreads().
        constexpr int KT_BLK = 16;
        constexpr int KT_Q8 = KT_BLK * 8;
        constexpr int KT_G = KT_BLK * 16;
        __shared__ unsigned s_wu[KT_G][4];
        __shared__ int s_sw16[KT_G];
        __shared__ float s_xd[KT_Q8];

        const int r0 = (local_bid * 8 + warp) * 2;
        const int r1 = (r0 + 1 < J.n_out) ? r0 + 1 : r0;
        const int nb = J.n_in >> 8;
        const block_q6_u8_musa* __restrict__ wr0 =
            (const block_q6_u8_musa*) J.w + (size_t) (r0 < J.n_out ? r0 : 0) * nb;
        const block_q6_u8_musa* __restrict__ wr1 =
            (const block_q6_u8_musa*) J.w + (size_t) (r1 < J.n_out ? r1 : 0) * nb;
        float a0 = 0.0f, a1 = 0.0f;

        for (int b0 = 0; b0 < nb; b0 += KT_BLK) {
            const int b_lim = min(KT_BLK, nb - b0);
            const int q8_lim = b_lim * 8;
            if (tid < q8_lim) {
                const block_q8_1_res* xb = (const block_q8_1_res*) J.xq + (b0 * 8 + tid);
                const int* qp = (const int*) xb->qs;
                unsigned sw0 = 0u, sw1 = 0u;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const unsigned w0 = (unsigned) qp[t] ^ 0x80808080u;
                    const unsigned w1 = (unsigned) qp[t + 4] ^ 0x80808080u;
                    s_wu[2 * tid + 0][t] = w0;
                    s_wu[2 * tid + 1][t] = w1;
                    sw0 = __dp4a(w0, 0x01010101u, sw0);
                    sw1 = __dp4a(w1, 0x01010101u, sw1);
                }
                s_sw16[2 * tid + 0] = 32 * (int) sw0 - 65536;
                s_sw16[2 * tid + 1] = 32 * (int) sw1 - 65536;
                s_xd[tid] = __low2float(xb->ds);
            }
            __syncthreads();

            if (r0 < J.n_out) {
                const int ng_tile = b_lim * 16;
                for (int gg = lane; gg < ng_tile; gg += 32) {
                    const int bi = b0 + (gg >> 4);
                    const int g = gg & 15;
                    const unsigned u0 = s_wu[gg][0], u1 = s_wu[gg][1], u2 = s_wu[gg][2], u3 = s_wu[gg][3];
                    const int sw = s_sw16[gg];
                    const float xd = s_xd[gg >> 1];

                    const block_q6_u8_musa* bp0 = wr0 + bi;
                    const uint4 q0 = *(const uint4*) (bp0->qs + 16 * g);
                    const unsigned sq0 = __dp4a(q0.x + q0.y + q0.z + q0.w, 0x01010101u, 0u);
                    const float ds0 = __half2float(bp0->d) * (float) bp0->scales[g];
                    unsigned d0 = 0u;
                    d0 = __dp4a(q0.x, u0, d0);
                    d0 = __dp4a(q0.y, u1, d0);
                    d0 = __dp4a(q0.z, u2, d0);
                    d0 = __dp4a(q0.w, u3, d0);
                    a0 += ds0 * xd * (float) ((int) d0 - ((int) sq0 << 7) - sw);

                    const block_q6_u8_musa* bp1 = wr1 + bi;
                    const uint4 q1 = *(const uint4*) (bp1->qs + 16 * g);
                    const unsigned sq1 = __dp4a(q1.x + q1.y + q1.z + q1.w, 0x01010101u, 0u);
                    const float ds1 = __half2float(bp1->d) * (float) bp1->scales[g];
                    unsigned d1 = 0u;
                    d1 = __dp4a(q1.x, u0, d1);
                    d1 = __dp4a(q1.y, u1, d1);
                    d1 = __dp4a(q1.z, u2, d1);
                    d1 = __dp4a(q1.w, u3, d1);
                    a1 += ds1 * xd * (float) ((int) d1 - ((int) sq1 << 7) - sw);
                }
            }
            if (b0 + KT_BLK < nb) __syncthreads();
        }
        if (r0 < J.n_out) {
            a0 = res_warp_sum(a0);
            a1 = res_warp_sum(a1);
            if (lane == 0) {
                J.y[r0] = J.alpha * a0 + (J.bias ? J.bias[r0] : 0.0f);
                if (r0 + 1 < J.n_out) J.y[r0 + 1] = J.alpha * a1 + (J.bias ? J.bias[r0 + 1] : 0.0f);
            }
        }
        return;
    }

    // BF16 path (16B uint4 weight + 2x float4 activation loads)
    const float4* __restrict__ x4 = (const float4*) J.xf;
    const int n8 = J.n_in >> 3;
    if (b.bf16_wide) {
        // 2 rows/block (128 threads = 1 physical wave per row!)
        __shared__ float sp[2][4];
        const int r_in_blk = tid >> 7;
        const int t_in_row = tid & 127;
        const int row = local_bid * 2 + r_in_blk;
        float s0 = 0.0f, s1 = 0.0f;
        if (row < J.n_out) {
            const uint4* __restrict__ w8 = (const uint4*) ((const uint16_t*) J.w + (size_t) row * J.n_in);
            for (int i = t_in_row; i < n8; i += 128) {
                const uint4 v = w8[i];
                const float4 xa = x4[2 * i];
                const float4 xb = x4[2 * i + 1];
                s0 += __uint_as_float(v.x << 16) * xa.x + __uint_as_float(v.x & 0xffff0000u) * xa.y
                    + __uint_as_float(v.y << 16) * xa.z + __uint_as_float(v.y & 0xffff0000u) * xa.w;
                s1 += __uint_as_float(v.z << 16) * xb.x + __uint_as_float(v.z & 0xffff0000u) * xb.y
                    + __uint_as_float(v.w << 16) * xb.z + __uint_as_float(v.w & 0xffff0000u) * xb.w;
            }
        }
        const float sw = res_warp_sum(s0 + s1);
        if ((t_in_row & 31) == 0) sp[r_in_blk][t_in_row >> 5] = sw;
        __syncthreads();
        if (t_in_row == 0 && row < J.n_out) {
            const float tot = sp[r_in_blk][0] + sp[r_in_blk][1] + sp[r_in_blk][2] + sp[r_in_blk][3];
            J.y[row] = J.alpha * tot + (J.bias ? J.bias[row] : 0.0f);
        }
    } else {
        // 16 rows/block (2 rows/warp x 8 warps, reusing x4 loads across 2 rows!)
        const int r0 = (local_bid * 8 + warp) * 2;
        if (r0 >= J.n_out) return;
        const int r1 = (r0 + 1 < J.n_out) ? r0 + 1 : r0;
        const uint4* __restrict__ w0 = (const uint4*) ((const uint16_t*) J.w + (size_t) r0 * J.n_in);
        const uint4* __restrict__ w1 = (const uint4*) ((const uint16_t*) J.w + (size_t) r1 * J.n_in);
        float a0 = 0.0f, a1 = 0.0f;
        for (int i = lane; i < n8; i += 32) {
            const float4 xa = x4[2 * i];
            const float4 xb = x4[2 * i + 1];
            const uint4 v0 = w0[i];
            const uint4 v1 = w1[i];
            a0 += __uint_as_float(v0.x << 16) * xa.x + __uint_as_float(v0.x & 0xffff0000u) * xa.y
                + __uint_as_float(v0.y << 16) * xa.z + __uint_as_float(v0.y & 0xffff0000u) * xa.w
                + __uint_as_float(v0.z << 16) * xb.x + __uint_as_float(v0.z & 0xffff0000u) * xb.y
                + __uint_as_float(v0.w << 16) * xb.z + __uint_as_float(v0.w & 0xffff0000u) * xb.w;
            a1 += __uint_as_float(v1.x << 16) * xa.x + __uint_as_float(v1.x & 0xffff0000u) * xa.y
                + __uint_as_float(v1.y << 16) * xa.z + __uint_as_float(v1.y & 0xffff0000u) * xa.w
                + __uint_as_float(v1.z << 16) * xb.x + __uint_as_float(v1.z & 0xffff0000u) * xb.y
                + __uint_as_float(v1.w << 16) * xb.z + __uint_as_float(v1.w & 0xffff0000u) * xb.w;
        }
        a0 = res_warp_sum(a0);
        a1 = res_warp_sum(a1);
        if (lane == 0) {
            J.y[r0] = J.alpha * a0 + (J.bias ? J.bias[r0] : 0.0f);
            if (r0 + 1 < J.n_out) J.y[r0 + 1] = J.alpha * a1 + (J.bias ? J.bias[r0 + 1] : 0.0f);
        }
    }
}

// Direct-pointer 512-thread Q6_U8 GEMV templated on (KSP, KT_BLK, NR):
// - K>=16384 (dsa_out): KSP=4, KT_BLK=32, NR=1 (1 physical wave/row, 534 GB/s, 1.074x)
// - K>=8192 (kda_out, dense_down): KSP=2, KT_BLK=32, NR=1 (1 smem tile for K=8192, 497-559 GB/s)
// - K==4096, large N (head_mv): KSP=2, KT_BLK=16, NR=2 (649 GB/s)
template <int KSP, int KT_BLK, int NR>
__global__ void __launch_bounds__(512)
mv_q6u8_single_kt_512_kernel(const block_q6_u8_musa* __restrict__ w,
                             const block_q8_1_res* __restrict__ xq,
                             float* __restrict__ y,
                             const float* __restrict__ bias,
                             float alpha, int n_out, int n_in,
                             const int* __restrict__ skip) {
    if (skip != nullptr && *skip) return;
    constexpr int RGRP = 16 / KSP;
    __shared__ __align__(16) unsigned s_wu[KT_BLK * 16][4];
    __shared__ int s_sw16[KT_BLK * 16];
    __shared__ float s_xd[KT_BLK * 8];
    __shared__ float s_part[RGRP * NR][KSP];

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int lr = warp / KSP, ks = warp % KSP;
    const int r0 = ((int) blockIdx.x * RGRP + lr) * NR;
    const int nb = n_in >> 8;
    float acc[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += KT_BLK) {
        const int b_lim = min(KT_BLK, nb - b0);
        const int q8_lim = b_lim * 8;
        if (tid < q8_lim) {
            const block_q8_1_res* xb = xq + (b0 * 8 + tid);
            const int* qp = (const int*) xb->qs;
            unsigned sw0 = 0u, sw1 = 0u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned w0 = (unsigned) qp[t] ^ 0x80808080u;
                const unsigned w1 = (unsigned) qp[t + 4] ^ 0x80808080u;
                s_wu[2 * tid + 0][t] = w0;
                s_wu[2 * tid + 1][t] = w1;
                sw0 = __dp4a(w0, 0x01010101u, sw0);
                sw1 = __dp4a(w1, 0x01010101u, sw1);
            }
            s_sw16[2 * tid + 0] = 32 * (int) sw0 - 65536;
            s_sw16[2 * tid + 1] = 32 * (int) sw1 - 65536;
            s_xd[tid] = __low2float(xb->ds);
        }
        __syncthreads();

        if (r0 < n_out) {
            const int ng_tile = b_lim * 16;
            const int g_per = ng_tile / KSP;
            const int g_beg = ks * g_per;
            const int g_end = (ks + 1 == KSP) ? ng_tile : (g_beg + g_per);
            for (int gg = g_beg + lane; gg < g_end; gg += 32) {
                const int bi = gg >> 4, g = gg & 15;
                const uint4 wu = *(const uint4*) s_wu[gg];
                const int sw = s_sw16[gg];
                const float xd = s_xd[gg >> 1];
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const int rr = (r0 + r < n_out) ? (r0 + r) : r0;
                    const block_q6_u8_musa* bp = w + (size_t) rr * nb + b0 + bi;
                    const uint4 q0 = *(const uint4*) (bp->qs + 16 * g);
                    const unsigned sq0 = __dp4a(q0.x + q0.y + q0.z + q0.w, 0x01010101u, 0u);
                    const float ds0 = __half2float(bp->d) * (float) bp->scales[g];
                    unsigned d0 = __dp4a(q0.x, wu.x, __dp4a(q0.y, wu.y, __dp4a(q0.z, wu.z, __dp4a(q0.w, wu.w, 0u))));
                    acc[r] += ds0 * xd * (float) ((int) d0 - ((int) sq0 << 7) - sw);
                }
            }
        }
        if (b0 + KT_BLK < nb) __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        acc[r] = res_warp_sum(acc[r]);
        if (lane == 0) s_part[lr * NR + r][ks] = acc[r];
    }
    __syncthreads();
    if (tid < RGRP * NR) {
        const int out_r = (int) blockIdx.x * (RGRP * NR) + tid;
        if (out_r < n_out) {
            float tot = 0.0f;
#pragma unroll
            for (int k = 0; k < KSP; ++k) tot += s_part[tid][k];
            y[out_r] = alpha * tot + (bias ? bias[out_r] : 0.0f);
        }
    }
}

template<int NJ>
__global__ void __launch_bounds__(512)
mv_q6u8_nway_ksp2_512_kernel(const block_q6_u8_musa* __restrict__ w0, float* __restrict__ y0, int n0,
                             const block_q6_u8_musa* __restrict__ w1, float* __restrict__ y1, int n1,
                             const block_q6_u8_musa* __restrict__ w2, float* __restrict__ y2, int n2,
                             const block_q8_1_res* __restrict__ xq, int n_in, float alpha,
                             const int* __restrict__ skip) {
    if (skip != nullptr && *skip) return;
    constexpr int KT_BLK = 16;
    __shared__ unsigned s_wu[KT_BLK * 16][4];
    __shared__ int s_sw16[KT_BLK * 16];
    __shared__ float s_xd[KT_BLK * 8];
    __shared__ float s_part[8][2];

    const int bid = (int) blockIdx.x, tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int b0_end = (n0 + 7) >> 3;
    const int b1_end = b0_end + ((n1 + 7) >> 3);
    const block_q6_u8_musa* __restrict__ w;
    float* __restrict__ y;
    int n_out, lb;
    if (bid < b0_end) {
        w = w0; y = y0; n_out = n0; lb = bid;
    } else if (NJ == 2 || bid < b1_end) {
        w = w1; y = y1; n_out = n1; lb = bid - b0_end;
    } else {
        w = w2; y = y2; n_out = n2; lb = bid - b1_end;
    }

    const int lr = warp >> 1, ks = warp & 1;
    const int row = lb * 8 + lr;
    const int nb = n_in >> 8;
    float acc = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += KT_BLK) {
        const int b_lim = min(KT_BLK, nb - b0);
        const int q8_lim = b_lim * 8;
        if (tid < q8_lim) {
            const block_q8_1_res* xb = xq + (b0 * 8 + tid);
            const int* qp = (const int*) xb->qs;
            unsigned sw0 = 0u, sw1 = 0u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned u0 = (unsigned) qp[t] ^ 0x80808080u;
                const unsigned u1 = (unsigned) qp[t + 4] ^ 0x80808080u;
                s_wu[2 * tid + 0][t] = u0;
                s_wu[2 * tid + 1][t] = u1;
                sw0 = __dp4a(u0, 0x01010101u, sw0);
                sw1 = __dp4a(u1, 0x01010101u, sw1);
            }
            s_sw16[2 * tid + 0] = 32 * (int) sw0 - 65536;
            s_sw16[2 * tid + 1] = 32 * (int) sw1 - 65536;
            s_xd[tid] = __low2float(xb->ds);
        }
        __syncthreads();

        if (row < n_out) {
            const block_q6_u8_musa* __restrict__ wr = w + (size_t) row * nb + b0;
            const int ng_tile = b_lim * 16;
            for (int gg = ks * 32 + lane; gg < ng_tile; gg += 64) {
                const int bi = gg >> 4, g = gg & 15;
                const unsigned u0 = s_wu[gg][0], u1 = s_wu[gg][1], u2 = s_wu[gg][2], u3 = s_wu[gg][3];
                const int sw = s_sw16[gg];
                const float xd = s_xd[gg >> 1];
                const block_q6_u8_musa* bp = wr + bi;
                const uint4 q0 = *(const uint4*) (bp->qs + 16 * g);
                const unsigned sq0 = __dp4a(q0.x + q0.y + q0.z + q0.w, 0x01010101u, 0u);
                const float ds0 = __half2float(bp->d) * (float) bp->scales[g];
                unsigned d0 = __dp4a(q0.x, u0, 0u);
                d0 = __dp4a(q0.y, u1, d0);
                d0 = __dp4a(q0.z, u2, d0);
                d0 = __dp4a(q0.w, u3, d0);
                acc += ds0 * xd * (float) ((int) d0 - ((int) sq0 << 7) - sw);
            }
        }
        if (b0 + KT_BLK < nb) __syncthreads();
    }
    acc = res_warp_sum(acc);
    if (lane == 0) s_part[lr][ks] = acc;
    __syncthreads();
    if (tid < 8) {
        const int out_r = lb * 8 + tid;
        if (out_r < n_out) y[out_r] = alpha * (s_part[tid][0] + s_part[tid][1]);
    }
}

// Direct-pointer 1-launch 2-way Q6_U8 + 1-way wide BF16 (router_shexp: 39.1 us / 543 GB/s, zero struct array).
__global__ void __launch_bounds__(256)
mv_q6u8_2way_bf16_256_kernel(const block_q6_u8_musa* __restrict__ wg, float* __restrict__ yg, int ng,
                             const block_q6_u8_musa* __restrict__ wu, float* __restrict__ yu, int nu,
                             const block_q8_1_res* __restrict__ xq, float alpha_q,
                             const uint16_t* __restrict__ wr_bf, float* __restrict__ yr, int nr,
                             const float4* __restrict__ xf4, float alpha_b, int n_in,
                             const int* __restrict__ skip) {
    if (skip != nullptr && *skip) return;
    const int bid = (int) blockIdx.x, tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bg = (ng + 15) >> 4, bu = bg + ((nu + 15) >> 4);
    if (bid < bu) {
        const block_q6_u8_musa* __restrict__ w = (bid < bg) ? wg : wu;
        float* __restrict__ y = (bid < bg) ? yg : yu;
        const int n_out = (bid < bg) ? ng : nu;
        const int lb = (bid < bg) ? bid : (bid - bg);
        constexpr int KT_BLK = 16;
        __shared__ unsigned s_wu[KT_BLK * 16][4];
        __shared__ int s_sw16[KT_BLK * 16];
        __shared__ float s_xd[KT_BLK * 8];
        const int r0 = (lb * 8 + warp) * 2;
        const int r1 = (r0 + 1 < n_out) ? r0 + 1 : r0;
        const int nb = n_in >> 8;
        const int q8_lim = nb * 8;
        if (tid < q8_lim) {
            const block_q8_1_res* xb = xq + tid;
            const int* qp = (const int*) xb->qs;
            unsigned sw0 = 0u, sw1 = 0u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned u0 = (unsigned) qp[t] ^ 0x80808080u;
                const unsigned u1 = (unsigned) qp[t + 4] ^ 0x80808080u;
                s_wu[2 * tid + 0][t] = u0;
                s_wu[2 * tid + 1][t] = u1;
                sw0 = __dp4a(u0, 0x01010101u, sw0);
                sw1 = __dp4a(u1, 0x01010101u, sw1);
            }
            s_sw16[2 * tid + 0] = 32 * (int) sw0 - 65536;
            s_sw16[2 * tid + 1] = 32 * (int) sw1 - 65536;
            s_xd[tid] = __low2float(xb->ds);
        }
        __syncthreads();
        if (r0 < n_out) {
            const block_q6_u8_musa* wr0 = w + (size_t) r0 * nb;
            const block_q6_u8_musa* wr1 = w + (size_t) r1 * nb;
            float a0 = 0.0f, a1 = 0.0f;
            const int ng_tile = nb * 16;
            for (int gg = lane; gg < ng_tile; gg += 32) {
                const int bi = gg >> 4, g = gg & 15;
                const unsigned u0 = s_wu[gg][0], u1 = s_wu[gg][1], u2 = s_wu[gg][2], u3 = s_wu[gg][3];
                const int sw = s_sw16[gg];
                const float xd = s_xd[gg >> 1];
                const block_q6_u8_musa* bp0 = wr0 + bi;
                const uint4 q0 = *(const uint4*) (bp0->qs + 16 * g);
                const unsigned sq0 = __dp4a(q0.x + q0.y + q0.z + q0.w, 0x01010101u, 0u);
                unsigned d0 = __dp4a(q0.x, u0, 0u);
                d0 = __dp4a(q0.y, u1, d0); d0 = __dp4a(q0.z, u2, d0); d0 = __dp4a(q0.w, u3, d0);
                a0 += __half2float(bp0->d) * (float) bp0->scales[g] * xd * (float) ((int) d0 - ((int) sq0 << 7) - sw);
                const block_q6_u8_musa* bp1 = wr1 + bi;
                const uint4 q1 = *(const uint4*) (bp1->qs + 16 * g);
                const unsigned sq1 = __dp4a(q1.x + q1.y + q1.z + q1.w, 0x01010101u, 0u);
                unsigned d1 = __dp4a(q1.x, u0, 0u);
                d1 = __dp4a(q1.y, u1, d1); d1 = __dp4a(q1.z, u2, d1); d1 = __dp4a(q1.w, u3, d1);
                a1 += __half2float(bp1->d) * (float) bp1->scales[g] * xd * (float) ((int) d1 - ((int) sq1 << 7) - sw);
            }
            a0 = res_warp_sum(a0);
            a1 = res_warp_sum(a1);
            if (lane == 0) {
                y[r0] = alpha_q * a0;
                if (r0 + 1 < n_out) y[r0 + 1] = alpha_q * a1;
            }
        }
        return;
    }
    const int lb = bid - bu;
    __shared__ float sp[2][4];
    const int r_in_blk = tid >> 7, t_in_row = tid & 127, row = lb * 2 + r_in_blk;
    const int n8 = n_in >> 3;
    float s0 = 0.0f, s1 = 0.0f;
    if (row < nr) {
        const uint4* w8 = (const uint4*) (wr_bf + (size_t) row * n_in);
        for (int i = t_in_row; i < n8; i += 128) {
            const uint4 v = w8[i];
            const float4 xa = xf4[2 * i], xb = xf4[2 * i + 1];
            s0 += __uint_as_float(v.x << 16) * xa.x + __uint_as_float(v.x & 0xffff0000u) * xa.y
                + __uint_as_float(v.y << 16) * xa.z + __uint_as_float(v.y & 0xffff0000u) * xa.w;
            s1 += __uint_as_float(v.z << 16) * xb.x + __uint_as_float(v.z & 0xffff0000u) * xb.y
                + __uint_as_float(v.w << 16) * xb.z + __uint_as_float(v.w & 0xffff0000u) * xb.w;
        }
    }
    const float sw = res_warp_sum(s0 + s1);
    if ((t_in_row & 31) == 0) sp[r_in_blk][t_in_row >> 5] = sw;
    __syncthreads();
    if (t_in_row == 0 && row < nr) {
        yr[row] = alpha_b * (sp[r_in_blk][0] + sp[r_in_blk][1] + sp[r_in_blk][2] + sp[r_in_blk][3]);
    }
}

// Direct-pointer 1-launch 1-way Q6_U8 + 1-way narrow BF16 (dsa_q: q_b 16384x1536 + idx_q_b 4096x1536).
// Wave 14: 1-launch fused direct-ptr kda_proj (3 Q6_U8 KSP2 NR1 + 3 BF16 4-row/blk, K=4096, 613.5 GB/s, 1.041x).
__global__ void __launch_bounds__(512)
mv_q6u8_3way_bf16_3way_ksp2_512_kernel(const block_q6_u8_musa* __restrict__ w0, float* __restrict__ y0, int n0,
                                       const block_q6_u8_musa* __restrict__ w1, float* __restrict__ y1, int n1,
                                       const block_q6_u8_musa* __restrict__ w2, float* __restrict__ y2, int n2,
                                       const block_q8_1_res* __restrict__ xq, float alpha_q,
                                       const uint16_t* __restrict__ b0, float* __restrict__ yb0, int nb0, float ab0,
                                       const uint16_t* __restrict__ b1, float* __restrict__ yb1, int nb1, float ab1,
                                       const uint16_t* __restrict__ b2, float* __restrict__ yb2, int nb2, float ab2,
                                       const float4* __restrict__ xf4, int n_in, const int* __restrict__ skip) {
    if (skip != nullptr && *skip) return;
    const int g0 = (n0 + 7) >> 3, g1 = (n1 + 7) >> 3, g2 = (n2 + 7) >> 3;
    const int bid = (int) blockIdx.x, tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (bid < g0 + g1 + g2) {
        const block_q6_u8_musa* w; float* y; int n_out, lb;
        if (bid < g0) { w = w0; y = y0; n_out = n0; lb = bid; }
        else if (bid < g0 + g1) { w = w1; y = y1; n_out = n1; lb = bid - g0; }
        else { w = w2; y = y2; n_out = n2; lb = bid - g0 - g1; }
        __shared__ __align__(16) unsigned s_wu[256][4];
        __shared__ int s_sw16[256];
        __shared__ float s_xd[128];
        __shared__ float s_red[16];
        const int nb = n_in >> 8;
        if (tid < nb * 8) {
            const block_q8_1_res* xb = xq + tid;
            const int* qp = (const int*) xb->qs;
            unsigned sw0 = 0u, sw1 = 0u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned u0 = (unsigned) qp[t] ^ 0x80808080u;
                const unsigned u1 = (unsigned) qp[t + 4] ^ 0x80808080u;
                s_wu[2 * tid + 0][t] = u0;
                s_wu[2 * tid + 1][t] = u1;
                sw0 = __dp4a(u0, 0x01010101u, sw0);
                sw1 = __dp4a(u1, 0x01010101u, sw1);
            }
            s_sw16[2 * tid + 0] = 32 * (int) sw0 - 65536;
            s_sw16[2 * tid + 1] = 32 * (int) sw1 - 65536;
            s_xd[tid] = __low2float(xb->ds);
        }
        __syncthreads();
        const int r = lb * 8 + (warp >> 1);
        const int kp = warp & 1;
        float acc = 0.0f;
        if (r < n_out) {
            const block_q6_u8_musa* wr = w + (size_t) r * nb;
            const int ng = nb * 16;
            const int g_half = ng >> 1;
            const int g_beg = kp * g_half;
            const int g_end = kp ? ng : g_half;
            for (int gg = g_beg + lane; gg < g_end; gg += 32) {
                const int bi = gg >> 4, g = gg & 15;
                const uint4 wu = *(const uint4*) s_wu[gg];
                const int sw = s_sw16[gg];
                const float xd = s_xd[gg >> 1];
                const block_q6_u8_musa* bp = wr + bi;
                const uint4 q = *(const uint4*) (bp->qs + 16 * g);
                const unsigned sq = __dp4a(q.x + q.y + q.z + q.w, 0x01010101u, 0u);
                unsigned dp = __dp4a(q.x, wu.x, __dp4a(q.y, wu.y, __dp4a(q.z, wu.z, __dp4a(q.w, wu.w, 0u))));
                acc += __half2float(bp->d) * (float) bp->scales[g] * xd * (float) ((int) dp - ((int) sq << 7) - sw);
            }
            acc = res_warp_sum(acc);
        }
        if (lane == 0) s_red[warp] = acc;
        __syncthreads();
        if (kp == 0 && lane == 0 && r < n_out) y[r] = alpha_q * (s_red[warp] + s_red[warp + 1]);
        return;
    }
    const int bb = bid - (g0 + g1 + g2);
    const int bg0 = (nb0 + 3) >> 2, bg1 = (nb1 + 3) >> 2;
    const uint16_t* wb; float* yb; int nb_out, lb; float ab;
    if (bb < bg0) { wb = b0; yb = yb0; nb_out = nb0; lb = bb; ab = ab0; }
    else if (bb < bg0 + bg1) { wb = b1; yb = yb1; nb_out = nb1; lb = bb - bg0; ab = ab1; }
    else { wb = b2; yb = yb2; nb_out = nb2; lb = bb - bg0 - bg1; ab = ab2; }
    const int gr = tid >> 7, gl = tid & 127, r = lb * 4 + gr;
    float acc = 0.0f;
    if (r < nb_out) {
        const uint4* w4 = (const uint4*) (wb + (size_t) r * n_in);
        const int n8 = n_in >> 3;
        for (int i = gl; i < n8; i += 128) {
            const uint4 v = w4[i];
            const float4 xa = xf4[2 * i], xb = xf4[2 * i + 1];
            acc += __uint_as_float(v.x << 16) * xa.x + __uint_as_float(v.x & 0xffff0000u) * xa.y
                 + __uint_as_float(v.y << 16) * xa.z + __uint_as_float(v.y & 0xffff0000u) * xa.w
                 + __uint_as_float(v.z << 16) * xb.x + __uint_as_float(v.z & 0xffff0000u) * xb.y
                 + __uint_as_float(v.w << 16) * xb.z + __uint_as_float(v.w & 0xffff0000u) * xb.w;
        }
        acc = res_warp_sum(acc);
    }
    __shared__ float s_b[16];
    if (lane == 0) s_b[warp] = acc;
    __syncthreads();
    if (gl == 0 && r < nb_out) {
        const int w0 = gr * 4;
        yb[r] = ab * (s_b[w0] + s_b[w0 + 1] + s_b[w0 + 2] + s_b[w0 + 3]);
    }
}

// Wave 14: 512-thr NR=1 smem-x direct-ptr 1-launch dsa_q (K<=2048, 532.9 GB/s, 1.097x).
__global__ void __launch_bounds__(512)
mv_q6u8_1way_bf16_512_kernel(const block_q6_u8_musa* __restrict__ wq, float* __restrict__ yq, int nq,
                             const block_q8_1_res* __restrict__ xq, float alpha_q,
                             const uint16_t* __restrict__ wb, float* __restrict__ yb, int nb_out,
                             const float4* __restrict__ xf4, float alpha_b, int n_in,
                             const int* __restrict__ skip) {
    if (skip != nullptr && *skip) return;
    const int bid = (int) blockIdx.x, tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bq = (nq + 15) >> 4;
    if (bid < bq) {
        __shared__ unsigned s_wu[128][4];
        __shared__ int s_sw16[128];
        __shared__ float s_xd[64];
        const int nb = n_in >> 8;
        if (tid < nb * 8) {
            const block_q8_1_res* xb = xq + tid;
            const int* qp = (const int*) xb->qs;
            unsigned sw0 = 0u, sw1 = 0u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned u0 = (unsigned) qp[t] ^ 0x80808080u;
                const unsigned u1 = (unsigned) qp[t + 4] ^ 0x80808080u;
                s_wu[2 * tid + 0][t] = u0;
                s_wu[2 * tid + 1][t] = u1;
                sw0 = __dp4a(u0, 0x01010101u, sw0);
                sw1 = __dp4a(u1, 0x01010101u, sw1);
            }
            s_sw16[2 * tid + 0] = 32 * (int) sw0 - 65536;
            s_sw16[2 * tid + 1] = 32 * (int) sw1 - 65536;
            s_xd[tid] = __low2float(xb->ds);
        }
        __syncthreads();
        const int r = bid * 16 + warp;
        if (r >= nq) return;
        const block_q6_u8_musa* wr = wq + (size_t) r * nb;
        float acc = 0.0f;
        const int ng = nb * 16;
        for (int gg = lane; gg < ng; gg += 32) {
            const int bi = gg >> 4, g = gg & 15;
            const unsigned u0 = s_wu[gg][0], u1 = s_wu[gg][1], u2 = s_wu[gg][2], u3 = s_wu[gg][3];
            const int sw = s_sw16[gg];
            const float xd = s_xd[gg >> 1];
            const block_q6_u8_musa* bp = wr + bi;
            const uint4 q = *(const uint4*) (bp->qs + 16 * g);
            const unsigned sq = __dp4a(q.x + q.y + q.z + q.w, 0x01010101u, 0u);
            unsigned dp = __dp4a(q.x, u0, 0u);
            dp = __dp4a(q.y, u1, dp); dp = __dp4a(q.z, u2, dp); dp = __dp4a(q.w, u3, dp);
            acc += __half2float(bp->d) * (float) bp->scales[g] * xd * (float) ((int) dp - ((int) sq << 7) - sw);
        }
        acc = res_warp_sum(acc);
        if (lane == 0) yq[r] = alpha_q * acc;
        return;
    }
    __shared__ __align__(16) float4 sx[512];
    const int n4 = n_in >> 2;
    if (tid < n4) sx[tid] = xf4[tid];
    __syncthreads();
    const int lb = bid - bq;
    const int r = lb * 16 + warp;
    if (r >= nb_out) return;
    const uint4* w4 = (const uint4*) (wb + (size_t) r * n_in);
    const int n8 = n_in >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 v = w4[i];
        const float4 xa = sx[2 * i], xb = sx[2 * i + 1];
        acc += __uint_as_float(v.x << 16) * xa.x + __uint_as_float(v.x & 0xffff0000u) * xa.y
             + __uint_as_float(v.y << 16) * xa.z + __uint_as_float(v.y & 0xffff0000u) * xa.w
             + __uint_as_float(v.z << 16) * xb.x + __uint_as_float(v.z & 0xffff0000u) * xb.y
             + __uint_as_float(v.w << 16) * xb.z + __uint_as_float(v.w & 0xffff0000u) * xb.w;
    }
    acc = res_warp_sum(acc);
    if (lane == 0) yb[r] = alpha_b * acc;
}

__global__ void __launch_bounds__(256)
mv_q6u8_1way_bf16_256_kernel(const block_q6_u8_musa* __restrict__ wq, float* __restrict__ yq, int nq,
                             const block_q8_1_res* __restrict__ xq, float alpha_q,
                             const uint16_t* __restrict__ wb, float* __restrict__ yb, int nb_out,
                             const float4* __restrict__ xf4, float alpha_b, int n_in,
                             const int* __restrict__ skip) {
    if (skip != nullptr && *skip) return;
    const int bid = (int) blockIdx.x, tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bq = (nq + 15) >> 4;
    if (bid < bq) {
        constexpr int KT_BLK = 16;
        __shared__ unsigned s_wu[KT_BLK * 16][4];
        __shared__ int s_sw16[KT_BLK * 16];
        __shared__ float s_xd[KT_BLK * 8];
        const int r0 = (bid * 8 + warp) * 2;
        const int r1 = (r0 + 1 < nq) ? r0 + 1 : r0;
        const int nb = n_in >> 8;
        const int q8_lim = nb * 8;
        if (tid < q8_lim) {
            const block_q8_1_res* xb = xq + tid;
            const int* qp = (const int*) xb->qs;
            unsigned sw0 = 0u, sw1 = 0u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned u0 = (unsigned) qp[t] ^ 0x80808080u;
                const unsigned u1 = (unsigned) qp[t + 4] ^ 0x80808080u;
                s_wu[2 * tid + 0][t] = u0;
                s_wu[2 * tid + 1][t] = u1;
                sw0 = __dp4a(u0, 0x01010101u, sw0);
                sw1 = __dp4a(u1, 0x01010101u, sw1);
            }
            s_sw16[2 * tid + 0] = 32 * (int) sw0 - 65536;
            s_sw16[2 * tid + 1] = 32 * (int) sw1 - 65536;
            s_xd[tid] = __low2float(xb->ds);
        }
        __syncthreads();
        if (r0 < nq) {
            const block_q6_u8_musa* wr0 = wq + (size_t) r0 * nb;
            const block_q6_u8_musa* wr1 = wq + (size_t) r1 * nb;
            float a0 = 0.0f, a1 = 0.0f;
            const int ng_tile = nb * 16;
            for (int gg = lane; gg < ng_tile; gg += 32) {
                const int bi = gg >> 4, g = gg & 15;
                const unsigned u0 = s_wu[gg][0], u1 = s_wu[gg][1], u2 = s_wu[gg][2], u3 = s_wu[gg][3];
                const int sw = s_sw16[gg];
                const float xd = s_xd[gg >> 1];
                const block_q6_u8_musa* bp0 = wr0 + bi;
                const uint4 q0 = *(const uint4*) (bp0->qs + 16 * g);
                const unsigned sq0 = __dp4a(q0.x + q0.y + q0.z + q0.w, 0x01010101u, 0u);
                unsigned d0 = __dp4a(q0.x, u0, 0u);
                d0 = __dp4a(q0.y, u1, d0); d0 = __dp4a(q0.z, u2, d0); d0 = __dp4a(q0.w, u3, d0);
                a0 += __half2float(bp0->d) * (float) bp0->scales[g] * xd * (float) ((int) d0 - ((int) sq0 << 7) - sw);
                const block_q6_u8_musa* bp1 = wr1 + bi;
                const uint4 q1 = *(const uint4*) (bp1->qs + 16 * g);
                const unsigned sq1 = __dp4a(q1.x + q1.y + q1.z + q1.w, 0x01010101u, 0u);
                unsigned d1 = __dp4a(q1.x, u0, 0u);
                d1 = __dp4a(q1.y, u1, d1); d1 = __dp4a(q1.z, u2, d1); d1 = __dp4a(q1.w, u3, d1);
                a1 += __half2float(bp1->d) * (float) bp1->scales[g] * xd * (float) ((int) d1 - ((int) sq1 << 7) - sw);
            }
            a0 = res_warp_sum(a0);
            a1 = res_warp_sum(a1);
            if (lane == 0) {
                yq[r0] = alpha_q * a0;
                if (r0 + 1 < nq) yq[r0 + 1] = alpha_q * a1;
            }
        }
        return;
    }
    const int lb = bid - bq;
    const int r0 = (lb * 8 + warp) * 2;
    if (r0 >= nb_out) return;
    const int r1 = (r0 + 1 < nb_out) ? r0 + 1 : r0;
    const int n8 = n_in >> 3;
    const uint4* w0 = (const uint4*) (wb + (size_t) r0 * n_in);
    const uint4* w1 = (const uint4*) (wb + (size_t) r1 * n_in);
    float a0 = 0.0f, a1 = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const float4 xa = xf4[2 * i], xb = xf4[2 * i + 1];
        const uint4 v0 = w0[i], v1 = w1[i];
        a0 += __uint_as_float(v0.x << 16) * xa.x + __uint_as_float(v0.x & 0xffff0000u) * xa.y
            + __uint_as_float(v0.y << 16) * xa.z + __uint_as_float(v0.y & 0xffff0000u) * xa.w
            + __uint_as_float(v0.z << 16) * xb.x + __uint_as_float(v0.z & 0xffff0000u) * xb.y
            + __uint_as_float(v0.w << 16) * xb.z + __uint_as_float(v0.w & 0xffff0000u) * xb.w;
        a1 += __uint_as_float(v1.x << 16) * xa.x + __uint_as_float(v1.x & 0xffff0000u) * xa.y
            + __uint_as_float(v1.y << 16) * xa.z + __uint_as_float(v1.y & 0xffff0000u) * xa.w
            + __uint_as_float(v1.z << 16) * xb.x + __uint_as_float(v1.z & 0xffff0000u) * xb.y
            + __uint_as_float(v1.w << 16) * xb.z + __uint_as_float(v1.w & 0xffff0000u) * xb.w;
    }
    a0 = res_warp_sum(a0);
    a1 = res_warp_sum(a1);
    if (lane == 0) {
        yb[r0] = alpha_b * a0;
        if (r0 + 1 < nb_out) yb[r0 + 1] = alpha_b * a1;
    }
}

// Direct-pointer 3-way wide BF16 (kda_proj f_a/g_a/beta = 320 rows, 13.7 us, zero struct array).
__global__ void __launch_bounds__(256)
mv_bf16_3way_wide_256_kernel(const uint16_t* __restrict__ w0, float* __restrict__ y0, int n0, float a0,
                             const uint16_t* __restrict__ w1, float* __restrict__ y1, int n1, float a1,
                             const uint16_t* __restrict__ w2, float* __restrict__ y2, int n2, float a2,
                             const float4* __restrict__ xf4, int n_in, const int* __restrict__ skip) {
    if (skip != nullptr && *skip) return;
    const int bid = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int b0 = (n0 + 1) >> 1, b1 = b0 + ((n1 + 1) >> 1);
    const uint16_t* __restrict__ w;
    float* __restrict__ y;
    int n_out, lb;
    float alpha;
    if (bid < b0) { w = w0; y = y0; n_out = n0; lb = bid; alpha = a0; }
    else if (bid < b1) { w = w1; y = y1; n_out = n1; lb = bid - b0; alpha = a1; }
    else { w = w2; y = y2; n_out = n2; lb = bid - b1; alpha = a2; }
    __shared__ float sp[2][4];
    const int r_in_blk = tid >> 7, t_in_row = tid & 127, row = lb * 2 + r_in_blk;
    const int n8 = n_in >> 3;
    float s0 = 0.0f, s1 = 0.0f;
    if (row < n_out) {
        const uint4* w8 = (const uint4*) (w + (size_t) row * n_in);
        for (int i = t_in_row; i < n8; i += 128) {
            const uint4 v = w8[i];
            const float4 xa = xf4[2 * i], xb = xf4[2 * i + 1];
            s0 += __uint_as_float(v.x << 16) * xa.x + __uint_as_float(v.x & 0xffff0000u) * xa.y
                + __uint_as_float(v.y << 16) * xa.z + __uint_as_float(v.y & 0xffff0000u) * xa.w;
            s1 += __uint_as_float(v.z << 16) * xb.x + __uint_as_float(v.z & 0xffff0000u) * xb.y
                + __uint_as_float(v.w << 16) * xb.z + __uint_as_float(v.w & 0xffff0000u) * xb.w;
        }
    }
    const float sw = res_warp_sum(s0 + s1);
    if ((t_in_row & 31) == 0) sp[r_in_blk][t_in_row >> 5] = sw;
    __syncthreads();
    if (t_in_row == 0 && row < n_out) {
        y[row] = alpha * (sp[r_in_blk][0] + sp[r_in_blk][1] + sp[r_in_blk][2] + sp[r_in_blk][3]);
    }
}

}  // namespace
#endif

bool iq3_expand_soa_2144(const void* src, void* dst, size_t n_blocks, cudaStream_t s) {
#ifdef STRATA_USE_MUSA
    if (n_blocks == 0) return true;
    if ((n_blocks & 15u) != 0) return false;
    const int nb = (int) n_blocks;
    iq3_expand_soa_2144_kernel<<<(unsigned) ((nb + 7) / 8), 256, 0, s>>>(
        (const block_iq3_s*) src, (row_exp4_soa_m*) dst, nb);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) src; (void) dst; (void) n_blocks; (void) s;
    return false;
#endif
}

bool moe_gate_up_musa(int gu_type, const MoeDev& d_in, int k, int n_embd, int n_ff, float limit,
                      const void* xq, void* hq, const void* sh_down, int sh_type,
                      const void* sh_hq, int n_ff_sh, float* sh_out, const int* skip, cudaStream_t s) {
#ifdef STRATA_USE_MUSA
    if (k <= 0 || n_embd != 4096 || (n_ff & 31) != 0) return false;
    const bool want_sh = (sh_down != nullptr && sh_out != nullptr);
    const bool can_fuse_sh = want_sh && sh_type == kTypeQ6_U8 && sh_hq != nullptr &&
                             n_ff_sh == 2048 && n_ff == 2048;
    if (want_sh && !can_fuse_sh) return false;
    MoeDev d = d_in;
    d.skip = skip;
    const dim3 grid((unsigned) (n_ff / 32), (unsigned) (k + (can_fuse_sh ? 2 : 0)));
    if (gu_type == kTypeIQ3S_EXP4) {
        moe_gate_up_exp4_soa_seq512_musa_kernel<<<grid, 512, 0, s>>>(
            d, k, n_ff, limit, (const block_q8_1_res*) xq, (block_q8_1_res*) hq,
            can_fuse_sh ? (const block_q6_u8_musa*) sh_down : nullptr,
            (const block_q8_1_res*) sh_hq, sh_out);
        return true;
    }
    if (gu_type == 21 && d.exp_ptr == nullptr && can_fuse_sh) {
        moe_gate_up_iq3s_fused_sh_musa_kernel<<<grid, 1024, 0, s>>>(
            d, k, n_ff, limit, (const block_q8_1_res*) xq, (block_q8_1_res*) hq,
            (const block_q6_u8_musa*) sh_down, (const block_q8_1_res*) sh_hq, sh_out);
        return true;
    }
    if (gu_type == 12 && d.exp_ptr == nullptr) {
        moe_gate_up_q4k_fused_sh_musa_kernel<<<grid, 512, 0, s>>>(
            d, k, n_ff, limit, (const block_q8_1_res*) xq, (block_q8_1_res*) hq,
            can_fuse_sh ? (const block_q6_u8_musa*) sh_down : nullptr,
            (const block_q8_1_res*) sh_hq, sh_out);
        return true;
    }
    return false;
#else
    (void) gu_type; (void) d_in; (void) k; (void) n_embd; (void) n_ff; (void) limit;
    (void) xq; (void) hq; (void) sh_down; (void) sh_type; (void) sh_hq; (void) n_ff_sh;
    (void) sh_out; (void) skip; (void) s;
    return false;
#endif
}


// Direct-pointer 1-launch 2-way Q6_U8 + 3-way wide BF16 (dsa_proj_mv: q_a + kv_a + idx_k + idx_gate + idx_proj)
__global__ void __launch_bounds__(256)
mv_q6u8_2way_bf16_3way_256_kernel(const block_q6_u8_musa* __restrict__ q0w, float* __restrict__ q0y, int q0n,
                                  const block_q6_u8_musa* __restrict__ q1w, float* __restrict__ q1y, int q1n,
                                  const block_q8_1_res* __restrict__ xq, float q_alpha,
                                  const uint16_t* __restrict__ b0w, float* __restrict__ b0y, int b0n, float b0a,
                                  const uint16_t* __restrict__ b1w, float* __restrict__ b1y, int b1n, float b1a,
                                  const uint16_t* __restrict__ b2w, float* __restrict__ b2y, int b2n, float b2a,
                                  const float4* __restrict__ x4, int n_in, const int* __restrict__ skip) {
    if (skip != nullptr && *skip) return;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int bid = (int) blockIdx.x;
    const int q0b = (q0n + 15) >> 4, q1b = (q1n + 15) >> 4;
    if (bid < q0b + q1b) {
        const bool is1 = (bid >= q0b);
        const int lb = is1 ? (bid - q0b) : bid;
        const block_q6_u8_musa* __restrict__ W = is1 ? q1w : q0w;
        float* __restrict__ Y = is1 ? q1y : q0y;
        const int n_out = is1 ? q1n : q0n;
        const int nb = n_in >> 8;
        __shared__ __align__(16) uint32_t s_xu[16][64];
        __shared__ float s_xd[16][8];
        for (int idx = tid; idx < nb * 8; idx += 256) {
            const int bk = idx >> 3, p = idx & 7;
            const block_q8_1_res* xb = xq + (size_t) bk * 8 + p;
            const uint32_t* xw = (const uint32_t*) xb->qs;
            uint32_t u[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) u[w] = xw[w] ^ 0x80808080u;
            ((uint4*) &s_xu[bk][p * 8])[0] = make_uint4(u[0], u[1], u[2], u[3]);
            ((uint4*) &s_xu[bk][p * 8])[1] = make_uint4(u[4], u[5], u[6], u[7]);
            s_xd[bk][p] = __low2float(xb->ds);
        }
        __syncthreads();
        const int r0 = (lb * 8 + warp) * 2;
        if (r0 >= n_out) return;
        const int r1 = (r0 + 1 < n_out) ? r0 + 1 : r0;
        const block_q6_u8_musa* __restrict__ wr0 = W + (size_t) r0 * nb;
        const block_q6_u8_musa* __restrict__ wr1 = W + (size_t) r1 * nb;
        const int g = lane >> 1, half_p = lane & 1, p = g >> 1, xoff = p * 8 + (g & 1) * 4;
        float a0 = 0.0f, a1 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const float xd = s_xd[b][p];
            const uint4 xu = *(const uint4*) (&s_xu[b][xoff]);
            const uint32_t xa = half_p ? xu.z : xu.x;
            const uint32_t xb = half_p ? xu.w : xu.y;
            const int sw = ((int) __dp4a(xa, 0x01010101u, __dp4a(xb, 0x01010101u, 0u)) - 1024) << 5;
            const block_q6_u8_musa& b0 = wr0[b];
            const block_q6_u8_musa& b1 = wr1[b];
            const float ds0 = __half2float(b0.d) * (float) b0.scales[g];
            const float ds1 = __half2float(b1.d) * (float) b1.scales[g];
            const uint2 q0 = ((const uint2*) (b0.qs + 16 * g))[half_p];
            const uint2 q1 = ((const uint2*) (b1.qs + 16 * g))[half_p];
            unsigned sq0 = __dp4a(q0.x, 0x01010101u, __dp4a(q0.y, 0x01010101u, 0u));
            unsigned d0  = __dp4a(q0.x, xa, __dp4a(q0.y, xb, 0u));
            a0 += ds0 * xd * (float) ((int) d0 - ((int) sq0 << 7) - sw);
            unsigned sq1 = __dp4a(q1.x, 0x01010101u, __dp4a(q1.y, 0x01010101u, 0u));
            unsigned d1  = __dp4a(q1.x, xa, __dp4a(q1.y, xb, 0u));
            a1 += ds1 * xd * (float) ((int) d1 - ((int) sq1 << 7) - sw);
        }
        a0 = res_warp_sum(a0); a1 = res_warp_sum(a1);
        if (lane == 0) { Y[r0] = q_alpha * a0; if (r0 + 1 < n_out) Y[r0 + 1] = q_alpha * a1; }
        return;
    }
    const int b0b = (b0n + 1) >> 1, b1b = (b1n + 1) >> 1;
    int bb = bid - (q0b + q1b);
    const uint16_t* __restrict__ W; float* __restrict__ Y; int n_out; float alpha;
    if (bb < b0b) { W = b0w; Y = b0y; n_out = b0n; alpha = b0a; }
    else if (bb < b0b + b1b) { bb -= b0b; W = b1w; Y = b1y; n_out = b1n; alpha = b1a; }
    else { bb -= (b0b + b1b); W = b2w; Y = b2y; n_out = b2n; alpha = b2a; }
    __shared__ float sp[2][4];
    const int r_in_blk = tid >> 7, t_in_row = tid & 127;
    const int row = bb * 2 + r_in_blk;
    const int n8 = n_in >> 3;
    float s0 = 0.0f, s1 = 0.0f;
    if (row < n_out) {
        const uint4* __restrict__ w8 = (const uint4*) (W + (size_t) row * n_in);
        for (int i = t_in_row; i < n8; i += 128) {
            const uint4 v = w8[i];
            const float4 xa = x4[2 * i], xb = x4[2 * i + 1];
            s0 += __uint_as_float(v.x << 16) * xa.x + __uint_as_float(v.x & 0xffff0000u) * xa.y
                + __uint_as_float(v.y << 16) * xa.z + __uint_as_float(v.y & 0xffff0000u) * xa.w;
            s1 += __uint_as_float(v.z << 16) * xb.x + __uint_as_float(v.z & 0xffff0000u) * xb.y
                + __uint_as_float(v.w << 16) * xb.z + __uint_as_float(v.w & 0xffff0000u) * xb.w;
        }
    }
    const float sw = res_warp_sum(s0 + s1);
    if ((t_in_row & 31) == 0) sp[r_in_blk][t_in_row >> 5] = sw;
    __syncthreads();
    if (t_in_row == 0 && row < n_out) {
        Y[row] = alpha * (sp[r_in_blk][0] + sp[r_in_blk][1] + sp[r_in_blk][2] + sp[r_in_blk][3]);
    }
}

bool mv_q6u8_bf16_musa(const MvJob* jobs, int n, const int* skip, cudaStream_t s) {
#ifdef STRATA_USE_MUSA
    if (n <= 0 || n > 8) return false;
    int total_bf16_rows = 0;
    int total_q6_rows = 0;
    int max_q6_in = 0;
    for (int i = 0; i < n; ++i) {
        const MvJob& J = jobs[i];
        if (J.ncol != 1 || J.n_out <= 0 || J.n_in <= 0) return false;
        if (J.type == kTypeQ6_U8) {
            if (J.xq == nullptr || (J.n_in & 255) != 0 || (((uintptr_t) J.w) & 15u) != 0) return false;
            total_q6_rows += J.n_out;
            if (J.n_in > max_q6_in) max_q6_in = J.n_in;
        } else if (J.type == kTypeBF16) {
            if (J.xf == nullptr || (J.n_in & 7) != 0 ||
                (((uintptr_t) J.w) & 15u) != 0 || (((uintptr_t) J.xf) & 15u) != 0)
                return false;
            total_bf16_rows += J.n_out;
        } else {
            return false;
        }
    }
    // Fast direct-pointer KSP2 dispatch (no struct array) for single Q6_U8 jobs (head_mv, kda_out, dsa_out, dense_dn)
    if (n == 1 && jobs[0].type == kTypeQ6_U8 && jobs[0].n_in >= 4096) {
        const MvJob& J = jobs[0];
        if (J.n_in >= 16384) {
            mv_q6u8_single_kt_512_kernel<4, 32, 1><<<(unsigned) ((J.n_out + 3) / 4), 512, 0, s>>>(
                (const block_q6_u8_musa*) J.w, (const block_q8_1_res*) J.xq, J.y, J.bias, J.alpha,
                J.n_out, J.n_in, skip);
        } else if (J.n_in >= 8192) {
            mv_q6u8_single_kt_512_kernel<2, 32, 1><<<(unsigned) ((J.n_out + 7) / 8), 512, 0, s>>>(
                (const block_q6_u8_musa*) J.w, (const block_q8_1_res*) J.xq, J.y, J.bias, J.alpha,
                J.n_out, J.n_in, skip);
        } else if (J.n_out >= 32768) {
            mv_q6u8_single_kt_512_kernel<2, 16, 2><<<(unsigned) ((J.n_out + 15) / 16), 512, 0, s>>>(
                (const block_q6_u8_musa*) J.w, (const block_q8_1_res*) J.xq, J.y, J.bias, J.alpha,
                J.n_out, J.n_in, skip);
        } else {
            mv_q6u8_single_kt_512_kernel<2, 16, 1><<<(unsigned) ((J.n_out + 7) / 8), 512, 0, s>>>(
                (const block_q6_u8_musa*) J.w, (const block_q8_1_res*) J.xq, J.y, J.bias, J.alpha,
                J.n_out, J.n_in, skip);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    // Fast direct-pointer 2/3-way KSP2 dispatch for big Q6_U8 groups (kda_proj Q/K/V, dense_gu gate/up)
    if (total_q6_rows >= 8192 && max_q6_in >= 4096) {
        int q6_idx[8], n_q6 = 0;
        int bf_idx[8], n_bf = 0;
        for (int i = 0; i < n; ++i) {
            if (jobs[i].type == kTypeQ6_U8) q6_idx[n_q6++] = i;
            else bf_idx[n_bf++] = i;
        }
        bool same_q6 = (n_q6 == 2 || n_q6 == 3);
        if (same_q6) {
            const MvJob& J0 = jobs[q6_idx[0]];
            for (int k = 0; k < n_q6; ++k) {
                const MvJob& Jk = jobs[q6_idx[k]];
                if (Jk.xq != J0.xq || Jk.n_in != J0.n_in || Jk.alpha != J0.alpha || Jk.bias != nullptr) {
                    same_q6 = false;
                    break;
                }
            }
        }
        if (same_q6) {
            const MvJob& J0 = jobs[q6_idx[0]];
            const MvJob& J1 = jobs[q6_idx[1]];
            if (n_q6 == 2 && n_bf == 0 && J0.n_out >= 8192 && J0.n_in == 4096) {
                // Wave 15/19: NR=2 uint4 contiguous-K (688 GB/s) for large 2-way Q6_U8 (MTP head_mv & dense_gu_mv)
                mv_q6u8_single_kt_512_kernel<2, 16, 2><<<(unsigned) ((J0.n_out + 15) / 16), 512, 0, s>>>(
                    (const block_q6_u8_musa*) J0.w, (const block_q8_1_res*) J0.xq, J0.y, nullptr, J0.alpha,
                    J0.n_out, J0.n_in, skip);
                if (J1.n_out >= 8192) {
                    mv_q6u8_single_kt_512_kernel<2, 16, 2><<<(unsigned) ((J1.n_out + 15) / 16), 512, 0, s>>>(
                        (const block_q6_u8_musa*) J1.w, (const block_q8_1_res*) J1.xq, J1.y, nullptr, J1.alpha,
                        J1.n_out, J1.n_in, skip);
                } else {
                    mv_q6u8_single_kt_512_kernel<2, 16, 1><<<(unsigned) ((J1.n_out + 7) / 8), 512, 0, s>>>(
                        (const block_q6_u8_musa*) J1.w, (const block_q8_1_res*) J1.xq, J1.y, nullptr, J1.alpha,
                        J1.n_out, J1.n_in, skip);
                }
                return cudaGetLastError() == cudaSuccess;
            }
            if (n_q6 == 2) {
                const int blks = (J0.n_out + 7) / 8 + (J1.n_out + 7) / 8;
                mv_q6u8_nway_ksp2_512_kernel<2><<<(unsigned) blks, 512, 0, s>>>(
                    (const block_q6_u8_musa*) J0.w, J0.y, J0.n_out,
                    (const block_q6_u8_musa*) J1.w, J1.y, J1.n_out,
                    nullptr, nullptr, 0, (const block_q8_1_res*) J0.xq, J0.n_in, J0.alpha, skip);
            } else {
                const MvJob& J2 = jobs[q6_idx[2]];
                if (n_bf == 3 && J0.n_in == 4096 && total_bf16_rows <= 512 &&
                    jobs[bf_idx[0]].xf == jobs[bf_idx[1]].xf && jobs[bf_idx[0]].xf == jobs[bf_idx[2]].xf &&
                    jobs[bf_idx[0]].n_in == 4096 && jobs[bf_idx[1]].n_in == 4096 && jobs[bf_idx[2]].n_in == 4096 &&
                    jobs[bf_idx[0]].bias == nullptr && jobs[bf_idx[1]].bias == nullptr && jobs[bf_idx[2]].bias == nullptr) {
                    const MvJob& B0 = jobs[bf_idx[0]];
                    const MvJob& B1 = jobs[bf_idx[1]];
                    const MvJob& B2 = jobs[bf_idx[2]];
                    const int blks = (J0.n_out + 7) / 8 + (J1.n_out + 7) / 8 + (J2.n_out + 7) / 8 +
                                     (B0.n_out + 3) / 4 + (B1.n_out + 3) / 4 + (B2.n_out + 3) / 4;
                    mv_q6u8_3way_bf16_3way_ksp2_512_kernel<<<(unsigned) blks, 512, 0, s>>>(
                        (const block_q6_u8_musa*) J0.w, J0.y, J0.n_out,
                        (const block_q6_u8_musa*) J1.w, J1.y, J1.n_out,
                        (const block_q6_u8_musa*) J2.w, J2.y, J2.n_out,
                        (const block_q8_1_res*) J0.xq, J0.alpha,
                        (const uint16_t*) B0.w, B0.y, B0.n_out, B0.alpha,
                        (const uint16_t*) B1.w, B1.y, B1.n_out, B1.alpha,
                        (const uint16_t*) B2.w, B2.y, B2.n_out, B2.alpha,
                        (const float4*) B0.xf, 4096, skip);
                    return cudaGetLastError() == cudaSuccess;
                }
                const int blks = (J0.n_out + 7) / 8 + (J1.n_out + 7) / 8 + (J2.n_out + 7) / 8;
                mv_q6u8_nway_ksp2_512_kernel<3><<<(unsigned) blks, 512, 0, s>>>(
                    (const block_q6_u8_musa*) J0.w, J0.y, J0.n_out,
                    (const block_q6_u8_musa*) J1.w, J1.y, J1.n_out,
                    (const block_q6_u8_musa*) J2.w, J2.y, J2.n_out,
                    (const block_q8_1_res*) J0.xq, J0.n_in, J0.alpha, skip);
            }
            if (n_bf == 3 && total_bf16_rows <= 512 &&
                jobs[bf_idx[0]].xf == jobs[bf_idx[1]].xf && jobs[bf_idx[0]].xf == jobs[bf_idx[2]].xf &&
                jobs[bf_idx[0]].n_in == jobs[bf_idx[1]].n_in && jobs[bf_idx[0]].n_in == jobs[bf_idx[2]].n_in &&
                jobs[bf_idx[0]].bias == nullptr && jobs[bf_idx[1]].bias == nullptr && jobs[bf_idx[2]].bias == nullptr) {
                const MvJob& B0 = jobs[bf_idx[0]];
                const MvJob& B1 = jobs[bf_idx[1]];
                const MvJob& B2 = jobs[bf_idx[2]];
                const int bblks = (B0.n_out + 1) / 2 + (B1.n_out + 1) / 2 + (B2.n_out + 1) / 2;
                mv_bf16_3way_wide_256_kernel<<<(unsigned) bblks, 256, 0, s>>>(
                    (const uint16_t*) B0.w, B0.y, B0.n_out, B0.alpha,
                    (const uint16_t*) B1.w, B1.y, B1.n_out, B1.alpha,
                    (const uint16_t*) B2.w, B2.y, B2.n_out, B2.alpha,
                    (const float4*) B0.xf, B0.n_in, skip);
            } else if (n_bf > 0) {
                MusaFusedMvBatch bb{};
                bb.n_jobs = n_bf;
                bb.bf16_wide = (total_bf16_rows <= 512) ? 1 : 0;
                bb.skip = skip;
                int bblks = 0;
                for (int k = 0; k < n_bf; ++k) {
                    const MvJob& J = jobs[bf_idx[k]];
                    bb.j[k] = {J.w, J.xq, J.xf, J.y, J.bias, J.alpha, J.type, J.n_in, J.n_out};
                    const int rpb = bb.bf16_wide ? 2 : 16;
                    bblks += (J.n_out + rpb - 1) / rpb;
                    bb.blk_end[k] = bblks;
                }
                mv_q6u8_bf16_musa_kernel<<<(unsigned) bblks, 256, 0, s>>>(bb);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }
    // Direct-pointer 1-launch for router_shexp (2 Q6_U8 + 1 wide BF16, K<=4096) & dsa_q (1 Q6_U8 + 1 narrow BF16, K<=4096)
    if (n == 3 && max_q6_in <= 4096 && total_bf16_rows <= 512) {
        int q6i[3], nq6 = 0, bfi = -1;
        for (int i = 0; i < 3; ++i) {
            if (jobs[i].type == kTypeQ6_U8) q6i[nq6++] = i;
            else bfi = i;
        }
        if (nq6 == 2 && bfi >= 0) {
            const MvJob& G = jobs[q6i[0]];
            const MvJob& U = jobs[q6i[1]];
            const MvJob& R = jobs[bfi];
            if (G.xq == U.xq && G.n_in == U.n_in && G.n_in == R.n_in && G.alpha == U.alpha &&
                G.bias == nullptr && U.bias == nullptr && R.bias == nullptr) {
                const int blks = (G.n_out + 15) / 16 + (U.n_out + 15) / 16 + (R.n_out + 1) / 2;
                mv_q6u8_2way_bf16_256_kernel<<<(unsigned) blks, 256, 0, s>>>(
                    (const block_q6_u8_musa*) G.w, G.y, G.n_out,
                    (const block_q6_u8_musa*) U.w, U.y, U.n_out,
                    (const block_q8_1_res*) G.xq, G.alpha,
                    (const uint16_t*) R.w, R.y, R.n_out,
                    (const float4*) R.xf, R.alpha, G.n_in, skip);
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
    if (n == 2 && max_q6_in <= 4096 && total_bf16_rows > 512) {
        int qi = -1, bi = -1;
        for (int i = 0; i < 2; ++i) {
            if (jobs[i].type == kTypeQ6_U8) qi = i;
            else bi = i;
        }
        if (qi >= 0 && bi >= 0) {
            const MvJob& Q = jobs[qi];
            const MvJob& B = jobs[bi];
            if (Q.n_in == B.n_in && Q.bias == nullptr && B.bias == nullptr) {
                const int blks = (Q.n_out + 15) / 16 + (B.n_out + 15) / 16;
                if (Q.n_in <= 2048) {
                    mv_q6u8_1way_bf16_512_kernel<<<(unsigned) blks, 512, 0, s>>>(
                        (const block_q6_u8_musa*) Q.w, Q.y, Q.n_out, (const block_q8_1_res*) Q.xq, Q.alpha,
                        (const uint16_t*) B.w, B.y, B.n_out, (const float4*) B.xf, B.alpha, Q.n_in, skip);
                } else {
                    mv_q6u8_1way_bf16_256_kernel<<<(unsigned) blks, 256, 0, s>>>(
                        (const block_q6_u8_musa*) Q.w, Q.y, Q.n_out, (const block_q8_1_res*) Q.xq, Q.alpha,
                        (const uint16_t*) B.w, B.y, B.n_out, (const float4*) B.xf, B.alpha, Q.n_in, skip);
                }
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
    if (n == 5 && max_q6_in <= 4096 && total_bf16_rows <= 512) {
        int q6i[5], bfi[5], nq6 = 0, nbf = 0;
        for (int i = 0; i < 5; ++i) {
            if (jobs[i].type == kTypeQ6_U8) q6i[nq6++] = i;
            else bfi[nbf++] = i;
        }
        if (nq6 == 2 && nbf == 3) {
            const MvJob& Q0 = jobs[q6i[0]], &Q1 = jobs[q6i[1]];
            const MvJob& B0 = jobs[bfi[0]], &B1 = jobs[bfi[1]], &B2 = jobs[bfi[2]];
            if (Q0.xq == Q1.xq && Q0.n_in == Q1.n_in && Q0.alpha == Q1.alpha &&
                Q0.n_in == B0.n_in && B0.n_in == B1.n_in && B0.n_in == B2.n_in &&
                B0.xf == B1.xf && B0.xf == B2.xf &&
                Q0.bias == nullptr && Q1.bias == nullptr &&
                B0.bias == nullptr && B1.bias == nullptr && B2.bias == nullptr) {
                const int blks = (Q0.n_out + 15) / 16 + (Q1.n_out + 15) / 16 +
                                 (B0.n_out + 1) / 2 + (B1.n_out + 1) / 2 + (B2.n_out + 1) / 2;
                mv_q6u8_2way_bf16_3way_256_kernel<<<(unsigned) blks, 256, 0, s>>>(
                    (const block_q6_u8_musa*) Q0.w, Q0.y, Q0.n_out,
                    (const block_q6_u8_musa*) Q1.w, Q1.y, Q1.n_out,
                    (const block_q8_1_res*) Q0.xq, Q0.alpha,
                    (const uint16_t*) B0.w, B0.y, B0.n_out, B0.alpha,
                    (const uint16_t*) B1.w, B1.y, B1.n_out, B1.alpha,
                    (const uint16_t*) B2.w, B2.y, B2.n_out, B2.alpha,
                    (const float4*) B0.xf, Q0.n_in, skip);
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
    MusaFusedMvBatch b{};
    b.n_jobs = n;
    b.bf16_wide = (total_bf16_rows <= 512) ? 1 : 0;
    b.skip = skip;
    int blks = 0;
    for (int i = 0; i < n; ++i) {
        const MvJob& J = jobs[i];
        b.j[i] = {J.w, J.xq, J.xf, J.y, J.bias, J.alpha, J.type, J.n_in, J.n_out};
        const int rpb = (J.type == kTypeQ6_U8) ? 16 : (b.bf16_wide ? 2 : 16);
        blks += (J.n_out + rpb - 1) / rpb;
        b.blk_end[i] = blks;
    }
    mv_q6u8_bf16_musa_kernel<<<(unsigned) blks, 256, 0, s>>>(b);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) jobs; (void) n; (void) skip; (void) s;
    return false;
#endif
}


// ================================================================
// Fast MUSA mp_22 mHC read+write (64-block uint4 w_fn + 32x128 block-0-only Sinkhorn).
// ================================================================
namespace {

__device__ __forceinline__ float hc_dsig(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ void hc_gtri_m(int k, int& a, int& b) {
    if (k < 4) { a = 0; b = k; }
    else if (k < 7) { a = 1; b = k - 3; }
    else if (k < 9) { a = 2; b = k - 5; }
    else { a = 3; b = 3; }
}

// Wave 21: 384 threads (12 warps, 2 rows/warp for the 24 w_fn rows) instead of 256 (8 warps, 3 rows/warp):
// the 8-warp version left each warp serialising 3 dot products; 12 warps halve that. 15.99 -> 12.76 us.
__global__ void __launch_bounds__(384)
hc_p1_64_musa_kernel(const float* __restrict__ R_old, float* __restrict__ R_new,
                     const float* __restrict__ block_out, const float* __restrict__ post_in,
                     const float* __restrict__ comb_in, const uint16_t* __restrict__ w_fn,
                     float* __restrict__ part) {
    constexpr int NB = 64, EB = 64, E = 4096;
    const int b = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, e0 = b * EB;
    __shared__ float sR[4][EB];
    __shared__ float sred[12];
    float ss = 0.0f;
    if (tid < 4 * EB) {
        const int d = tid >> 6, j = tid & 63, e = e0 + j;
        float r;
        if (block_out != nullptr) {
            r = block_out[e] * post_in[d]
              + comb_in[d * 4 + 0] * R_old[0 * E + e]
              + comb_in[d * 4 + 1] * R_old[1 * E + e]
              + comb_in[d * 4 + 2] * R_old[2 * E + e]
              + comb_in[d * 4 + 3] * R_old[3 * E + e];
            R_new[d * E + e] = r;
        } else {
            r = R_old[d * E + e];
        }
        sR[d][j] = r;
        ss = r * r;
    }
    __syncthreads();

    const int d_w = lane >> 3, off_w = (lane & 7) * 8;
    const float4 x0 = *(const float4*) &sR[d_w][off_w];
    const float4 x1 = *(const float4*) &sR[d_w][off_w + 4];
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int m = warp + 12 * rr;
        const uint4 w = *(const uint4*) (w_fn + (size_t) m * (4 * E) + (size_t) d_w * E + e0 + off_w);
        float acc = __uint_as_float(w.x << 16) * x0.x + __uint_as_float(w.x & 0xffff0000u) * x0.y
                  + __uint_as_float(w.y << 16) * x0.z + __uint_as_float(w.y & 0xffff0000u) * x0.w
                  + __uint_as_float(w.z << 16) * x1.x + __uint_as_float(w.z & 0xffff0000u) * x1.y
                  + __uint_as_float(w.w << 16) * x1.z + __uint_as_float(w.w & 0xffff0000u) * x1.w;
        acc = res_warp_sum(acc);
        if (lane == 0) part[(size_t) m * NB + b] = acc;
    }
    ss = res_warp_sum(ss);
    if (lane == 0) sred[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = lane < 12 ? sred[lane] : 0.0f;
        v = res_warp_sum(v);
        if (lane == 0) part[(size_t) 24 * NB + b] = v;
    }
    if (warp < 10) {
        int ga = 0, gb = 0;
        hc_gtri_m(warp, ga, gb);
        float gt = sR[ga][lane] * sR[gb][lane] + sR[ga][lane + 32] * sR[gb][lane + 32];
        gt = res_warp_sum(gt);
        if (lane == 0) part[(size_t) (25 + warp) * NB + b] = gt;
    }
}

// Wave 20: Direct-pointer hc_tail_32_musa_kernel (preserves addrspace(1) LDG/STG, -2.55 us x 90 calls).
__global__ void __launch_bounds__(128)
hc_tail_32_musa_kernel(const float* __restrict__ Rn, const float* __restrict__ part,
                       const float* __restrict__ w_scale, const float* __restrict__ w_base,
                       const float* __restrict__ norm_w,
                       float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb,
                       float* __restrict__ x, block_q8_1_res* __restrict__ xq,
                       float norm_eps, float hc_eps, int iters) {
    constexpr int PNB = 64, E = 4096;
    const int b = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    __shared__ float smix[35];
    __shared__ float s_pre[4];
    if (b == 32) {
        for (int m = warp; m < 25; m += 4) {
            float v = part[(size_t) m * PNB + lane] + part[(size_t) m * PNB + lane + 32];
            v = res_warp_sum(v);
            if (lane == 0) smix[m] = v;
        }
        __syncthreads();
        const float inv = rsqrtf(smix[24] * (1.0f / (float) (4 * E)) + norm_eps);
        if (warp == 0) {
            if (lane < 4) {
                pre[lane] = hc_dsig(smix[lane] * inv * w_scale[0] + w_base[lane]) + hc_eps;
                post[lane] = 2.0f * hc_dsig(smix[4 + lane] * inv * w_scale[1] + w_base[4 + lane]);
            }
            const int l = lane & 15, d = l >> 2, s = l & 3;
            float c = smix[8 + d + 4 * s] * inv * w_scale[2] + w_base[8 + d + 4 * s];
            float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            const float ex = __expf(c - mx);
            float den = ex + __shfl_xor_sync(0xffffffffu, ex, 4);
            den += __shfl_xor_sync(0xffffffffu, den, 8);
            c = ex * __frcp_rn(den) + hc_eps;
            {
                float sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
                sm += __shfl_xor_sync(0xffffffffu, sm, 2);
                c *= __frcp_rn(hc_eps + sm);
            }
            for (int it = 1; it < iters; ++it) {
                float sm = c + __shfl_xor_sync(0xffffffffu, c, 4);
                sm += __shfl_xor_sync(0xffffffffu, sm, 8);
                c *= __frcp_rn(hc_eps + sm);
                sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
                sm += __shfl_xor_sync(0xffffffffu, sm, 2);
                c *= __frcp_rn(hc_eps + sm);
            }
            if (lane < 16) comb[d * 4 + s] = c;
        }
        return;
    }
    static constexpr int need[15] = {0, 1, 2, 3, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34};
    for (int idx = warp; idx < 15; idx += 4) {
        const int m = need[idx];
        float v = part[(size_t) m * PNB + lane] + part[(size_t) m * PNB + lane + 32];
        v = res_warp_sum(v);
        if (lane == 0) smix[m] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(smix[24] * (1.0f / (float) (4 * E)) + norm_eps);
    if (warp == 0 && lane < 4) {
        s_pre[lane] = hc_dsig(smix[lane] * inv * w_scale[0] + w_base[lane]) + hc_eps;
    }
    __syncthreads();
    const int e = b * 128 + tid;
    const float mixed = s_pre[0] * Rn[0 * E + e] + s_pre[1] * Rn[1 * E + e]
                      + s_pre[2] * Rn[2 * E + e] + s_pre[3] * Rn[3 * E + e];
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
        int ga = 0, gb = 0;
        hc_gtri_m(k, ga, gb);
        tot += (ga == gb ? 1.0f : 2.0f) * s_pre[ga] * s_pre[gb] * smix[25 + k];
    }
    const float inv2 = rsqrtf(tot * (1.0f / (float) E) + norm_eps);
    const float xv = mixed * inv2 * norm_w[e];
    x[e] = xv;
    res_q8_1_store_warp(xv, xq + (e >> 5), lane);
}

}  // namespace

bool hc_musa(const HcArgs& a, cudaStream_t s) {
    if (a.n_embd != 4096 || (reinterpret_cast<uintptr_t>(a.w_fn) & 15u) != 0) return false;
    hc_p1_64_musa_kernel<<<64, 384, 0, s>>>(a.R_old, a.R_new, a.block_out, a.post_in, a.comb_in, a.w_fn, a.part);
    const float* Rn = a.block_out != nullptr ? a.R_new : a.R_old;
    hc_tail_32_musa_kernel<<<33, 128, 0, s>>>(
        Rn, a.part, a.w_scale, a.w_base, a.norm_w, a.pre, a.post, a.comb, a.x,
        (block_q8_1_res*) a.xq, a.norm_eps, a.hc_eps, a.iters);
    return true;
}

}  // namespace strata::kernels::glmf
