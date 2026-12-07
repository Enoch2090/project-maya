// src/kernels/cuda/dequant_bf16.cu - see include/strata/kernels/dequant_bf16.hpp.
//
// Arithmetic transcribed from ggml/src/ggml-quants.c at the pinned llama.cpp (MIT License, Copyright (c) 2023-2026
// The ggml authors): dequantize_row_q2_0/q4_0/q5_0/q8_0/q3_K/q4_K/q5_K/q6_K/iq4_nl/iq4_xs.
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/musa_fast.hpp"

#include <cuda_fp16.h>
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


__global__ void dequant_q6_u8_288_f16_kernel(const uint8_t* __restrict__ blocks, int64_t rb, int64_t row0,
                                             int64_t rows, int64_t runs, uint4* __restrict__ out) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = rows * runs;
    if (idx >= total) return;
    const int64_t r = idx / runs, run = idx % runs;
    const int64_t bi = run >> 4;
    const int g = (int) (run & 15);
    const uint8_t* blk = blocks + (size_t) (row0 + r) * (size_t) rb + (size_t) bi * 288u;
    const float ds = __half2float(*(const __half*) blk) * (float) ((const int8_t*) (blk + 16))[g];
    const uint4 qw = *(const uint4*) (blk + 32 + 16 * g);
    auto pack4 = [&](uint32_t w) -> uint2 {
        __half2 h0 = __floats2half2_rn(((int) ((w >> 0) & 0xFFu) - 32) * ds, ((int) ((w >> 8) & 0xFFu) - 32) * ds);
        __half2 h1 = __floats2half2_rn(((int) ((w >> 16) & 0xFFu) - 32) * ds, ((int) ((w >> 24) & 0xFFu) - 32) * ds);
        uint2 u; u.x = *(const uint32_t*) &h0; u.y = *(const uint32_t*) &h1; return u;
    };
    const uint2 a = pack4(qw.x), b = pack4(qw.y), c = pack4(qw.z), d = pack4(qw.w);
    out[idx * 2 + 0] = make_uint4(a.x, a.y, b.x, b.y);
    out[idx * 2 + 1] = make_uint4(c.x, c.y, d.x, d.y);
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
        const int64_t runs = cols / 16, total = rows * runs, rb = cols / 256 * 288;
        dequant_q6_u8_288_f16_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            (const uint8_t*) blocks, rb, row0, rows, runs, reinterpret_cast<uint4*>(out));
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

}  // namespace

void moe_route_resident(const float* logits, const float* bias, int n_expert, int k, float w_scale, bool norm_w,
                        int layer, const MoeDev& d, const float* sh_gate, const float* sh_up, float sh_limit,
                        int n_ff_sh, void* sh_hq, int norm_mode, const int* skip, cudaStream_t s) {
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

__global__ void __launch_bounds__(1024)
kda_prep_rec_fused_kernel(const KdaPrepArgs a, const float* __restrict__ beta_raw,
                          float* __restrict__ state, const float* __restrict__ norm_w,
                          float eps, block_q8_1_res* __restrict__ out) {
    constexpr int HD = 128;
    constexpr int NW = 32;
    constexpr int RPW = 4;
    const int h = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int j = t & 127, hf = t >> 7;
    const int d_inner = a.n_head * HD;

    __shared__ float sq[HD], sk[HD], sv[HD], sdec[HD], sg2[HD];
    __shared__ float sfa[HD], sga[HD], sdel[HD];
    __shared__ float4 sacc[NW][32];
    __shared__ float sred[3][4];

    if (hf == 3) {
        sfa[j] = a.fa[j];
        sga[j] = a.ga[j];
    } else if (hf < 3) {
        const int role = hf;
        const int c = h * HD + j;
        const int hist = a.d_conv - 1;
        float* st = a.conv_state + (size_t) role * d_inner * hist + (size_t) hist * c;
        const float* w = a.conv_w[role] + (size_t) a.d_conv * c;
        const float xp = a.proj[role][c];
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
    const float b = 1.0f / (1.0f + expf(-beta_raw[h]));
    const float ssma = a.ssm_a[h];
    __syncthreads();

    if (hf == 0) {
        sq[j] *= rsqrtf(sred[0][0] + sred[0][1] + sred[0][2] + sred[0][3] + 1e-6f);
    } else if (hf == 1) {
        sk[j] *= rsqrtf(sred[1][0] + sred[1][1] + sred[1][2] + sred[1][3] + 1e-6f);
    }

    const int n_gate_rows = (out != nullptr) ? 256 : 128;
    for (int row = warp; row < n_gate_rows; row += NW) {
        const bool is_g1 = (row < 128);
        const int r = row & 127;
        const int c = h * HD + r;
        const uint16_t* wr = (is_g1 ? a.f_b : a.g_b) + (size_t) c * HD;
        const float* in = is_g1 ? sfa : sga;
        const uint2 wv = *(const uint2*) (wr + 4 * lane);
        const float4 xv = *(const float4*) (in + 4 * lane);
        float acc = __uint_as_float(wv.x << 16) * xv.x
                  + __uint_as_float(wv.x & 0xffff0000u) * xv.y
                  + __uint_as_float(wv.y << 16) * xv.z
                  + __uint_as_float(wv.y & 0xffff0000u) * xv.w;
        acc = res_warp_sum(acc);
        if (lane == 0) {
            if (is_g1) {
                const float v = acc + a.dt_bias[c];
                sdec[r] = __expf(a.lower_bound * kda_dsigmoid(-v * ssma));
            } else {
                sg2[r] = acc;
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
    kda_prep_rec_fused_kernel<<<(unsigned) a.n_head, 1024, 0, s>>>(
        a, beta_raw, state, norm_w, eps, (block_q8_1_res*) out_q8_1);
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

// IQ4_XS moe_down: BS=512 (2 warps/expert -> 1 iter/lane for n_ff=2048), NR=2, uint2 weight loads, u16 smem tab.
__global__ void __launch_bounds__(512)
moe_down_iq4xs_musa_kernel(const MoeDev d, int k, int n_embd, int n_ff, size_t down_off,
                           const block_q8_1_res* __restrict__ hq,
                           const float* __restrict__ sh_out, float* __restrict__ out,
                           const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
    constexpr int NR = 2;
    __shared__ uint16_t s_tab[256];
    __shared__ unsigned long long s_ptr[8];
    __shared__ float s_w[8];
    __shared__ float s_part[16][NR];

    const int tid = (int) threadIdx.x;
    if (tid < 256) {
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
    const int exp_id = warp & 7, wpart = warp >> 3;
    const int r0 = (int) blockIdx.x * NR;
    const int nb_q8 = n_ff >> 5;
    const size_t drb = (size_t) (n_ff >> 8) * sizeof(block_iq4_xs_m);

    float acc[NR] = {0.0f, 0.0f};
    if (exp_id < k && s_ptr[exp_id] != 0ull) {
        const uint8_t* base = gbase + (size_t) s_ptr[exp_id] + down_off;
        const block_q8_1_res* xbase = hq + (size_t) exp_id * nb_q8;
        for (int ki_all = lane + wpart * 32; ki_all < nb_q8; ki_all += 64) {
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
        for (int i = 0; i < k; ++i) m += s_w[i] * (s_part[i][tid] + s_part[i + 8][tid]);
        if (*d.cpu_flag) m += d.cpu_part[r];
        out[r] = m + (sh_out != nullptr ? sh_out[r] : 0.0f);
    }
}

// Q5_K moe_down: BS=256 (1 warp/expert), NR=2, shared activation across both rows!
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

}  // namespace

bool moe_down_musa(int d_type, const MoeDev& d_in, int k, int n_embd, int n_ff, size_t down_off,
                   const void* hq, const float* sh_out, float* out, const int* skip, cudaStream_t s) {
    if (k <= 0 || k > 8 || (n_embd & 1) != 0 || (n_ff & 255) != 0 || (down_off & 7) != 0) return false;
    MoeDev d = d_in;
    d.skip = skip;
    if (d_type == 23) {
        moe_down_iq4xs_musa_kernel<<<(unsigned) (n_embd / 2), 512, 0, s>>>(
            d, k, n_embd, n_ff, down_off, (const block_q8_1_res*) hq, sh_out, out);
        return true;
    }
    if (d_type == 13) {
        moe_down_q5k_musa_kernel<<<(unsigned) (n_embd / 2), 256, 0, s>>>(
            d, k, n_embd, n_ff, down_off, (const block_q8_1_res*) hq, sh_out, out);
        return true;
    }
    return false;
}

}  // namespace strata::kernels::glmf
