// src/kernels/cuda/glm_fast.cu - see include/strata/kernels/glm_fast.hpp.
//
// The dot products are llama.cpp's vecdotq (ggml/src/ggml-cuda/vecdotq.cuh, MIT, third_party/ggml/LICENSE),
// the same expressions iq_kernels.cu and native_mmvq.cu transcribe; the block structs and codebooks come
// from ggml-common.h.  Every reduction below is parallel, so the summation ORDER differs from the
// serial reference kernels - the values agree to float rounding, which the fast-vs-reference check in
// glm_pack_test pins on the real model.
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/glm_batch.hpp"   // mla_decode_v70 (Volta)
#include "strata/kernels/exl3.hpp"
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
#include "strata/kernels/glm_expert_bench.hpp"
#include <cstring>
#endif
#include "strata/kernels/glmd_random_route.hpp"   // glm-dsa B15.7
#include "strata/core/glm_req_knobs.hpp"   // glm-dsa request knobs

#if !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
#include <cuda_bf16.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/kernels/dp4a.hpp"   // sm_60: __dp4a -> the vmad fallback

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "dsa_topk.cuh"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>   // glm-dsa: std::memcpy for glmd_mv_dots.cuh's host path (included below, inside the namespace)
#include <map>       // MAYA_GLM_R63_STAGE's ledger
#include <mutex>
#include <string>

#if defined(STRATA_USE_HIP)
// The HC grid exchanges FP32 partials between workgroups. An agent-scope
// acquire load preserves visibility after their publication fences; HIP only
// supplies CUDA's __ldcg spelling for half types.
__device__ __forceinline__ float __ldcg(const float* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
#endif

// __grid_constant__ (a kernel's by-value struct argument read in place, never copied) is a compute_70 feature: CUDA
// 12.9's nvcc refuses it in a Pascal pass ("__grid_constant__ annotation is only allowed for architecture compute_70
// or later", 22 kernels here), so below sm_70 it is left out - the arguments are const either way.  HIP keeps
// hip_compat's empty definition (__CUDA_ARCH__ is undefined there).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
#define STRATA_GRID_CONSTANT __grid_constant__
#else
#define STRATA_GRID_CONSTANT
#endif
// the device pass for cc 6.0 (Tesla P100 / PH402, GP100: no dp4a, the SIMD-in-word intrinsics emulated)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610 && !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
#define GLMF_SM60 1
#else
#define GLMF_SM60 0
#endif

namespace strata::kernels::glmf {
namespace {

// ---------------------------------------------------------------- small helpers
__device__ __forceinline__ float warp_sum_shfl(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max_shfl(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// warp_sum / warp_max's butterfly - partner lane ^ 16, 8, 4, 2, 1, each step v op v[lane ^ o] - with the partner read
// across the VALU's lanes on RDNA3 (v_permlanex16 with the identity selects for ^16: a row's lane i reads lane i of the
// other row; DPP row_xmask for 8, 4, 2, 1) instead of through LDS (__shfl_xor_sync is a ds_bpermute on AMD): the same
// operations on the same values in the same order, so the same bits (glm_attn_bench checks it); elsewhere the shuffles
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA)) && (defined(__GFX11__) || defined(__GFX12__) || defined(__gfx906__))
template<int Mask> __device__ __forceinline__ float lane_swizzle(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), Mask));
}
template<int Ctrl> __device__ __forceinline__ float lane_dpp(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), Ctrl, 0xf, 0xf, false));
}
constexpr bool kLaneSum = true;
__device__ __forceinline__ float warp_sum_lanes(float v) {
#if defined(__gfx906__)
    v += lane_swizzle<0x401f>(v);   // xor 16
    v += lane_swizzle<0x201f>(v);   // xor 8
    v += lane_swizzle<0x101f>(v);   // xor 4
    v += lane_dpp<0x4e>(v);         // quad_perm:[2,3,0,1] (xor 2)
    v += lane_dpp<0xb1>(v);         // quad_perm:[1,0,3,2] (xor 1)
#else
    const int i = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false));
    v += lane_dpp<0x168>(v);        // row_xmask:8
    v += lane_dpp<0x164>(v);        // row_xmask:4
    v += lane_dpp<0x162>(v);        // row_xmask:2
    v += lane_dpp<0x161>(v);        // row_xmask:1
#endif
    return v;
}
__device__ __forceinline__ float warp_max_lanes(float v) {
#if defined(__gfx906__)
    v = fmaxf(v, lane_swizzle<0x401f>(v));
    v = fmaxf(v, lane_swizzle<0x201f>(v));
    v = fmaxf(v, lane_swizzle<0x101f>(v));
    v = fmaxf(v, lane_dpp<0x4e>(v));
    v = fmaxf(v, lane_dpp<0xb1>(v));
#else
    const int i = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false)));
    v = fmaxf(v, lane_dpp<0x168>(v));
    v = fmaxf(v, lane_dpp<0x164>(v));
    v = fmaxf(v, lane_dpp<0x162>(v));
    v = fmaxf(v, lane_dpp<0x161>(v));
#endif
    return v;
}
#else
constexpr bool kLaneSum = false;
__device__ __forceinline__ float warp_sum_lanes(float v) { return warp_sum_shfl(v); }
__device__ __forceinline__ float warp_max_lanes(float v) { return warp_max_shfl(v); }
#endif
__device__ __forceinline__ float warp_sum(float v) {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA)) && defined(__gfx906__)
    return warp_sum_lanes(v);
#else
    return warp_sum_shfl(v);
#endif
}
__device__ __forceinline__ float warp_max(float v) {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA)) && defined(__gfx906__)
    return warp_max_lanes(v);
#else
    return warp_max_shfl(v);
#endif
}
template<bool L> __device__ __forceinline__ float wsum(float v) { return L ? warp_sum_lanes(v) : warp_sum(v); }
template<bool L> __device__ __forceinline__ float wmax(float v) { return L ? warp_max_lanes(v) : warp_max(v); }
// block-wide sum; every thread gets the total.  sh: >= 32 floats.  blockDim % 32 == 0.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += sh[i];
    return t;
}
__device__ __forceinline__ float block_max(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < nw; ++i) t = fmaxf(t, sh[i]);
    return t;
}
// one q8_1 block from 32 values held one per lane (quantize.cu's arithmetic)
__device__ __forceinline__ void q8_1_store_warp(float v, block_q8_1* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    // the scale and the sum stay finite in FP16 (upstream #1448: an activation past ~8.3M overflowed the scale to inf,
    // and the dot products to NaN); below that nothing changes
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}
__device__ __forceinline__ float dsigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float((uint32_t) v << 16); }

// ---------------------------------------------------------------- llama.cpp vecdotq helpers
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }
// R3: get_int_b2's two 16-bit loads merged into one 32-bit load (same bytes, same value, little-endian).
// These blocks only ever sit 2-byte aligned, so the compiler will not merge the pair itself, and on this part the
// unmerged pair costs 11% of the kernel: the isolated IQ3_S gate/up at the engine's own geometry reads 90.1 GB/s
// with get_int_b2 against 99.9 with a 32-bit word (/tmp/guload.mu).  GGML's little-endian block layout makes
//     x16[2i] | x16[2i+1] << 16   ==   the 32-bit word at byte 4i
// so this is the same integer by construction; validated against get_int_b2 over the engine's own shapes.
__device__ __forceinline__ int get_int_b2_merged(const void* x, const int& i32) {
    int v;
    __builtin_memcpy(&v, (const uint8_t*) x + 4 * (size_t) i32, 4);
    return v;
}
__device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}
// R3: the same 16-entry codebook gather with the table as IMMEDIATE words instead of four loads.
// get_int_from_table_16 does 8 __byte_perm a call; this does 2 and touches no memory.  glmd_mv_dots.cuh's
// iq4nl_pack is the same expression, so the arithmetic is bit-identical and only the instruction count changes.
// IQ4_XS is 34 of Maya-L's 42 expert layers' down matrix, and the R63 ledger reads 20.4 GB/s for it against
// 118 GB/s for Q5_K's dot_q5_K (no table lookup) at bytes within 3.5% (427.8 vs 443.7 MB).
__device__ __forceinline__ int iq4nl_lut(int v, int shift) {
    const uint32_t q = ((uint32_t) v >> shift) & 0x0F0F0F0Fu;
    const uint32_t sel = (q & 0xFu) | ((q >> 4) & 0xF0u) | ((q >> 8) & 0xF00u) | ((q >> 12) & 0xF000u);
    const uint32_t lo = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, sel);
    const uint32_t hi = __byte_perm(0x26190D01u, 0x71594535u, sel);
    const uint32_t msk = ((q >> 3) & 0x01010101u) * 0xFFu;
    return (int) ((lo & ~msk) | (hi & msk));
}
__device__ __forceinline__ int2 iq4nl_16(const int& q4) {
    return make_int2(iq4nl_lut(q4, 0), iq4nl_lut(q4, 4));
}

__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
    const uint32_t* table32 = (const uint32_t*) table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// --- K quants (bq8_1 = the q8_1 blocks of this weight block's 256 values)
__device__ __forceinline__ float dot_q4_K(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_q4_K* bq4 = (const block_q4_K*) vbq + kbx;
    int v[2], u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = (const int*) (bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];
    const uint16_t* scales = (const uint16_t*) bq4->scales;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
#ifdef STRATA_USE_MUSA
        const unsigned wu0 = (unsigned) u[2 * i] ^ 0x80808080u;
        const unsigned wu1 = (unsigned) u[2 * i + 1] ^ 0x80808080u;
        const unsigned uv0 = (unsigned) v0i, uv1 = (unsigned) v1i;
        const int dot1 = (int) __dp4a(uv1, wu1, __dp4a(uv0, wu0, 0u)) -
                         128 * (int) __dp4a(uv0 + uv1, 0x01010101u, 0u);
        const int dot2 = (int) __dp4a(0x01010101u, wu1, __dp4a(0x01010101u, wu0, 0u)) - 1024;
#else
        const int dot1 = __dp4a(v1i, u[2 * i + 1], __dp4a(v0i, u[2 * i], 0));
        const int dot2 = __dp4a(0x01010101, u[2 * i + 1], __dp4a(0x01010101, u[2 * i], 0));
#endif
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(bq4->dm);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float dot_q5_K(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_q5_K* bq5 = (const block_q5_K*) vbq + kbx;
    int vl[2], vh[2], u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = (const int*) (bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*) (bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    const uint16_t* scales = (const uint16_t*) bq5->scales;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
#ifdef STRATA_USE_MUSA
        const unsigned wu0 = (unsigned) u[2 * i] ^ 0x80808080u;
        const unsigned wu1 = (unsigned) u[2 * i + 1] ^ 0x80808080u;
        const unsigned uv0 = (unsigned) v0i, uv1 = (unsigned) v1i;
        const int dot1 = (int) __dp4a(uv0, wu0, __dp4a(uv1, wu1, 0u)) -
                         128 * (int) __dp4a(uv0 + uv1, 0x01010101u, 0u);
        const int dot2 = (int) __dp4a(0x01010101u, wu0, __dp4a(0x01010101u, wu1, 0u)) - 1024;
#else
        const int dot1 = __dp4a(v0i, u[2 * i], __dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = __dp4a(0x01010101, u[2 * i], __dp4a(0x01010101, u[2 * i + 1], 0));
#endif
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(bq5->dm);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

// sm_60: Q6_K's integer steps as exact rewrites (the float expressions and their order untouched, so every sum is the
// generic form's bit for bit) - worth ~9% of the Q6_K GEMV once its loads stopped being the limit (mv_q6_p100_kernel):
//   q - 32 per byte, q in [0, 63]: (q + 0x60) ^ 0x80 never carries out of its byte - __vsubss4(q, 0x20202020) (which
//     never saturates there) in 2 instructions instead of its SIMD-in-word emulation;
//   dp4a * scale: |dp4a| <= 4 * 32 * 128 and |scale| <= 128 fit 16 bits - one mul.wide.s16 for the 32-bit multiply;
//   the product to float: |p| <= 2^21 < 2^22, so 0x4B400000 + p is the float 1.5 * 2^23 + p exactly and subtracting
//     1.5 * 2^23 is exact - an add and an FADD for the conversion (the same float as (float) p).
#if GLMF_SM60
__device__ __forceinline__ int q6_m32(int q) { return (q + 0x60606060) ^ (int) 0x80808080; }
__device__ __forceinline__ int mul_s16(int a, int b) {
    int r;
    asm("mul.wide.s16 %0, %1, %2;" : "=r"(r) : "h"((short) a), "h"((short) b));
    return r;
}
__device__ __forceinline__ float i2f_s22(int p) { return __int_as_float(p + 0x4B400000) - 12582912.0f; }
#endif

__device__ __forceinline__ float dot_q6_K(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_q6_K* w = (const block_q6_K*) vbq + kbx;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
#ifdef STRATA_USE_MUSA
    const int vl = get_int_b2_merged(w->ql, iqs);
    const int vh = get_int_b2_merged(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
#else
    const int vl = get_int_b2(w->ql, iqs);
    const int vh = get_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
#endif
    const int8_t* scales = w->scales + scale_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int u = ((const int*) bq8_1[bq8_offset + 2 * i].qs)[iqs % 8];
        const float d8 = __low2float(bq8_1[bq8_offset + 2 * i].ds);
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#if GLMF_SM60
        sumf += d8 * i2f_s22(mul_s16(__dp4a(q6_m32(vil | vih), u, 0), sc));
#elif defined(STRATA_USE_MUSA)
        const unsigned q = (unsigned) (vil | vih);
        const unsigned wu = (unsigned) u ^ 0x80808080u;
        const int sq = (int) ((q * 0x01010101u) >> 24);
        const int su = (int) __dp4a(wu, 0x01010101u, 0u);
        const int dot = (int) __dp4a(q, wu, 0u) - 128 * sq - 32 * su + 16384;
        sumf += d8 * (dot * sc);
#else
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8 * (__dp4a(vi, u, 0) * sc);
#endif
    }
    return __half2float(w->d) * sumf;
}

__device__ __forceinline__ float dot_q8_0(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_q8_0* w = (const block_q8_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#ifdef STRATA_USE_MUSA
        const int v = get_int_b2_merged(w->qs, iqs + i);
        const int u = ((const int*) bq8_1->qs)[iqs + i];
        const unsigned vu = (unsigned) v ^ 0x80808080u;
        const unsigned uu = (unsigned) u ^ 0x80808080u;
        sumi += (int) __dp4a(vu, uu, 0u) - 128 * (int) __dp4a(vu, 0x01010101u, 0u) -
                128 * (int) __dp4a(uu, 0x01010101u, 0u) + 65536;
#else
        const int v = get_int_b2(w->qs, iqs + i);
        const int u = ((const int*) bq8_1->qs)[iqs + i];
        sumi = __dp4a(v, u, sumi);
#endif
    }
    return __half2float(w->d) * __low2float(bq8_1->ds) * float(sumi);
}

// --- the same dots split in two for several activation columns: load() decodes this call's weights once, load_x()
// takes one column's values for the call once, dot() combines them - the arithmetic of dot_q8_0 / dot_q4_K / dot_q6_K,
// bit for bit
template<int T> struct DecW;
template<> struct DecW<8> {
    int v[2];
    float d;
    struct X {
        int u[2];
        float d8;
    };
    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs) {
        const block_q8_0* w = (const block_q8_0*) vbq + kbx;
        v[0] = get_int_b2(w->qs, iqs);
        v[1] = get_int_b2(w->qs, iqs + 1);
        d = __half2float(w->d);
    }
    __device__ __forceinline__ static X load_x(const block_q8_1* bq8_1, int iqs) {
        X x;
        x.u[0] = ((const int*) bq8_1->qs)[iqs];
        x.u[1] = ((const int*) bq8_1->qs)[iqs + 1];
        x.d8 = __low2float(bq8_1->ds);
        return x;
    }
    __device__ __forceinline__ float dot(const X& x) const {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) sumi = __dp4a(v[i], x.u[i], sumi);
        return d * x.d8 * float(sumi);
    }
};
template<> struct DecW<12> {
    int v0i[2], v1i[2];
    int sc[2], m[2];
    float2 dm;
    struct X {
        int u[4];
        int su[2];   // the sum of each half's 8 values (the dmin term's dot: the same for every row)
        float d8[2];
    };
    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs) {
        const block_q4_K* bq4 = (const block_q4_K*) vbq + kbx;
        const int off = 2 * ((iqs / 2) / 4), q = (iqs / 2) % 4;
        const int* ql = (const int*) (bq4->qs + 16 * off + 4 * q);
        const int v0 = ql[0], v1 = ql[4];
        const uint16_t* scales = (const uint16_t*) bq4->scales;
        const int j = off / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        uint16_t aux[2];
        aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* scb = (const uint8_t*) aux;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            v0i[i] = (v0 >> (4 * i)) & 0x0f0f0f0f;
            v1i[i] = (v1 >> (4 * i)) & 0x0f0f0f0f;
            sc[i] = scb[i];
            m[i] = scb[2 + i];
        }
        dm = __half22float2(bq4->dm);
    }
    // a column's values for the call: the same q8_1 ints for every row of the k step (they depend on iqs only)
    __device__ __forceinline__ static X load_x(const block_q8_1* bq8_1, int iqs) {
        X x;
        const int o = 2 * ((iqs / 2) / 4), qq = (iqs / 2) % 4;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1* bq8i = bq8_1 + o + i;
            x.d8[i] = __low2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + qq;
            x.u[2 * i] = q8[0];
            x.u[2 * i + 1] = q8[4];
            x.su[i] = __dp4a(0x01010101, x.u[2 * i + 1], __dp4a(0x01010101, x.u[2 * i], 0));
        }
        return x;
    }
    __device__ __forceinline__ float dot(const X& x) const {
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u0 = x.u[2 * i], u1 = x.u[2 * i + 1];
            const int dot1 = __dp4a(v1i[i], u1, __dp4a(v0i[i], u0, 0));
            sumf_d += x.d8[i] * (dot1 * sc[i]);
            sumf_m += x.d8[i] * (x.su[i] * m[i]);
        }
        return dm.x * sumf_d - dm.y * sumf_m;
    }
};
template<> struct DecW<14> {
    int vi[2], sc[2];
    float d;
    struct X {
        int u[2];
        float d8[2];
    };
    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs) {
        const block_q6_K* w = (const block_q6_K*) vbq + kbx;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        const int vl = get_int_b2(w->ql, iqs);
        const int vh = get_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        const int8_t* scales = w->scales + scale_offset;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sc[i] = scales[4 * i];
            const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#if GLMF_SM60
            vi[i] = q6_m32(vil | vih);   // (dot_q6_K's sm_60 rewrites)
#else
            vi[i] = __vsubss4(vil | vih, 0x20202020);
#endif
        }
        d = __half2float(w->d);
    }
    __device__ __forceinline__ static X load_x(const block_q8_1* bq8_1, int iqs) {
        X x;
        const int o = 4 * (iqs / 16) + (iqs % 16) / 8, qq = iqs % 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.u[i] = ((const int*) bq8_1[o + 2 * i].qs)[qq];
            x.d8[i] = __low2float(bq8_1[o + 2 * i].ds);
        }
        return x;
    }
    __device__ __forceinline__ float dot(const X& x) const {
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#if GLMF_SM60
            sumf += x.d8[i] * i2f_s22(mul_s16(__dp4a(vi[i], x.u[i], 0), sc[i]));
#else
            sumf += x.d8[i] * (__dp4a(vi[i], x.u[i], 0) * sc[i]);
#endif
        return d * sumf;
    }
};

// --- i-quants (iq_kernels.cu's transcriptions)
// --- Q2_K / Q3_K (the NextN block's experts): llama.cpp's vec_dot_q2_K_q8_1 / vec_dot_q3_K_q8_1, VDR 1 - 16 calls per
// 256-block, call iqs reading int (iqs % 8) of the 4 q8_1 blocks 4 * (iqs / 8) .. + 3
__device__ __forceinline__ float dot_q2_K(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_q2_K* b = (const block_q2_K*) vbq + kbx;
    const int bq8_offset = 4 * (iqs / 8);
    const uint8_t* scales = b->scales + (iqs - iqs % 8 + (iqs % 8) / 4);
    const int v = get_int_b4(b->qs, iqs);
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const block_q8_1* q8 = bq8_1 + bq8_offset + i;
        const int u = get_int_b4(q8->qs, iqs % 8);
        const float d8 = __low2float(q8->ds);
        const int sc = scales[2 * i];
        const int vi = (v >> (2 * i)) & 0x03030303;
        sumf_d += d8 * (__dp4a(vi, u, 0) * (sc & 0xF));
        int m = sc >> 4;
        m |= m << 8;
        m |= m << 16;
        sumf_m += d8 * __dp4a(m, u, 0);
    }
    const float2 dm = __half22float2(b->dm);
    return dm.x * sumf_d - dm.y * sumf_m;
}
__device__ __forceinline__ float dot_q3_K(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_q3_K* b = (const block_q3_K*) vbq + kbx;
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = __half2float(b->d);
    const int vl = get_int_b2(b->qs, iqs);
    const int vh = ~get_int_b2(b->hmask, iqs % 8) >> bq8_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const block_q8_1* q8 = bq8_1 + bq8_offset + i;
        const int u = get_int_b4(q8->qs, iqs % 8);
        const float d8 = __low2float(q8->ds);
        const int isc = scale_offset + 2 * i;
        const int sc_low = (b->scales[isc % 8] >> (4 * (isc / 8))) & 0xF;
        const int sc_high = ((b->scales[8 + isc % 4] >> (2 * (isc / 4))) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        sumf += d8 * (__dp4a((int) __vsubss4(vil, vih), u, 0) * sc);
    }
    return d * sumf;
}
__device__ __forceinline__ float dot_iq2_xxs(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xxs_grid)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = __dp4a(grid0, u0, sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = __dp4a(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}
__device__ __forceinline__ float dot_iq3_xxs(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = __dp4a(grid_l, u0, sumi);
        sumi = __dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}
__device__ __forceinline__ float dot_iq1_s(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = __dp4a(grid0, u0, sumi);
        sumi = __dp4a(grid1, u1, sumi);
    }
    const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    const float2 ds = __half22float2(bq8_1[iqs].ds);
    return d1q * (ds.x * sumi + ds.y * delta);
}
__device__ __forceinline__ float dot_iq4_xs(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = iq4nl_16(aux_q4);
        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = __dp4a(v.x, u0, sumi);
        sumi = __dp4a(v.y, u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds);
    return d * sumi;
}

// qk = values per block, ipb = dot calls per block, step = iqs stride, bytes = block bytes
template<int T> struct F;
template<> struct F<12> { static constexpr int qk = 256, ipb = 16, step = 2, bytes = sizeof(block_q4_K);
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_q4_K(v, y, kbx, iqs); } };
template<> struct F<13> { static constexpr int qk = 256, ipb = 16, step = 2, bytes = sizeof(block_q5_K);
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_q5_K(v, y, kbx, iqs); } };
template<> struct F<14> { static constexpr int qk = 256, ipb = 32, step = 1, bytes = sizeof(block_q6_K);
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_q6_K(v, y, kbx, iqs); } };
template<> struct F<8> { static constexpr int qk = 32, ipb = 4, step = 2, bytes = sizeof(block_q8_0);
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_q8_0(v, y, kbx, iqs); } };
template<> struct F<16> { static constexpr int qk = 256, ipb = 8, step = 2, bytes = sizeof(block_iq2_xxs);
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_iq2_xxs(v, y, kbx, iqs); } };
template<> struct F<18> { static constexpr int qk = 256, ipb = 8, step = 2, bytes = sizeof(block_iq3_xxs);
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_iq3_xxs(v, y, kbx, iqs); } };
template<> struct F<19> { static constexpr int qk = 256, ipb = 8, step = 1, bytes = sizeof(block_iq1_s);
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_iq1_s(v, y, kbx, iqs); } };
template<> struct F<10> { static constexpr int qk = 256, ipb = 16, step = 1, bytes = sizeof(block_q2_K);
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_q2_K(v, y, kbx, iqs); } };
template<> struct F<11> { static constexpr int qk = 256, ipb = 16, step = 1, bytes = sizeof(block_q3_K);
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_q3_K(v, y, kbx, iqs); } };
template<> struct F<23> { static constexpr int qk = 256, ipb = 8, step = 4, bytes = sizeof(block_iq4_xs);
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_iq4_xs(v, y, kbx, iqs); } };

// one row against one q8_1 activation, the whole warp (lane-strided calls)
template<int T>
__device__ __forceinline__ float row_dot(const uint8_t* row, const block_q8_1* x, int n_in, int lane) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
    float s = 0.0f;
    for (int k = lane; k < nb * Fm::ipb; k += 32) {
        const int kbx = k / Fm::ipb, iqs = Fm::step * (k % Fm::ipb);
        s += Fm::dot(row, x + kbx * (Fm::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}
__device__ __forceinline__ float row_dot_f32(const float* row, const float* x, int n_in, int lane) {
    float s = 0.0f;
    const float4* r4 = (const float4*) row;
    const float4* x4 = (const float4*) x;
    for (int k = lane; k < n_in / 4; k += 32) {
        const float4 a = r4[k], b = x4[k];
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return warp_sum(s);
}
__device__ __forceinline__ float row_dot_bf16(const uint16_t* row, const float* x, int n_in, int lane) {
    float s = 0.0f;
    const uint4* r8 = (const uint4*) row;
    const float4* x4 = (const float4*) x;
    for (int k = lane; k < n_in / 8; k += 32) {
        const uint4 w = r8[k];
        const float4 a = x4[2 * k], b = x4[2 * k + 1];
        s += __uint_as_float(w.x << 16) * a.x + __uint_as_float(w.x & 0xffff0000u) * a.y +
             __uint_as_float(w.y << 16) * a.z + __uint_as_float(w.y & 0xffff0000u) * a.w +
             __uint_as_float(w.z << 16) * b.x + __uint_as_float(w.z & 0xffff0000u) * b.y +
             __uint_as_float(w.w << 16) * b.z + __uint_as_float(w.w & 0xffff0000u) * b.w;
    }
    return warp_sum(s);
}

template<int T>
__device__ __forceinline__ size_t rbytes(int n_in) { return (size_t) (n_in / F<T>::qk) * F<T>::bytes; }

// ---- the same i-quant dots with the codebook in SHARED memory (the expert kernels): the grid lookups are
// scattered across the 32 lanes, and from global memory every one of them replays through L1
__device__ __forceinline__ float dot_iq1_s_t(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs,
                                             const uint32_t* tab) {
    const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = tab[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = __dp4a(grid0, u0, sumi);
        sumi = __dp4a(grid1, u1, sumi);
    }
    const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    const float2 ds = __half22float2(bq8_1[iqs].ds);
    return d1q * (ds.x * sumi + ds.y * delta);
}
__device__ __forceinline__ float dot_iq2_xxs_t(const void* vbq, const block_q8_1* bq8_1, const int& kbx,
                                               const int& iqs, const uint32_t* tab) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) tab)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = __dp4a(grid0, u0, sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = __dp4a(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}
__device__ __forceinline__ float dot_iq3_xxs_t(const void* vbq, const block_q8_1* bq8_1, const int& kbx,
                                               const int& iqs, const uint32_t* tab) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = __dp4a(grid_l, u0, sumi);
        sumi = __dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}
template<int T> __device__ __forceinline__ float dot_t(const void* v, const block_q8_1* y, int kbx, int iqs,
                                                       const uint32_t* tab);
template<> __device__ __forceinline__ float dot_t<19>(const void* v, const block_q8_1* y, int kbx, int iqs, const uint32_t* tab) { return dot_iq1_s_t(v, y, kbx, iqs, tab); }
template<> __device__ __forceinline__ float dot_t<16>(const void* v, const block_q8_1* y, int kbx, int iqs, const uint32_t* tab) { return dot_iq2_xxs_t(v, y, kbx, iqs, tab); }
template<> __device__ __forceinline__ float dot_t<18>(const void* v, const block_q8_1* y, int kbx, int iqs, const uint32_t* tab) { return dot_iq3_xxs_t(v, y, kbx, iqs, tab); }
template<> __device__ __forceinline__ float dot_t<23>(const void* v, const block_q8_1* y, int kbx, int iqs, const uint32_t*) { return dot_iq4_xs(v, y, kbx, iqs); }
// u32 words of the type's codebook (0 = none needed)
template<int T> struct TabWords { static constexpr int n = 0; };
template<> struct TabWords<19> { static constexpr int n = 2048; };
template<> struct TabWords<16> { static constexpr int n = 512; };
template<> struct TabWords<18> { static constexpr int n = 256; };
template<> struct TabWords<17> { static constexpr int n = 1024; };
template<> struct TabWords<22> { static constexpr int n = 2048; };
template<> struct TabWords<21> { static constexpr int n = 512; };
template<> struct TabWords<29> { static constexpr int n = 2048; };
// R2 (2026-11-23): IQ4_XS's codebook in SHARED memory.  iq4nl_lut expands a nibble-pair with two __byte_perm, and on
// this part (MUSA mp_22, MTT S4000) __byte_perm issues at 19.96 G expansions/s a card while four shared-byte loads
// with three shifts do 105.96 G/s - measured, /tmp/alutest.mu, two blocks a SM.  moe_down type 23 is 34 of Maya-L's
// 42 layers' down matrix and its call is ALU-bound, not bandwidth-bound: the same reads with the dequant removed run
// 537.5 GB/s against the shipped 50.7 GB/s, and the codebook alone (no dots) is 63.5 GB/s.  With the codebook moved
// to shared memory the engine's own moe_down type 23 falls 0.759 -> 0.362 ms (47.0 -> 98.4 GB/s, 2.10x), and on
// Maya-L at 32K ctx + 32K out decode goes 64.29 -> 57.41 ms/token (15.55 -> 17.42 tok/s), prefill flat.
// Output is bit-identical: same dot order, the same 16 bytes, checked over 32 768 outputs of the real dw<23>
// (/tmp/lutfinal.mu) and over 8.4 M expansions of the table itself (/tmp/lutcheck2.mu).  Entries are kvalues_iq4nl
// zero-extended, one byte each, so the shifts cannot drag a sign in.
// R4: 256 entries, one a qs BYTE, holding both of that byte's nibble values as a 16-bit pair.  iq4nl_lut_smem
// gathers ONE BYTE of each entry (four shared loads per 32-bit qs word), so a 16-entry table costs 2.0 loads a
// value; the pair form needs one load a byte, 4 a word for the same 8 values (1.0 a load a value).  Isolated at
// moe_down's own shape (grid 4096, 8 warps, 1 row a warp, 35.7 MB): 0.379 -> 0.310 ms, 94.0 -> 115.2 GB/s
// (/tmp/r4_moe_alu.mu).  Bit-identical: the same 32-bit words, checked over every 32-bit qs input and over the
// real dw<23> in situ on 20 000 blocks x 8 iqs = 160 000 dots, 0 differing (/tmp/r4_check.mu).
template<> struct TabWords<23> { static constexpr int n = 256; };
template<int T>
__device__ __forceinline__ void load_tab(uint32_t* s_tab) {
    const uint32_t* src = T == 19 || T == 29 ? (const uint32_t*) iq1s_grid_gpu
                          : T == 16 ? (const uint32_t*) iq2xxs_grid
                          : T == 18 ? (const uint32_t*) iq3xxs_grid
                          : T == 17 ? (const uint32_t*) iq2xs_grid
                          : T == 22 ? (const uint32_t*) iq2s_grid
                          : T == 21 ? (const uint32_t*) iq3s_grid : nullptr;
    if constexpr (T == 23) {
        // R4: entry b holds kv[b & 15] in its low byte and kv[b >> 4] in byte 1 - the two codebook values of the
        // qs byte that indexes it.  Zero-extended (not sign-extended: the dot multiplies a packed byte lane, and
        // iq4nl_lut's immediates carry the same 0x81/0x98/... bytes), same rule as R2's single-entry table.
        const int8_t* kv = kvalues_iq4nl;
#ifdef STRATA_USE_MUSA
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            const uint32_t u0 = (uint32_t) ((uint8_t) kv[i & 15] ^ 0x80u);
            const uint32_t u1 = (uint32_t) ((uint8_t) kv[(i >> 4) & 15] ^ 0x80u);
            s_tab[i] = u0 | (u1 << 8);
        }
#else
        for (int i = threadIdx.x; i < 256; i += blockDim.x)
            s_tab[i] = (uint32_t) (uint8_t) kv[i & 15] | ((uint32_t) (uint8_t) kv[(i >> 4) & 15] << 8);
#endif
        return;
    }
    for (int i = threadIdx.x; i < TabWords<T>::n; i += blockDim.x) s_tab[i] = src[i];
}
// the shared-memory form of iq4nl_lut: a nibble-pair's four bytes gathered from the 16-entry table above.
// Bit-identical to iq4nl_lut (checked over every input slice, /tmp/lutcheck2.mu), fewer issued instructions.
__device__ __forceinline__ int iq4nl_lut_smem(int v, int shift, const uint32_t* tab) {
    const uint32_t q = ((uint32_t) v >> shift) & 0x0F0F0F0Fu;
    return (int) (tab[q & 0xFu] | (tab[(q >> 8) & 0xFu] << 8) | (tab[(q >> 16) & 0xFu] << 16) |
                  (tab[(q >> 24) & 0xFu] << 24));
}
__device__ __forceinline__ int2 iq4nl_16_smem(const int& q4, const uint32_t* tab) {
    return make_int2(iq4nl_lut_smem(q4, 0, tab), iq4nl_lut_smem(q4, 4, tab));
}
// R4: the same eight values from the 256-entry pair table: four shared loads a 32-bit qs word instead of eight.
// Entry b = kv[b & 15] | kv[b >> 4] << 8, so byte i of the result is kv[b_i & 15] in the low half (shift 0) and
// kv[b_i >> 4] in the high half (shift 4) - each lookup contributes one of its two bytes to each.  Result is the
// same two 32-bit words iq4nl_16_smem returns (/tmp/r4_check.mu, 1 048 576 words + 160 000 in-situ dots, 0 differ).
__device__ __forceinline__ int2 iq4nl_16_pair(const int& q4, const uint32_t* pt) {
    const uint32_t w = (uint32_t) q4;
    const uint32_t t0 = pt[(w >> 0) & 0xFFu], t1 = pt[(w >> 8) & 0xFFu];
    const uint32_t t2 = pt[(w >> 16) & 0xFFu], t3 = pt[(w >> 24) & 0xFFu];
    const uint32_t lo = (t0 & 0xFFu) | ((t1 & 0xFFu) << 8) | ((t2 & 0xFFu) << 16) | ((t3 & 0xFFu) << 24);
    const uint32_t hi = (t0 >> 8) | (t1 & 0xFF00u) | ((t2 & 0xFF00u) << 8) | ((t3 & 0xFF00u) << 16);
    return make_int2((int) lo, (int) hi);
}
// ---- the activation half of a dot, loaded ONCE and reused across rows: every i-quant call k reads exactly one
// q8_1 block (index kbx * qk/32 + k % ipb) and all 8 of its ints
struct XV {
    int u[8];
    int su[8];      // (SU) each word's four unsigned bytes summed: S(x^0x80808080), for dp4a_bias
    unsigned wu[8]; // (SU_U) x^0x80808080u for single-instruction __musa_dot8_u32
    unsigned wp[8]; // (PACK_IQ4) interleaved [lo0,hi0,lo1,hi1] for 2-op IQ4_XS pair dot
    int sw;         // (SU_U || PACK_IQ4) total sum of all 32 unsigned bytes of x^0x80808080u
    float d, s;
};
// SU: also the unsigned-byte sums the bias form of a signed dot needs (IQ2_XXS only; the other types read only u)
template<bool SU = false, bool SU_U = false, bool PACK_IQ4 = false>
__device__ __forceinline__ XV load_xv(const block_q8_1* xb) {
    XV v;
    const int* q = (const int*) xb->qs;
#pragma unroll
    for (int i = 0; i < 8; ++i) v.u[i] = q[i];
    if constexpr (SU) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v.su[i] = (int) __dp4a((unsigned) q[i] ^ 0x80808080u, 0x01010101u, 0u);
    }
    if constexpr (PACK_IQ4) {
        unsigned sw = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned a = (unsigned) q[j] ^ 0x80808080u;
            const unsigned b = (unsigned) q[j + 4] ^ 0x80808080u;
            sw = __dp4a(a, 0x01010101u, sw);
            sw = __dp4a(b, 0x01010101u, sw);
            v.wp[2 * j + 0] = (a & 0xFFu) | ((b & 0xFFu) << 8) | ((a & 0xFF00u) << 8) | ((b & 0xFF00u) << 16);
            v.wp[2 * j + 1] = ((a >> 16) & 0xFFu) | (((b >> 16) & 0xFFu) << 8) | ((a >> 8) & 0xFF0000u) | (b & 0xFF000000u);
        }
        v.sw = (int) sw;
    } else if constexpr (SU_U) {
        unsigned sw = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned w = (unsigned) q[i] ^ 0x80808080u;
            v.wu[i] = w;
            sw = __dp4a(w, 0x01010101u, sw);
        }
        v.sw = (int) sw;
    }
    const float2 ds = __half22float2(xb->ds);
    v.d = ds.x;
    v.s = ds.y;
    return v;
}
// the signed bytes a and b on this device: __dp4a(int) builds an int4 (4 extracts + 4 sign extends) and then DOT8.
// __dp4a(unsigned) hands the two words to DOT8 directly.  s(v) = u(v) - 128 a byte, so
//   sum s(a)s(b) = dot_u(a^0x80, b^0x80) - 128*S(a^0x80) - 128*S(b^0x80) + 65536
// (xor flips the sign bit, no carry between bytes).  S(b^0x80) is a row's own business (SU above), S(a^0x80) is one
// more word dot.  All integer: the same int32, bit for bit (R55 verified 0 of 49152 mismatches).
__device__ __forceinline__ int dp4a_bias(unsigned a, unsigned b, int sxu) {
    const unsigned au = a ^ 0x80808080u;
    return (int) __dp4a(au, b ^ 0x80808080u, 0u) - 128 * (int) __dp4a(au, 0x01010101u, 0u) - 128 * sxu + 65536;
}
template<int T> __device__ __forceinline__ float dw(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab);
template<> __device__ __forceinline__ float dw<19>(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab) {
    const block_iq1_s* bq1 = (const block_iq1_s*) row + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = tab[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        sumi = __dp4a((grid >> 0) & 0x0F0F0F0F, x.u[l0 + 0], sumi);
        sumi = __dp4a((grid >> 4) & 0x0F0F0F0F, x.u[l0 + 1], sumi);
    }
    const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    return d1q * (x.d * sumi + x.s * delta);
}
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
// Fast bit-parallel sign expansion for HIP (gfx906/gfx11/gfx12) where __vcmpne4/__vsub4 are software-emulated.
// Every IQ2/IQ3 grid byte is nonzero and <= 62, so two's-complement negation uses a whole-word add without carries.
__device__ __forceinline__ uint4 hip_fast_signs(unsigned b, bool parity) {
    b &= parity ? 127u : 255u;
    if (parity) b |= (__popc(b) & 1u) << 7;
    const unsigned lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    const unsigned hi = ((((b >> 4) & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return make_uint4(lo * 255u, lo, hi * 255u, hi);
}
#endif
template<> __device__ __forceinline__ float dw<16>(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) row + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) tab)[aux8[k0 / 2]];
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
        const uint4 sgn = hip_fast_signs(aux32 >> (7 * k0 / 2), true);
        sumi = __dp4a((int) ((grid_pos.x ^ sgn.x) + sgn.y), x.u[k0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ sgn.z) + sgn.w), x.u[k0 + 1], sumi);
#else
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        sumi = __dp4a((int) __vsub4(grid_pos.x ^ signs0, signs0), x.u[k0 + 0], sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        sumi = __dp4a((int) __vsub4(grid_pos.y ^ signs1, signs1), x.u[k0 + 1], sumi);
#endif
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    return __half2float(bq2->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dw<18>(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
        const uint4 sgn = hip_fast_signs(aux32 >> (7 * l0 / 2), true);
        sumi = __dp4a((int) ((grid_pos.x ^ sgn.x) + sgn.y), x.u[l0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ sgn.z) + sgn.w), x.u[l0 + 1], sumi);
#else
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        sumi = __dp4a((int) __vsub4(grid_pos.x ^ signs0, signs0), x.u[l0 + 0], sumi);
        sumi = __dp4a((int) __vsub4(grid_pos.y ^ signs1, signs1), x.u[l0 + 1], sumi);
#endif
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    return __half2float(bq3->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dw<23>(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) row + kbx;
    int sumi = 0;
#ifdef STRATA_USE_MUSA
    if (tab != nullptr) {
        unsigned sum_ab = 0u, sum_a = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t w = (uint32_t) get_int_b4(bq4->qs, iqs + j);
            const uint32_t p0 = tab[(w >> 0) & 0xFFu] | (tab[(w >> 8) & 0xFFu] << 16);
            const uint32_t p1 = tab[(w >> 16) & 0xFFu] | (tab[(w >> 24) & 0xFFu] << 16);
            sum_ab = __dp4a(p0, x.wp[2 * j + 0], sum_ab);
            sum_ab = __dp4a(p1, x.wp[2 * j + 1], sum_ab);
            sum_a  = __dp4a(p0, 0x01010101u, sum_a);
            sum_a  = __dp4a(p1, 0x01010101u, sum_a);
        }
        sumi = (int) sum_ab - 128 * (int) sum_a - 128 * x.sw + 524288;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
            const int2 v = iq4nl_16(aux_q4);
            sumi = __dp4a(v.x, x.u[j + 0], sumi);
            sumi = __dp4a(v.y, x.u[j + 4], sumi);
        }
    }
#else
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = tab != nullptr ? iq4nl_16_pair(aux_q4, tab) : iq4nl_16(aux_q4);
        sumi = __dp4a(v.x, x.u[j + 0], sumi);
        sumi = __dp4a(v.y, x.u[j + 4], sumi);
    }
#endif
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    return __half2float(bq4->d) * x.d * sumi;
}
// ---- the other i-quants of the Maya quants (docs/QUANT-PLAN.md): vecdotq's IQ2_XS, IQ2_S, IQ3_S and IQ1_M (the
// expressions iq_kernels.cu transcribes) in the same activation-preloaded, table-in-shared-memory form
template<> __device__ __forceinline__ float dw<17>(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) row + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) tab)[q2[l0 / 2] & 0x1FF];
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
        const uint4 sgn = hip_fast_signs(q2[l0 / 2] >> 9, true);
        const int grid_l = (int) ((grid_pos.x ^ sgn.x) + sgn.y);
        const int grid_h = (int) ((grid_pos.y ^ sgn.z) + sgn.w);
#else
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
#endif
        if (l0 < 4) {
            sumi0 = __dp4a(grid_l, x.u[l0 + 0], sumi0);
            sumi0 = __dp4a(grid_h, x.u[l0 + 1], sumi0);
        } else {
            sumi1 = __dp4a(grid_l, x.u[l0 + 0], sumi1);
            sumi1 = __dp4a(grid_h, x.u[l0 + 1], sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return __half2float(bq2->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dw<22>(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab) {
    const block_iq2_s* bq2 = (const block_iq2_s*) row + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) tab)[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
        const uint4 sgn = hip_fast_signs(signs_packed_8[l0 / 2], false);
        const int grid_l = (int) ((grid_pos.x ^ sgn.x) + sgn.y);
        const int grid_h = (int) ((grid_pos.y ^ sgn.z) + sgn.w);
#else
        const int signs0 =
            __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 =
            __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
#endif
        if (l0 < 4) {
            sumi0 = __dp4a(grid_l, x.u[l0 + 0], sumi0);
            sumi0 = __dp4a(grid_h, x.u[l0 + 1], sumi0);
        } else {
            sumi1 = __dp4a(grid_l, x.u[l0 + 0], sumi1);
            sumi1 = __dp4a(grid_h, x.u[l0 + 1], sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return __half2float(bq2->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dw<21>(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab) {
    const block_iq3_s* bq3 = (const block_iq3_s*) row + kbx;
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    // R3: one 32-bit word a half instead of get_int_b2's two 16-bit loads (get_int_b2_merged).  These blocks
    // are only 2-byte aligned, so the compiler never merges the pair; on this part the unmerged pair costs
    // 11% of the kernel: the isolated IQ3_S gate/up at the engine's own geometry reads 90.1 GB/s through
    // get_int_b2 against 99.9 through one 32-bit word (/tmp/guload.mu, 32 warps x 1 row a warp, grid (64,8)).
    // Same integer, not an approximation: GGML's little-endian block layout makes
    //     x16[2i] | x16[2i+1] << 16   ==   the 32-bit word at byte 4i.
    const int2 qs_packed = make_int2(get_int_b2_merged(bq3->qs, iqs + 0), get_int_b2_merged(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2_merged(bq3->signs, iqs / 2);
#else
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
#endif
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(tab[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)], tab[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
        const uint4 sgn = hip_fast_signs(signs_packed_8[l0 / 2], false);
        const int grid_l = (int) ((grid_pos.x ^ sgn.x) + sgn.y);
        const int grid_h = (int) ((grid_pos.y ^ sgn.z) + sgn.w);
#else
        const int signs0 =
            __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 =
            __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
#endif
        sumi = __dp4a(grid_l, x.u[l0 + 0], sumi);
        sumi = __dp4a(grid_h, x.u[l0 + 1], sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    return __half2float(bq3->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dw<29>(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab) {
    const block_iq1_m* bq1 = (const block_iq1_m*) row + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const int grid = tab[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        sumi[l0 / 4] = __dp4a((grid >> 0) & 0x0F0F0F0F, x.u[l0 + 0], sumi[l0 / 4]);
        sumi[l0 / 4] = __dp4a((grid >> 4) & 0x0F0F0F0F, x.u[l0 + 1], sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = __dp4a(x.u[l0 + 0], 0x01010101, sumy);
        sumy = __dp4a(x.u[l0 + 1], 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*) bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * x.d;
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}
// sm_60: the routed experts' i-quant sign decode through a table in shared memory (moe_gate_up_kernel /
// moe_down_kernel).  dw<T> spreads a sign byte's bits over the four bytes with __vcmpne4 and negates with __vsub4 -
// two SIMD-in-word ops that sm_60 emulates in ~10 instructions each.  The table holds each sign byte's byte masks
// for its low and high four bits (0xff where the value is negated); (g ^ m) + (m & 0x01010101) is __vsub4(g ^ m, m)
// because every IQ2_S / IQ3_XXS / IQ3_S grid byte is nonzero (negating a nonzero byte never carries into the next) -
// the same bytes, so the same sums.  IQ3_XXS: 7 sign bits + their parity (unpack_ksigns), 128 entries; IQ2_S /
// IQ3_S: the sign byte, 256.  On a PH402 die (8 experts, the decode shapes): IQ2_S gate/up 312 -> 273 us, IQ3_XXS
// down 167 -> 156, IQ3_S down 195 -> 185; IQ2_S keeps the two masks (the +1s by an AND: less shared-memory traffic,
// faster for it), IQ3_* the masks with their +1s.
template<int T> constexpr bool sm60_sign_on = GLMF_SM60 && (T == 18 || T == 21 || T == 22);
// R3: the same 256-entry sign table, used ON MUSA.  hip_fast_signs expands a sign byte in 4 multiplies; a table
// lookup is one shared load.  The engine already had this path (dws<T> / sm60_sign) but it is compiled only for
// the cc-6.0 emulation, which is 0 here, so the shipped MUSA experts never used it.  Measured on the isolated
// IQ3_S gate/up at the engine's own geometry: 99.6 -> 110.0 GB/s (/tmp/gusign.mu, 32 warps, grid (64,8), 57.7 MB).
// The table is the same function of the same sign byte, so the dot is bit-identical (checked in /tmp/signfix.mu).
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
template<int T> constexpr bool sign_tab_on = (T == 21);
#else
template<int T> constexpr bool sign_tab_on = false;
#endif
template<int T> constexpr int sm60_sign_n = T == 18 ? 128 : 256;
template<int T> constexpr int sm60_sign_w = T == 22 ? 2 : 4;   // u32 words an entry
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
// R3: dw<21> through the 256-entry sign table.  Same bytes as dw<21>: the table holds, for a sign byte, the byte
// masks (0xff where negated) and their 0x01010101 low bits, so (g ^ m) + (m & 0x01010101) is __vsub4(g ^ m, m) -
// IQ3_S's grid bytes are all nonzero, so negating never carries between bytes.  The table is filled by
// load_signs<T> (the LUT form already in this file), so nothing new is computed.
// The table is filled by the SAME expansion the direct path uses, so the two cannot disagree: hip_fast_signs is
// the shipped form, and 256 lookups of it are exactly the 256 sign bytes.
__device__ __forceinline__ void load_sign_tab21(uint4* t) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint4 s = hip_fast_signs((unsigned) i, false);
#ifdef STRATA_USE_MUSA
        s.x = (s.x & 0x1F1F1F1Fu) ^ 0x10101010u;
        s.z = (s.z & 0x1F1F1F1Fu) ^ 0x10101010u;
#endif
        t[i] = s;
    }
}
template<int T> __device__ __forceinline__ float dw_tab(const uint8_t* row, int kbx, int iqs, const XV& x,
                                                        const uint32_t* tab, const uint4* st);
template<> __device__ __forceinline__ float dw_tab<21>(const uint8_t* row, int kbx, int iqs, const XV& x,
                                                       const uint32_t* tab, const uint4* st) {
    const block_iq3_s* bq3 = (const block_iq3_s*) row + kbx;
    const int2 qs_packed = make_int2(get_int_b2_merged(bq3->qs, iqs + 0), get_int_b2_merged(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2_merged(bq3->signs, iqs / 2);
    const uint8_t* sp8 = (const uint8_t*) &signs_packed_32;
#ifdef STRATA_USE_MUSA
    unsigned sum_ab = 0u, sum_a4 = 0u;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(tab[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                        tab[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const uint4 sgn = st[sp8[l0 / 2]];
        const unsigned al = ((unsigned) grid_pos.x ^ sgn.x) + sgn.y;
        const unsigned ah = ((unsigned) grid_pos.y ^ sgn.z) + sgn.w;
        sum_ab = __dp4a(al, x.wu[l0 + 0], sum_ab);
        sum_ab = __dp4a(ah, x.wu[l0 + 1], sum_ab);
        sum_a4 += al + ah;
    }
    const unsigned sum_a = __dp4a(sum_a4, 0x01010101u, 0u);
    int sumi = (int) sum_ab - 128 * (int) sum_a - 16 * x.sw + 65536;
#else
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(tab[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                        tab[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const uint4 sgn = st[sp8[l0 / 2]];
        sumi = __dp4a((int) ((grid_pos.x ^ sgn.x) + sgn.y), x.u[l0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ sgn.z) + sgn.w), x.u[l0 + 1], sumi);
    }
#endif
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    return __half2float(bq3->d) * x.d * sumi;
}
// R75: one IQ3_S block (110 B) to its 262-byte expanded form - d, 256 signed int8, scales.  Lossless: the bytes
// written are the codebook's values with the block's own sign bits applied, and d / the scales are copied as they
// are.  One thread per block: a 9.5 MB expert is 4096 blocks, so an expert takes a few launches' worth of threads.
__global__ void iq3_expand_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int nb) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const uint8_t* p = src + (size_t) b * 110;
    uint8_t* q = dst + (size_t) b * 262;
    q[0] = p[0];
    q[1] = p[1];
    for (int i = 0; i < 4; ++i) q[258 + i] = p[106 + i];
    for (int k = 0; k < 64; ++k) {
        const int idx = (int) p[2 + k] | (((p[66 + k / 8] >> (k % 8)) & 1) << 8);
        const uint32_t g = iq3s_grid[idx];
        for (int j = 0; j < 4; ++j) {
            const int pos = 4 * k + j;
            const int val = (int) ((g >> (8 * j)) & 0xffu);
            q[2 + pos] = (p[74 + pos / 8] & (1 << (pos % 8))) ? (uint8_t) (-val) : (uint8_t) val;
        }
    }
}

// R75: the 262-byte expanded IQ3_S layout - d(2) + 256 signed int8 + scales(4) per 256 values.  The unpacking is
// one ld32 per four values: no codebook lookup, no sign expansion.  Lossless: d and the scales are the original
// bytes, so a row's integer sum and its float value are the packed path's bit for bit (tools/experiments/
// iq3_lossless checked 4194304 groups and 32768 floats).
template<int NR>
__device__ __forceinline__ void rows_dot_exp21(const uint8_t* const* rows, const block_q8_1* x, int n_in, int lane,
                                               float* s) {
    float acc[NR] = {};
    const int ng = n_in / 32;
    for (int k = lane; k < ng; k += 32) {
        const XV xv = load_xv<false>(x + k);
        const int ib = k % 8;                       // the 32-value group inside its 256-value block
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const uint8_t* p = rows[r] + (size_t) (k / 8) * 262;
            int sumi = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t q = *(const uint32_t*) (p + 2 + ib * 32 + j * 4);
                sumi = __dp4a((int) q, xv.u[j], sumi);
            }
            sumi *= 1 + 2 * ((p[258 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
            unsigned short bits = (unsigned short) (p[0] | (p[1] << 8));
            half d;
            memcpy(&d, &bits, 2);
            acc[r] += __half2float(d) * xv.d * sumi;
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        float a = acc[r];
        for (int off = 16; off; off /= 2) a += __shfl_down_sync(0xffffffffu, a, off);
        s[r] = a;
    }
}

// the same rows loop, but each row's dot through the sign table
// R45: KU is how many 32-value groups one lane keeps in flight (the k loop unrolled KU ways).  A row's adds still
// come in the same order - lane, lane+32, lane+64, ... - because the stride is 32*KU and the KU groups of one step are
// visited in increasing k, so only the schedule changes: the next group's codebook and sign loads issue before the
// previous group's dp4a chain resolves.  KU=1 is the shipped loop, statement for statement.
template<int T, int NR, int KU = 1>
__device__ __forceinline__ void rows_dot_tab(const uint8_t* const* rows, const block_q8_1* x, int n_in, int lane,
                                             const uint32_t* tab, const uint4* st, float* s) {
    float acc[NR] = {};
    const int ng = n_in / 32;
    if constexpr (KU <= 1) {
        for (int k = lane; k < ng; k += 32) {
            #ifdef STRATA_USE_MUSA
            const XV xv = load_xv<T == 16 || T == 22, T == 21, T == 23>(x + k);
#else
            const XV xv = load_xv<T == 16 || T == 22>(x + k);
#endif
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r] += dw_tab<T>(rows[r], k / 8, 2 * (k % 8), xv, tab, st);
        }
    } else {
        for (int k0 = lane; k0 < ng; k0 += 32 * KU) {
            int ks[KU];
            XV xv[KU];
#pragma unroll
            for (int u = 0; u < KU; ++u) {
                ks[u] = k0 + 32 * u;
                #ifdef STRATA_USE_MUSA
                if (ks[u] < ng) xv[u] = load_xv<T == 16 || T == 22, T == 21, T == 23>(x + ks[u]);
#else
                if (ks[u] < ng) xv[u] = load_xv<T == 16 || T == 22>(x + ks[u]);
#endif
            }
#pragma unroll
            for (int u = 0; u < KU; ++u) {
                if (ks[u] >= ng) continue;
#pragma unroll
                for (int r = 0; r < NR; ++r) acc[r] += dw_tab<T>(rows[r], ks[u] / 8, 2 * (ks[u] % 8), xv[u], tab, st);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) s[r] = warp_sum(acc[r]);
}
#endif
#if GLMF_SM60
template<int T>
__device__ __forceinline__ void sm60_load_signs(uint32_t* t) {
    for (int i = threadIdx.x; i < sm60_sign_n<T>; i += blockDim.x) {
        unsigned b = i;
        if constexpr (T == 18) b |= (__popc(b) & 1) << 7;
        unsigned lo = 0, hi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            lo |= (0u - ((b >> j) & 1u)) & (255u << (8 * j));
            hi |= (0u - ((b >> (j + 4)) & 1u)) & (255u << (8 * j));
        }
        if constexpr (sm60_sign_w<T> == 4) ((uint4*) t)[i] = make_uint4(lo, lo & 0x01010101u, hi, hi & 0x01010101u);
        else ((uint2*) t)[i] = make_uint2(lo, hi);
    }
}
struct Sm60Sign {
    uint32_t lm, lp, hm, hp;   // the low / high four values' masks and +1s
};
template<int T>
__device__ __forceinline__ Sm60Sign sm60_sign(const uint32_t* t, uint32_t idx) {
    Sm60Sign r;
    if constexpr (sm60_sign_w<T> == 4) {
        const uint4 v = ((const uint4*) t)[idx];
        r.lm = v.x, r.lp = v.y, r.hm = v.z, r.hp = v.w;
    } else {
        const uint2 v = ((const uint2*) t)[idx];
        r.lm = v.x, r.lp = v.x & 0x01010101u, r.hm = v.y, r.hp = v.y & 0x01010101u;
    }
    return r;
}
// dw<T> with the table's signs (st: sm60_load_signs<T>'s table)
template<int T> __device__ __forceinline__ float dws(const uint8_t* row, int kbx, int iqs, const XV& x,
                                                     const uint32_t* tab, const uint32_t* st);
template<> __device__ __forceinline__ float dws<18>(const uint8_t* row, int kbx, int iqs, const XV& x,
                                                    const uint32_t* tab, const uint32_t* st) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
        const Sm60Sign sg = sm60_sign<18>(st, (aux32 >> (7 * l0 / 2)) & 127);
        sumi = __dp4a((int) ((grid_pos.x ^ sg.lm) + sg.lp), x.u[l0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ sg.hm) + sg.hp), x.u[l0 + 1], sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    return __half2float(bq3->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dws<22>(const uint8_t* row, int kbx, int iqs, const XV& x,
                                                    const uint32_t* tab, const uint32_t* st) {
    const block_iq2_s* bq2 = (const block_iq2_s*) row + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) tab)[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
        const Sm60Sign sg = sm60_sign<22>(st, signs_packed_8[l0 / 2]);
        const int grid_l = (int) ((grid_pos.x ^ sg.lm) + sg.lp);
        const int grid_h = (int) ((grid_pos.y ^ sg.hm) + sg.hp);
        if (l0 < 4) {
            sumi0 = __dp4a(grid_l, x.u[l0 + 0], sumi0);
            sumi0 = __dp4a(grid_h, x.u[l0 + 1], sumi0);
        } else {
            sumi1 = __dp4a(grid_l, x.u[l0 + 0], sumi1);
            sumi1 = __dp4a(grid_h, x.u[l0 + 1], sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return __half2float(bq2->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dws<21>(const uint8_t* row, int kbx, int iqs, const XV& x,
                                                    const uint32_t* tab, const uint32_t* st) {
    const block_iq3_s* bq3 = (const block_iq3_s*) row + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(tab[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)], tab[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const Sm60Sign sg = sm60_sign<21>(st, signs_packed_8[l0 / 2]);
        sumi = __dp4a((int) ((grid_pos.x ^ sg.lm) + sg.lp), x.u[l0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ sg.hm) + sg.hp), x.u[l0 + 1], sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    return __half2float(bq3->d) * x.d * sumi;
}
#endif
// HIP sign decode adapted from Strata src/prefill/moe_fused_iq.cu (MIT).
// Every IQ2/IQ3 grid byte is nonzero and <= 62, so two's-complement negation
// can use a whole-word add without carries across byte boundaries. Multiplying
// a four-bit sign nibble by 0x10204080 puts its bits at each byte's high bit;
// after masking/shifting, these are the +1 corrections and *255 gives the masks.
// The integer scale divisions and floating-point accumulation order stay intact.
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
__device__ __forceinline__ uint4 direct_signs(unsigned b, bool parity) {
    b &= parity ? 127u : 255u;
    if (parity) b |= (__popc(b) & 1) << 7;
    const unsigned lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    const unsigned hi = ((((b >> 4) & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return make_uint4(lo * 255u, lo, hi * 255u, hi);
}
__device__ __forceinline__ uint2 quant_load8(const void* p) {
    uint2 words;
    __builtin_memcpy(&words, p, sizeof(words)); // GGUF super-blocks are only 2-byte aligned.
    return words;
}
template<int T> constexpr int sign_count = T == 22 ? 256 : 128;
template<int T>
__device__ __forceinline__ void load_signs(uint4* signs) {
    for (int i = threadIdx.x; i < sign_count<T>; i += blockDim.x) {
        unsigned b = i;
        if constexpr (T != 22) b |= (__popc(b) & 1) << 7;
        unsigned lo = 0, hi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            lo |= (0u - ((b >> j) & 1u)) & (255u << (8 * j));
            hi |= (0u - ((b >> (j + 4)) & 1u)) & (255u << (8 * j));
        }
        signs[i] = make_uint4(lo, lo & 0x01010101u, hi, hi & 0x01010101u);
    }
}
template<int T>
__device__ __forceinline__ float dw_rdna(const uint8_t* row, int kbx, int iqs, const XV& x,
                                        const uint32_t* tab, const uint4* signs, bool direct, bool wide);
template<> __device__ __forceinline__ float dw_rdna<16>(const uint8_t* row, int kbx, int iqs,
    const XV& x, const uint32_t* tab, const uint4* sign_tab, bool direct, bool wide) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) row + kbx;
    const int q2 = wide ? quant_load8(bq2->qs + 2 * iqs).x : get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = wide ? quant_load8(bq2->qs + 2 * iqs).y : get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) tab)[aux8[k0 / 2]];
        const uint4 signs = direct ? direct_signs(aux32 >> (7 * k0 / 2), true) : sign_tab[(aux32 >> (7 * k0 / 2)) & 127];
        sumi += dp4a_bias((unsigned) ((grid_pos.x ^ signs.x) + signs.y), (unsigned) x.u[k0 + 0], x.su[k0 + 0]);
        sumi += dp4a_bias((unsigned) ((grid_pos.y ^ signs.z) + signs.w), (unsigned) x.u[k0 + 1], x.su[k0 + 1]);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    return __half2float(bq2->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dw_rdna<18>(const uint8_t* row, int kbx, int iqs,
    const XV& x, const uint32_t* tab, const uint4* sign_tab, bool direct, bool wide) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
    const uint2 q3_wide = wide ? quant_load8(bq3->qs + 4 * iqs) : make_uint2(0, 0);
    const int2 q3_packed = wide ? make_int2(q3_wide.x, q3_wide.y) :
        make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
        const uint4 signs = direct ? direct_signs(aux32 >> (7 * l0 / 2), true) : sign_tab[(aux32 >> (7 * l0 / 2)) & 127];
        sumi = __dp4a((int) ((grid_pos.x ^ signs.x) + signs.y), x.u[l0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ signs.z) + signs.w), x.u[l0 + 1], sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    return __half2float(bq3->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dw_rdna<22>(const uint8_t* row, int kbx, int iqs,
    const XV& x, const uint32_t* tab, const uint4* sign_tab, bool direct, bool wide) {
    (void) wide;
    const block_iq2_s* bq2 = (const block_iq2_s*) row + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) tab)[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
        const uint4 signs = direct ? direct_signs(signs_packed_8[l0 / 2], false) : sign_tab[signs_packed_8[l0 / 2]];
        const unsigned grid_l = (unsigned) ((grid_pos.x ^ signs.x) + signs.y);
        const unsigned grid_h = (unsigned) ((grid_pos.y ^ signs.z) + signs.w);
        if (l0 < 4) {
            sumi0 += dp4a_bias(grid_l, (unsigned) x.u[l0 + 0], x.su[l0 + 0]);
            sumi0 += dp4a_bias(grid_h, (unsigned) x.u[l0 + 1], x.su[l0 + 1]);
        } else {
            sumi1 += dp4a_bias(grid_l, (unsigned) x.u[l0 + 0], x.su[l0 + 0]);
            sumi1 += dp4a_bias(grid_h, (unsigned) x.u[l0 + 1], x.su[l0 + 1]);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return __half2float(bq2->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dw_rdna<17>(const uint8_t* row, int kbx, int iqs,
    const XV& x, const uint32_t* tab, const uint4*, bool, bool) {
    return dw<17>(row, kbx, iqs, x, tab);
}
template<> __device__ __forceinline__ float dw_rdna<21>(const uint8_t* row, int kbx, int iqs,
    const XV& x, const uint32_t* tab, const uint4*, bool, bool) {
    return dw<21>(row, kbx, iqs, x, tab);
}
// IQ4_XS: no codebook and no sign table (its 4-bit codes are their own values through kvalues_iq4nl), so the
// tuned and the original dot are the same expression - the win is the launch geometry, not the dot.
template<> __device__ __forceinline__ float dw_rdna<23>(const uint8_t* row, int kbx, int iqs,
    const XV& x, const uint32_t* tab, const uint4*, bool, bool) {
    return dw<23>(row, kbx, iqs, x, tab);
}
template<int T, int NR>
__device__ __forceinline__ void rows_dot_rdna(const uint8_t* const* rows, const block_q8_1* x,
                                             int n_in, int lane, const uint32_t* tab,
                                             const uint4* signs, float* s, bool direct = false, bool wide = false) {
    float acc[NR] = {};
    for (int k = lane; k < n_in / 32; k += 32) {
        #ifdef STRATA_USE_MUSA
            const XV xv = load_xv<T == 16 || T == 22, T == 21, T == 23>(x + k);
#else
            const XV xv = load_xv<T == 16 || T == 22>(x + k);
#endif
#pragma unroll
        for (int r = 0; r < NR; ++r)
            acc[r] += dw_rdna<T>(rows[r], k / 8, 2 * (k % 8), xv, tab, signs, direct, wide);
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) s[r] = warp_sum(acc[r]);
}
#endif

// their F entries (the dense GEMV and row_dot read the codebook from global memory; the call's q8_1 block is
// iqs / step of the super-block's)
#define GLMF_IQ_F(T, BLOCK, STEP, TABLE)                                                                          \
    template<> struct F<T> { static constexpr int qk = 256, ipb = 8, step = STEP, bytes = sizeof(BLOCK);         \
        __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {                      \
            return dw<T>((const uint8_t*) v, kbx, iqs, load_xv(y + iqs / STEP), (const uint32_t*) TABLE); } };
GLMF_IQ_F(17, block_iq2_xs, 2, iq2xs_grid)
GLMF_IQ_F(22, block_iq2_s, 2, iq2s_grid)
GLMF_IQ_F(21, block_iq3_s, 2, iq3s_grid)
GLMF_IQ_F(29, block_iq1_m, 1, iq1s_grid_gpu)
#undef GLMF_IQ_F
// NR rows against ONE activation, the whole warp; s[r] gets each row's full sum
// the K-quant calls read 4 q8_1 blocks' int (iqs % 8) each: loaded ONCE per call position for all rows
struct XK {
    int u[4];
    float d8[4];
};
__device__ __forceinline__ XK load_xk(const block_q8_1* xb, int iqs) {
    XK v;
    const int off = 4 * (iqs / 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v.u[i] = get_int_b4(xb[off + i].qs, iqs % 8);
        v.d8[i] = __low2float(xb[off + i].ds);
    }
    return v;
}
template<int T> __device__ __forceinline__ float dwk(const uint8_t* row, int kbx, int iqs, const XK& x);
template<> __device__ __forceinline__ float dwk<10>(const uint8_t* row, int kbx, int iqs, const XK& x) {
    const block_q2_K* b = (const block_q2_K*) row + kbx;
    const uint8_t* scales = b->scales + (iqs - iqs % 8 + (iqs % 8) / 4);
    const int v = get_int_b4(b->qs, iqs);
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int sc = scales[2 * i];
        sumf_d += x.d8[i] * (__dp4a((v >> (2 * i)) & 0x03030303, x.u[i], 0) * (sc & 0xF));
        int m = sc >> 4;
        m |= m << 8;
        m |= m << 16;
        sumf_m += x.d8[i] * __dp4a(m, x.u[i], 0);
    }
    const float2 dm = __half22float2(b->dm);
    return dm.x * sumf_d - dm.y * sumf_m;
}
template<> __device__ __forceinline__ float dwk<11>(const uint8_t* row, int kbx, int iqs, const XK& x) {
    const block_q3_K* b = (const block_q3_K*) row + kbx;
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const int vl = get_int_b2(b->qs, iqs);
    const int vh = ~get_int_b2(b->hmask, iqs % 8) >> bq8_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int sc_low = (b->scales[isc % 8] >> (4 * (isc / 8))) & 0xF;
        const int sc_high = ((b->scales[8 + isc % 4] >> (2 * (isc / 4))) & 3) << 4;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        sumf += x.d8[i] * (__dp4a((int) __vsubss4(vil, vih), x.u[i], 0) * ((sc_low | sc_high) - 32));
    }
    return __half2float(b->d) * sumf;
}
// (SG: sm_60's sign table st - sm60_sign_on<T> types only)
template<int T, int NR, bool SG = false>
__device__ __forceinline__ void rows_dot(const uint8_t* const* rows, const block_q8_1* x, int n_in, int lane,
                                         const uint32_t* tab, float* s, const uint32_t* st = nullptr) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
    float acc[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
    if constexpr (T == 10 || T == 11) {
        for (int k = lane; k < nb * Fm::ipb; k += 32) {
            const int kbx = k / Fm::ipb, iqs = k % Fm::ipb;
            const XK xk = load_xk(x + kbx * (Fm::qk / 32), iqs);
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r] += dwk<T>(rows[r], kbx, iqs, xk);
        }
    } else if constexpr (T == 8 || T == 12 || T == 13 || T == 14) {
        // Q4_K / Q5_K / Q6_K experts (K-quant GGUFs other than Maya's): no shared-activation form yet - each row
        // takes the dense GEMV's dot (row_dot), the activation re-read per row
        for (int k = lane; k < nb * Fm::ipb; k += 32) {
            const int kbx = k / Fm::ipb, iqs = Fm::step * (k % Fm::ipb);
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r] += Fm::dot(rows[r], x + kbx * (Fm::qk / 32), kbx, iqs);
        }
    } else {
        for (int k = lane; k < nb * Fm::ipb; k += 32) {
            const int kbx = k / Fm::ipb, ki = k % Fm::ipb, iqs = Fm::step * ki;
            #ifdef STRATA_USE_MUSA
            const XV xv = load_xv<false, false, T == 23>(x + kbx * (Fm::qk / 32) + ki);
#else
            const XV xv = load_xv(x + kbx * (Fm::qk / 32) + ki);
#endif
#if GLMF_SM60
            if constexpr (SG && sm60_sign_on<T>) {
#pragma unroll
                for (int r = 0; r < NR; ++r) acc[r] += dws<T>(rows[r], kbx, iqs, xv, tab, st);
                continue;
            }
#endif
            (void) st;
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r] += dw<T>(rows[r], kbx, iqs, xv, tab);
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) s[r] = warp_sum(acc[r]);
}

template<int T>
__device__ __forceinline__ float row_dot_t(const uint8_t* row, const block_q8_1* x, int n_in, int lane,
                                           const uint32_t* tab) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
    float s = 0.0f;
#pragma unroll 4
    for (int k = lane; k < nb * Fm::ipb; k += 32) {
        const int kbx = k / Fm::ipb, iqs = Fm::step * (k % Fm::ipb);
        s += dot_t<T>(row, x + kbx * (Fm::qk / 32), kbx, iqs, tab);
    }
    return warp_sum(s);
}

__device__ __forceinline__ float any_row_dot(int type, const void* w, int row, const void* xq, const float* xf,
                                             int n_in, int lane) {
    switch (type) {
        case kTypeF32: return row_dot_f32((const float*) w + (size_t) row * n_in, xf, n_in, lane);
        case kTypeBF16: return row_dot_bf16((const uint16_t*) w + (size_t) row * n_in, xf, n_in, lane);
#define GF_CASE(T) case T: return row_dot<T>((const uint8_t*) w + (size_t) row * rbytes<T>(n_in), (const block_q8_1*) xq, n_in, lane);
        GF_CASE(12) GF_CASE(13) GF_CASE(14) GF_CASE(8) GF_CASE(16) GF_CASE(18) GF_CASE(19) GF_CASE(23) GF_CASE(10) GF_CASE(11)
        GF_CASE(17) GF_CASE(22) GF_CASE(21) GF_CASE(29)
#undef GF_CASE
        default: return 0.0f;
    }
}

// One row against ncol q8_1 activations (xs bytes apart) - a verify window's or a draft block's tokens - the whole warp:
// each weight block is read once for all of them (back to back, from L1), where a column loop around row_dot read the
// row again from L2 / DRAM for every column.  Column c's sum is row_dot's for it alone, bit for bit (the same calls in
// the same order).
template<int T>
__device__ __forceinline__ void row_dot_cols(const uint8_t* row, const uint8_t* x, int64_t xs, int ncol, int n_in,
                                             int lane, float* s) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
#pragma unroll
    for (int c = 0; c < kMaxMvCols; ++c) s[c] = 0.0f;
    for (int k = lane; k < nb * Fm::ipb; k += 32) {
        const int kbx = k / Fm::ipb, iqs = Fm::step * (k % Fm::ipb);
#pragma unroll
        for (int c = 0; c < kMaxMvCols; ++c)
            if (c < ncol) s[c] += Fm::dot(row, (const block_q8_1*) (x + c * xs) + kbx * (Fm::qk / 32), kbx, iqs);
    }
#pragma unroll
    for (int c = 0; c < kMaxMvCols; ++c)
        if (c < ncol) s[c] = warp_sum(s[c]);
}
__device__ __forceinline__ void row_dot_bf16_cols(const uint16_t* row, const float* x, int64_t xs, int ncol, int n_in,
                                                  int lane, float* s) {
#pragma unroll
    for (int c = 0; c < kMaxMvCols; ++c) s[c] = 0.0f;
    const uint4* r8 = (const uint4*) row;
    for (int k = lane; k < n_in / 8; k += 32) {
        const uint4 w = r8[k];
        const float w0 = __uint_as_float(w.x << 16), w1 = __uint_as_float(w.x & 0xffff0000u);
        const float w2 = __uint_as_float(w.y << 16), w3 = __uint_as_float(w.y & 0xffff0000u);
        const float w4 = __uint_as_float(w.z << 16), w5 = __uint_as_float(w.z & 0xffff0000u);
        const float w6 = __uint_as_float(w.w << 16), w7 = __uint_as_float(w.w & 0xffff0000u);
#pragma unroll
        for (int c = 0; c < kMaxMvCols; ++c)
            if (c < ncol) {
                const float4* x4 = (const float4*) (x + c * xs);
                const float4 a = x4[2 * k], b = x4[2 * k + 1];
                s[c] += w0 * a.x + w1 * a.y + w2 * a.z + w3 * a.w + w4 * b.x + w5 * b.y + w6 * b.z + w7 * b.w;
            }
    }
#pragma unroll
    for (int c = 0; c < kMaxMvCols; ++c)
        if (c < ncol) s[c] = warp_sum(s[c]);
}

// ---------------------------------------------------------------- multi-job GEMV
struct MvBatch {
    MvJob j[kMaxMvJobs];
    int blk_end[kMaxMvJobs];
    int n;
    const int* skip;   // set_skip's flag (nullptr: none)
};

// set_skip: the calling thread's flag for mv / moe_gate_up / moe_down (a pipelined window's enqueue threads)
thread_local const int* g_skip = nullptr;

__global__ void skip_gate_kernel(const volatile int* host_from, int t, int* flag) {
    *flag = *host_from <= t ? 1 : 0;
}
constexpr int MV_ROWS = 8;   // rows (warps) per block

// a GEMV's output: alpha * s + bias, the product rounded and then the sum, in every GEMV kernel alike - left to the
// compiler, the two were fused in some kernels and not in others (CUDA: none of the one-activation ones; ROCm: it
// depended on the instantiation), so a batched output could differ in its last bit from the same one alone.  Without a
// bias (every call of the decode) both ways give the same bits.
__device__ __forceinline__ float mv_out(float alpha, float s, float bias) {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    float m = alpha * s;
#if !defined(STRATA_USE_MUSA)   // (MUSA's clang has no 'v' operand; -ffp-contract=off keeps the product materialised)
    asm volatile("" : "+v"(m));   // the product materialised: never fused with the sum
#endif
    return m + bias;
#else
    return __fadd_rn(__fmul_rn(alpha, s), bias);
#endif
}

__global__ void __launch_bounds__(256) mv_kernel(const STRATA_GRID_CONSTANT MvBatch b) {
    if (b.skip != nullptr && *b.skip) return;
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= J.n_out) return;
    const float s = any_row_dot(J.type, J.w, row, J.xq, J.xf, J.n_in, lane);
    if (lane == 0) J.y[row] = mv_out(J.alpha, s, J.bias ? J.bias[row] : 0.0f);
}

// ... several columns (a verify window's tokens) of a type the tiled kernels below do not take, or every type with
// MAYA_GLM_MV_TILED=0: kernels of their own, so the one-column kernels keep their registers and their speed
__global__ void __launch_bounds__(256) mv_kernel_cols(const STRATA_GRID_CONSTANT MvBatch b) {
    if (b.skip != nullptr && *b.skip) return;
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= J.n_out) return;
    if (J.type == kTypeBF16) {
        float s[kMaxMvCols];
        row_dot_bf16_cols((const uint16_t*) J.w + (size_t) row * J.n_in, J.xf, J.xf_cstride, J.ncol, J.n_in, lane, s);
        if (lane == 0)
#pragma unroll
            for (int c = 0; c < kMaxMvCols; ++c)
                if (c < J.ncol) J.y[c * J.y_cstride + row] = mv_out(J.alpha, s[c], J.bias ? J.bias[row] : 0.0f);
        return;
    }
    for (int c = 0; c < J.ncol; ++c) {   // (the other types: the row's later columns read its weights from cache)
        const float s = any_row_dot(J.type, J.w, row, (const uint8_t*) J.xq + c * J.xq_cstride,
                                    J.xf + c * J.xf_cstride, J.n_in, lane);
        if (lane == 0) J.y[c * J.y_cstride + row] = mv_out(J.alpha, s, J.bias ? J.bias[row] : 0.0f);
    }
}

// ... the same for jobs of ONE quantized type: compiled for that type alone (the switch over every type costs the
// generic kernel registers and occupancy - a Q6_K 8192 x 4096 GEMV on a V100: 53.4 -> 47.8 us, the same arithmetic)
template<int T>
__global__ void __launch_bounds__(256) mv_kernel_t(const STRATA_GRID_CONSTANT MvBatch b) {
    if (b.skip != nullptr && *b.skip) return;
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= J.n_out) return;
    const float s = row_dot<T>((const uint8_t*) J.w + (size_t) row * rbytes<T>(J.n_in), (const block_q8_1*) J.xq,
                               J.n_in, lane);
    if (lane == 0) J.y[row] = mv_out(J.alpha, s, J.bias ? J.bias[row] : 0.0f);
}
template<int T>
__global__ void __launch_bounds__(256) mv_kernel_t_cols(const STRATA_GRID_CONSTANT MvBatch b) {
    if (b.skip != nullptr && *b.skip) return;
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= J.n_out) return;
    float s[kMaxMvCols];
    row_dot_cols<T>((const uint8_t*) J.w + (size_t) row * rbytes<T>(J.n_in), (const uint8_t*) J.xq, J.xq_cstride, J.ncol,
                    J.n_in, lane, s);
    if (lane == 0)
#pragma unroll
        for (int c = 0; c < kMaxMvCols; ++c)
            if (c < J.ncol) J.y[c * J.y_cstride + row] = mv_out(J.alpha, s[c], J.bias ? J.bias[row] : 0.0f);
}

// ---------------------------------------------------------------- the same GEMVs for NT activations at once (mv_nt)
// Several conversations' tokens through one layer: activation t is xs q8_1 blocks (or n_in floats) after activation
// t - 1, output t n_out floats after output t - 1.  Each lane makes row_dot's calls in row_dot's order for every
// activation, and each sum ends in the same warp_sum, so column t is bit for bit the one-activation kernel's; the
// weight row is fetched from memory once for all NT.  Separate kernels: the one-activation ones keep their registers.
template<int T, int NT>
__device__ __forceinline__ void row_dot_nt(const uint8_t* row, const block_q8_1* x, size_t xs, int n_in, int lane,
                                           float (&s)[NT]) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int k = lane; k < nb * Fm::ipb; k += 32) {
        const int kbx = k / Fm::ipb, iqs = Fm::step * (k % Fm::ipb);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += Fm::dot(row, x + (size_t) t * xs + kbx * (Fm::qk / 32), kbx, iqs);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = warp_sum(acc[t]);
}
template<int NT>
__device__ __forceinline__ void row_dot_f32_nt(const float* row, const float* x, int n_in, int lane, float (&s)[NT]) {
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const float4* r4 = (const float4*) row;
    for (int k = lane; k < n_in / 4; k += 32) {
        const float4 a = r4[k];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 b = ((const float4*) (x + (size_t) t * n_in))[k];
            acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = warp_sum(acc[t]);
}
template<int NT>
__device__ __forceinline__ void row_dot_bf16_nt(const uint16_t* row, const float* x, int n_in, int lane,
                                                float (&s)[NT]) {
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const uint4* r8 = (const uint4*) row;
    for (int k = lane; k < n_in / 8; k += 32) {
        const uint4 w = r8[k];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* x4 = (const float4*) (x + (size_t) t * n_in);
            const float4 a = x4[2 * k], b = x4[2 * k + 1];
            acc[t] += __uint_as_float(w.x << 16) * a.x + __uint_as_float(w.x & 0xffff0000u) * a.y +
                      __uint_as_float(w.y << 16) * a.z + __uint_as_float(w.y & 0xffff0000u) * a.w +
                      __uint_as_float(w.z << 16) * b.x + __uint_as_float(w.z & 0xffff0000u) * b.y +
                      __uint_as_float(w.w << 16) * b.z + __uint_as_float(w.w & 0xffff0000u) * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = warp_sum(acc[t]);
}
template<int NT>
__device__ __forceinline__ void any_row_dot_nt(int type, const void* w, int row, const void* xq, const float* xf,
                                               int n_in, int lane, float (&s)[NT]) {
    switch (type) {
        case kTypeF32: row_dot_f32_nt<NT>((const float*) w + (size_t) row * n_in, xf, n_in, lane, s); return;
        case kTypeBF16: row_dot_bf16_nt<NT>((const uint16_t*) w + (size_t) row * n_in, xf, n_in, lane, s); return;
#define GF_CASE_NT(T)                                                                                               \
    case T:                                                                                                         \
        row_dot_nt<T, NT>((const uint8_t*) w + (size_t) row * rbytes<T>(n_in), (const block_q8_1*) xq,             \
                          (size_t) (n_in / 32), n_in, lane, s);                                                     \
        return;
        GF_CASE_NT(12) GF_CASE_NT(13) GF_CASE_NT(14) GF_CASE_NT(8) GF_CASE_NT(16) GF_CASE_NT(18) GF_CASE_NT(19)
        GF_CASE_NT(23) GF_CASE_NT(10) GF_CASE_NT(11) GF_CASE_NT(17) GF_CASE_NT(22) GF_CASE_NT(21) GF_CASE_NT(29)
#undef GF_CASE_NT
        default:
#pragma unroll
            for (int t = 0; t < NT; ++t) s[t] = 0.0f;
    }
}
template<int NT>
__global__ void __launch_bounds__(256) mv_kernel_nt(const STRATA_GRID_CONSTANT MvBatch b) {
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= J.n_out) return;
    float s[NT];
    any_row_dot_nt<NT>(J.type, J.w, row, J.xq, J.xf, J.n_in, lane, s);
    if (lane == 0) {
        const float bias = J.bias ? J.bias[row] : 0.0f;
#pragma unroll
        for (int t = 0; t < NT; ++t) J.y[(size_t) t * J.n_out + row] = mv_out(J.alpha, s[t], bias);
    }
}
template<int T, int NT>
__global__ void __launch_bounds__(256) mv_kernel_t_nt(const STRATA_GRID_CONSTANT MvBatch b) {
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= J.n_out) return;
    float s[NT];
    row_dot_nt<T, NT>((const uint8_t*) J.w + (size_t) row * rbytes<T>(J.n_in), (const block_q8_1*) J.xq,
                      (size_t) (J.n_in / 32), J.n_in, lane, s);
    if (lane == 0) {
        const float bias = J.bias ? J.bias[row] : 0.0f;
#pragma unroll
        for (int t = 0; t < NT; ++t) J.y[(size_t) t * J.n_out + row] = mv_out(J.alpha, s[t], bias);
    }
}

// ---- several columns (a verify window's, a draft block's tokens) of a Q8_0 matrix on the tensor cores (sm_80+:
// mma.sync m16n8k32 s8): a block takes 16 rows, its 8 warps split the row's 32-value blocks, each block's 16 x 32 weights
// against 8 columns' q8_1 values in one int8 MMA, scaled by the two blocks' d and summed in float; the warps' partials
// meet in shared memory.  The dp4a GEMV's per-column work grew linearly with the columns (8 columns ~3x one, however
// the loads were arranged); this one reads the weights once at the memory's speed.  The sums are not the single
// column's bit for bit (the order differs) - the same value to float rounding.
constexpr int MMA_W = 8;   // warps a block

__global__ void __launch_bounds__(MMA_W * 32) mvc_mma_q8_0(const STRATA_GRID_CONSTANT MvBatch b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    if (b.skip != nullptr && *b.skip) return;
    __shared__ float red[MMA_W][16][kMaxMvCols + 1];
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row0 = (bid - blk0) * 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int nb = J.n_in / 32, ncol = J.ncol, ntiles = (ncol + 7) / 8;
    const size_t rb = (size_t) nb * sizeof(block_q8_0);
    const block_q8_0* wa = (const block_q8_0*) ((const uint8_t*) J.w + (size_t) min(row0 + g, J.n_out - 1) * rb);
    const block_q8_0* wb = (const block_q8_0*) ((const uint8_t*) J.w + (size_t) min(row0 + g + 8, J.n_out - 1) * rb);
    const uint8_t* xq = (const uint8_t*) J.xq;
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    // MMA_U consecutive blocks a warp at a time, their loads first (one 34-byte block a row a step left too little in
    // flight: 154880 x 4096, 8 columns, RTX 3090 1254 -> 1133 us, RTX 5060 Ti 2038 -> 1725; eight blocks: 1183 / 1714)
    constexpr int MMA_U = 4;
    for (int kb0 = warp * MMA_U; kb0 < nb; kb0 += MMA_W * MMA_U) {
        int qa[MMA_U][4];
        float dd[MMA_U][2];
#pragma unroll
        for (int u = 0; u < MMA_U; ++u) {
            const int kb = min(kb0 + u, nb - 1);
            qa[u][0] = get_int_b2(wa[kb].qs, tig);
            qa[u][2] = get_int_b2(wa[kb].qs, 4 + tig);
            qa[u][1] = get_int_b2(wb[kb].qs, tig);
            qa[u][3] = get_int_b2(wb[kb].qs, 4 + tig);
            dd[u][0] = __half2float(wa[kb].d);
            dd[u][1] = __half2float(wb[kb].d);
        }
#pragma unroll
        for (int u = 0; u < MMA_U; ++u) {
        const int kb = kb0 + u;
        if (kb >= nb) break;
        const int a0 = qa[u][0], a1 = qa[u][1], a2 = qa[u][2], a3 = qa[u][3];
        const float da = dd[u][0], db = dd[u][1];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            if (t >= ntiles) break;
            const block_q8_1* xb = (const block_q8_1*) (xq + (int64_t) min(8 * t + g, ncol - 1) * J.xq_cstride) + kb;
            const int b0 = ((const int*) xb->qs)[tig], b1 = ((const int*) xb->qs)[4 + tig];
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                         "{%0,%1,%2,%3};\n"
                         : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            const float dx0 = __low2float(((const block_q8_1*) (xq + (int64_t) min(8 * t + 2 * tig, ncol - 1) *
                                                                        J.xq_cstride) + kb)->ds);
            const float dx1 = __low2float(((const block_q8_1*) (xq + (int64_t) min(8 * t + 2 * tig + 1, ncol - 1) *
                                                                        J.xq_cstride) + kb)->ds);
            acc[t][0] += da * dx0 * (float) c0;
            acc[t][1] += da * dx1 * (float) c1;
            acc[t][2] += db * dx0 * (float) c2;
            acc[t][3] += db * dx1 * (float) c3;
        }
        }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        red[warp][g][8 * t + 2 * tig] = acc[t][0];
        red[warp][g][8 * t + 2 * tig + 1] = acc[t][1];
        red[warp][g + 8][8 * t + 2 * tig] = acc[t][2];
        red[warp][g + 8][8 * t + 2 * tig + 1] = acc[t][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * kMaxMvCols; i += blockDim.x) {
        const int rr = i / kMaxMvCols, cc = i % kMaxMvCols;
        if (cc >= ncol || row0 + rr >= J.n_out) continue;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < MMA_W; ++w) v += red[w][rr][cc];
        J.y[cc * J.y_cstride + row0 + rr] = J.alpha * v + (J.bias ? J.bias[row0 + rr] : 0.0f);
    }
#endif
}

// ---- several columns of a Q4_K matrix on the tensor cores, for jobs that allow float-rounding differences
// (MvJob::approx: a drafter's GEMVs).  A block takes 16 rows, its warps split the rows' 256-value super-blocks; each
// 32-value sub-block's 16 x 32 weights (4-bit, widened to int8) against 8 columns' q8_1 values in one mma.sync
// m16n8k32, then its scale and min in float (the min against the block's int8 sum, as the dp4a kernel).  A lane's eight k slots are eight
// consecutive values - one 8-byte load of the packed pair of sub-blocks, the activations in the same order.  The
// dp4a kernel re-reads every column's activations for each pair of rows (8 columns: ~half the memory's speed)
__global__ void __launch_bounds__(MMA_W * 32) mvc_mma_q4_K(const STRATA_GRID_CONSTANT MvBatch b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    if (b.skip != nullptr && *b.skip) return;
    __shared__ float red[MMA_W][16][kMaxMvCols + 1];
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row0 = (bid - blk0) * 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int nb = J.n_in / 256, ncol = J.ncol, ntiles = (ncol + 7) / 8;
    const size_t rb = (size_t) nb * sizeof(block_q4_K);
    const block_q4_K* wa = (const block_q4_K*) ((const uint8_t*) J.w + (size_t) min(row0 + g, J.n_out - 1) * rb);
    const block_q4_K* wb = (const block_q4_K*) ((const uint8_t*) J.w + (size_t) min(row0 + g + 8, J.n_out - 1) * rb);
    const uint8_t* xq = (const uint8_t*) J.xq;
    // this lane's columns: g for the B fragment, 2 tig and 2 tig + 1 for its sums (a padding column re-reads the last)
    const block_q8_1* xg[2];
    const block_q8_1* xs0[2];
    const block_q8_1* xs1[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        xg[t] = (const block_q8_1*) (xq + (int64_t) min(8 * t + g, ncol - 1) * J.xq_cstride);
        xs0[t] = (const block_q8_1*) (xq + (int64_t) min(8 * t + 2 * tig, ncol - 1) * J.xq_cstride);
        xs1[t] = (const block_q8_1*) (xq + (int64_t) min(8 * t + 2 * tig + 1, ncol - 1) * J.xq_cstride);
    }
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    for (int kb = warp; kb < nb; kb += MMA_W) {
        int2 qa[4], qb[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            qa[p] = *(const int2*) (wa[kb].qs + 32 * p + 8 * tig);
            qb[p] = *(const int2*) (wb[kb].qs + 32 * p + 8 * tig);
        }
        const float2 dma = __half22float2(wa[kb].dm), dmb = __half22float2(wb[kb].dm);
        // the 6-bit scales and mins of the 8 sub-blocks, a byte each (ggml's get_scale_min_k4, four at once)
        const int* sa = (const int*) wa[kb].scales;
        const int* sb = (const int*) wb[kb].scales;
        const int a0s = sa[0], a1s = sa[1], a2s = sa[2], b0s = sb[0], b1s = sb[1], b2s = sb[2];
        const int sc_a[2] = {a0s & 0x3f3f3f3f, (a2s & 0x0f0f0f0f) | ((a0s >> 2) & 0x30303030)};
        const int mn_a[2] = {a1s & 0x3f3f3f3f, ((a2s >> 4) & 0x0f0f0f0f) | ((a1s >> 2) & 0x30303030)};
        const int sc_b[2] = {b0s & 0x3f3f3f3f, (b2s & 0x0f0f0f0f) | ((b0s >> 2) & 0x30303030)};
        const int mn_b[2] = {b1s & 0x3f3f3f3f, ((b2s >> 4) & 0x0f0f0f0f) | ((b1s >> 2) & 0x30303030)};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = j >> 1, sh = 4 * (j & 1), by = 8 * (j & 3);
            const int a0 = (qa[p].x >> sh) & 0x0f0f0f0f, a2 = (qa[p].y >> sh) & 0x0f0f0f0f;
            const int a1 = (qb[p].x >> sh) & 0x0f0f0f0f, a3 = (qb[p].y >> sh) & 0x0f0f0f0f;
            const float fa = dma.x * (float) ((sc_a[j >> 2] >> by) & 0xff), ma = dma.y * (float) ((mn_a[j >> 2] >> by) & 0xff);
            const float fb = dmb.x * (float) ((sc_b[j >> 2] >> by) & 0xff), mb = dmb.y * (float) ((mn_b[j >> 2] >> by) & 0xff);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                if (t >= ntiles) break;
                const block_q8_1* xb = xg[t] + kb * 8 + j;
                const int b0 = ((const int*) xb->qs)[2 * tig], b1 = ((const int*) xb->qs)[2 * tig + 1];
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                             "{%0,%1,%2,%3};\n"
                             : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                // the min term against the block's int8 sum (not the q8_1 block's FP16 sum: it clamps at 65504 and
                // rounds - a drafter's hidden-state cosine fell from 0.995 to 0.954 with it): column 8 t + g's sum
                // over the group's four lanes, then each lane takes its two columns' from their groups
                int sq = __dp4a(b1, 0x01010101, __dp4a(b0, 0x01010101, 0));
                sq += __shfl_xor_sync(0xffffffffu, sq, 1);
                sq += __shfl_xor_sync(0xffffffffu, sq, 2);
                const float s0 = (float) __shfl_sync(0xffffffffu, sq, 8 * tig), s1 = (float) __shfl_sync(0xffffffffu, sq, 8 * tig + 4);
                const float d0 = __low2float(xs0[t][kb * 8 + j].ds), d1 = __low2float(xs1[t][kb * 8 + j].ds);
                acc[t][0] += d0 * (fa * (float) c0 - ma * s0);
                acc[t][1] += d1 * (fa * (float) c1 - ma * s1);
                acc[t][2] += d0 * (fb * (float) c2 - mb * s0);
                acc[t][3] += d1 * (fb * (float) c3 - mb * s1);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        red[warp][g][8 * t + 2 * tig] = acc[t][0];
        red[warp][g][8 * t + 2 * tig + 1] = acc[t][1];
        red[warp][g + 8][8 * t + 2 * tig] = acc[t][2];
        red[warp][g + 8][8 * t + 2 * tig + 1] = acc[t][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * kMaxMvCols; i += blockDim.x) {
        const int rr = i / kMaxMvCols, cc = i % kMaxMvCols;
        if (cc >= ncol || row0 + rr >= J.n_out) continue;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < MMA_W; ++w) v += red[w][rr][cc];
        J.y[cc * J.y_cstride + row0 + rr] = J.alpha * v + (J.bias ? J.bias[row0 + rr] : 0.0f);
    }
#endif
}

// ---- several columns, register-blocked dp4a (any device; bit for bit the single-column kernel's sums): a warp takes
// MVC_R rows at once, each lane decodes its weight call of every row ONCE (DecW<T>) and loads each column's values for
// the call ONCE (DecW<T>::load_x) for all of them - NC columns, a compile-time 2 / 4 / 8 / 16 (the job's ncol rounded
// up: a padding column re-reads the last one and is not stored).  Each lane visits its k steps in row_dot's order with
// the same arithmetic, so a (row, column) sum is the single-column kernel's.
constexpr int MVC_R = 4;   // rows a warp - 2 for Q8_0 / Q4_K from 8 columns (four rows of those ran out of registers:
                           // 8 columns took 2.7x the time of 4; with two, 1.6-1.8x), Q6_K keeps four (two: slower);
                           // Q5_K (DecW<13>: Q4_K's registers plus the fifth bit) takes Q4_K's rows
constexpr int mvc_rows(int type, int nc) { return nc >= 8 && type != 14 ? 2 : MVC_R; }

template<int T, int NC, int R = mvc_rows(T, NC)>
__global__ void __launch_bounds__(256) mvc_kernel_t(const STRATA_GRID_CONSTANT MvBatch b) {
    if (b.skip != nullptr && *b.skip) return;
    using Fm = F<T>;
    using D = DecW<T>;
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row0 = ((bid - blk0) * MV_ROWS + (threadIdx.x >> 5)) * R;
    const int lane = threadIdx.x & 31;
    if (row0 >= J.n_out) return;
    const int ncol = J.ncol;
    const size_t rb = rbytes<T>(J.n_in);
    const uint8_t* w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = (const uint8_t*) J.w + (size_t) min(row0 + r, J.n_out - 1) * rb;
    const uint8_t* xc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) xc[c] = (const uint8_t*) J.xq + (int64_t) min(c, ncol - 1) * J.xq_cstride;
    float s[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
    const int nk = (J.n_in / Fm::qk) * Fm::ipb;
    for (int k = lane; k < nk; k += 32) {
        const int kbx = k / Fm::ipb, iqs = Fm::step * (k % Fm::ipb);
        D dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) dw[r].load(w[r], kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const typename D::X xv = D::load_x((const block_q8_1*) xc[c] + kbx * (Fm::qk / 32), iqs);
#pragma unroll
            for (int r = 0; r < R; ++r) s[r][c] += dw[r].dot(xv);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = warp_sum(s[r][c]);
            if (lane == 0 && c < ncol && row0 + r < J.n_out)
                J.y[c * J.y_cstride + row0 + r] = mv_out(J.alpha, v, J.bias ? J.bias[row0 + r] : 0.0f);
        }
}

template<int T>
void mvc_launch(const MvBatch& b, int blocks, int nc, cudaStream_t s) {
    if (nc <= 2) mvc_kernel_t<T, 2><<<blocks, 256, 0, s>>>(b);
    else if (nc <= 4) mvc_kernel_t<T, 4><<<blocks, 256, 0, s>>>(b);
    else if (nc <= 8) mvc_kernel_t<T, 8><<<blocks, 256, 0, s>>>(b);
    else mvc_kernel_t<T, 16><<<blocks, 256, 0, s>>>(b);
}

// whether this device has the int8 mma.sync of the tensor-core GEMVs (NVIDIA sm_80+), asked once per device
bool mma_arch() {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    return false;
#else
    static int cache[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (cache[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        static const bool off = getenv("MAYA_GLM_MV_APPROX") != nullptr && std::atoi(getenv("MAYA_GLM_MV_APPROX")) == 0;
        cache[dev] = major >= 8 && !off ? 1 : 2;
    }
    return cache[dev] == 1;
#endif
}

// whether this device runs mvc_mma_q8_0 (NVIDIA sm_80+), asked once per device
bool mma_ok() {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    return false;
#else
    static int cache[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (cache[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cache[dev] = 2;
        if (const char* v = getenv("MAYA_GLM_MV_MMA")) cache[dev] = std::atoi(v) != 0 && major >= 8 ? 1 : 2;
    }
    return cache[dev] == 1;
#endif
}

// cc 6.0 (Tesla P100 / PH402, GP100 - no dp4a, the VMAD emulation): the one-column Q6_K GEMV (the KDA / DSA
// projections, the shared experts' gate/up, the dense FFN, the head - ~2/3 of a decode token's bytes) runs at
// 135-150 GB/s of the 732 in mv_kernel_t, bound by its loads: a lane's call reads its weights in seven 8- and 16-bit
// pieces (the 210-byte blocks are only 2-aligned), the instructions' arithmetic does not matter (an exact rewrite of
// the integer work, 66 -> 52 SASS a row and call, changed nothing).  mv_q6_p100_kernel: a warp takes R rows, reads
// each row's block as 53 aligned words (two coalesced loads a lane) and hands every lane its call's fields with six
// shuffles; the activation is staged in shared memory once per block.  Each lane then makes dot_q6_K's calls in
// row_dot's order with the same ints and floats (DecW<14>), so every row's sum is mv_kernel_t's bit for bit.  On a
// PH402 die, us (mv_kernel_t -> this): the KDA q/k/v 24576 x 4096 561 -> 389, attn_output 4096 x 16384 406 -> 279,
// q_b 16384 x 1536 142 -> 105, the shared expert's gate/up 4096 x 4096 106 -> 79, q_a + kv_a 2048 x 4096 59 -> 48
// (R = 2), the FFN 12288 x 4096 287 -> 204, the head 154880 x 4096 3466 -> 2362.
// p100_mv_mode: 0 off (mv_kernel_t; MAYA_GLM_MV_P100=0), else R by the launch's rows (MAYA_GLM_MV_P100_R=2 / 4
// forces one), asked once per device
#if !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
// a Q6_K block's 53 words, two a lane: w0 = word lane, w1 = word 32 + lane (lanes 0-20) of the words starting sh = the
// block's address mod 4 (0 or 2) bytes before it; its first / last half word read as a half, so nothing outside the
// block is read
__device__ __forceinline__ void q6_words(const uint8_t* s, int lane, uint32_t& w0, uint32_t& w1, int& sh) {
    sh = (int) ((uintptr_t) s & 3);
    const uint32_t* a = (const uint32_t*) (s - sh);
    w0 = (lane == 0 && sh) ? (uint32_t) (*(const uint16_t*) s) << 16 : a[lane];
    w1 = lane > 20 ? 0u : (lane == 20 && !sh) ? (uint32_t) * (const uint16_t*) (s + 208) : a[32 + lane];
}
// DecW<14>::load's fields for iqs = lane from the block's words (q6_words; the whole warp, the same block)
__device__ __forceinline__ void q6_fields(DecW<14>& D, uint32_t w0, uint32_t w1, int sh, int lane) {
    const int f = 8 * sh;
    const uint32_t nx = __shfl_sync(0xffffffffu, lane == 0 ? w1 : w0, (lane + 1) & 31);
    const int vl = (int) __funnelshift_r(w0, nx, f);   // ql int lane
    const int qi = 8 * (lane / 16) + lane % 8;          // qh int qi
    const uint32_t h0 = __shfl_sync(0xffffffffu, w1, qi), h1 = __shfl_sync(0xffffffffu, w1, qi + 1);
    const int vh = (int) __funnelshift_r(h0, h1, f) >> (2 * ((lane % 16) / 8));
    const int sb = 8 * (lane / 16) + (lane % 16) / 4 + sh;   // scales[so] and [so + 4] (bytes 192 +)
    const uint32_t s0 = __shfl_sync(0xffffffffu, w1, 16 + (sb >> 2)), s1 = __shfl_sync(0xffffffffu, w1, 17 + (sb >> 2));
    D.sc[0] = (int) (int8_t) (s0 >> (8 * (sb & 3)));
    D.sc[1] = (int) (int8_t) (s1 >> (8 * (sb & 3)));
    const uint32_t dw = __shfl_sync(0xffffffffu, w1, 20);   // d (bytes 208-209)
    D.d = __half2float(__ushort_as_half((unsigned short) (dw >> f)));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#if GLMF_SM60
        D.vi[i] = q6_m32(vil | vih);   // (as DecW<14>::load)
#else
        D.vi[i] = __vsubss4(vil | vih, 0x20202020);
#endif
    }
}
// R rows a warp (MV_ROWS warps a block); dynamic shared memory: the largest job's n_in / 32 q8_1 blocks
template<int R>
__global__ void __launch_bounds__(256) mv_q6_p100_kernel(const STRATA_GRID_CONSTANT MvBatch b) {
    if (b.skip != nullptr && *b.skip) return;
    extern __shared__ int mvq6_xs[];
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    {
        const int nw = (J.n_in / 32) * (int) (sizeof(block_q8_1) / 4);
        for (int i = threadIdx.x; i < nw; i += blockDim.x) mvq6_xs[i] = ((const int*) J.xq)[i];
        __syncthreads();
    }
    const block_q8_1* xq = (const block_q8_1*) mvq6_xs;
    const int row0 = ((bid - blk0) * MV_ROWS + (threadIdx.x >> 5)) * R;
    const int lane = threadIdx.x & 31;
    if (row0 >= J.n_out) return;
    const size_t rb = rbytes<14>(J.n_in);
    const uint8_t* w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = (const uint8_t*) J.w + (size_t) min(row0 + r, J.n_out - 1) * rb;
    float s[R];
#pragma unroll
    for (int r = 0; r < R; ++r) s[r] = 0.0f;
    const int nk = (J.n_in / 256) * 32;   // (a multiple of 32: every lane makes the same trips, the shuffles' warp whole)
    for (int k = lane; k < nk; k += 32) {
        const int kbx = k / 32, iqs = k % 32;
        uint32_t w0[R], w1[R];
        int sh[R];
#pragma unroll
        for (int r = 0; r < R; ++r) q6_words(w[r] + (size_t) kbx * sizeof(block_q6_K), lane, w0[r], w1[r], sh[r]);
        DecW<14> dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) q6_fields(dw[r], w0[r], w1[r], sh[r], lane);
        const DecW<14>::X xv = DecW<14>::load_x(xq + kbx * 8, iqs);
#pragma unroll
        for (int r = 0; r < R; ++r) s[r] += dw[r].dot(xv);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_sum(s[r]);
        if (lane == 0 && row0 + r < J.n_out) J.y[row0 + r] = mv_out(J.alpha, v, J.bias ? J.bias[row0 + r] : 0.0f);
    }
}
#endif
// moe_gate_up on cc 6.0 stages the layer input in shared memory (MAYA_GLM_GU_STAGE=0: it reads it from global)
bool sm60_gu_stage() {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    return false;
#else
    static int cache[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (cache[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const char* v = getenv("MAYA_GLM_GU_STAGE");
        cache[dev] = major == 6 && minor == 0 && (v == nullptr || std::atoi(v) != 0) ? 1 : 2;
    }
    return cache[dev] == 1;
#endif
}
int p100_mv_mode() {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    return 0;
#else
    static int cache[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return 0;
    if (cache[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const char* v = getenv("MAYA_GLM_MV_P100");
        const char* rv = getenv("MAYA_GLM_MV_P100_R");
        const int r = rv != nullptr ? std::atoi(rv) : 0;
        const bool on = major == 6 && minor == 0 && (v == nullptr || std::atoi(v) != 0);
        cache[dev] = on ? (r == 2 || r == 4 ? r : 1) : -1;   // 1: by the rows
    }
    return cache[dev] > 0 ? cache[dev] : 0;
#endif
}

// ... BF16 weights against float activations (the routers, the indexer's projections): the same staging, in floats
constexpr int MVC_FTILE = 512;   // floats of every column per tile

__global__ void __launch_bounds__(256) mvc_kernel_bf16(const STRATA_GRID_CONSTANT MvBatch b) {
    if (b.skip != nullptr && *b.skip) return;
    extern __shared__ __align__(16) uint8_t mvc_smem[];
    float* sx = (float*) mvc_smem;   // [ncol][MVC_FTILE]
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int ncol = J.ncol;
    const bool live = row < J.n_out;
    const uint4* r8 = (const uint4*) ((const uint16_t*) J.w + (size_t) (live ? row : 0) * J.n_in);
    float s[kMaxMvCols];
#pragma unroll
    for (int c = 0; c < kMaxMvCols; ++c) s[c] = 0.0f;
    int k = lane;   // this lane's next group of 8 values (row_dot_bf16's order)
    for (int t0 = 0; t0 < J.n_in; t0 += MVC_FTILE) {
        const int tn = min(MVC_FTILE, J.n_in - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < ncol * (tn / 4); i += blockDim.x) {
            const int c = i / (tn / 4), r = i % (tn / 4);
            ((float4*) (sx + c * MVC_FTILE))[r] = ((const float4*) (J.xf + c * J.xf_cstride + t0))[r];
        }
        __syncthreads();
        if (!live) continue;
        const int k_end = (t0 + tn) / 8;
        for (; k < k_end; k += 32) {
            const uint4 wv = r8[k];
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4 = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
            const int o = 8 * k - t0;
#pragma unroll
            for (int c = 0; c < kMaxMvCols; ++c)
                if (c < ncol) {
                    const float4 a = *(const float4*) (sx + c * MVC_FTILE + o);
                    const float4 bb = *(const float4*) (sx + c * MVC_FTILE + o + 4);
                    s[c] += w0 * a.x + w1 * a.y + w2 * a.z + w3 * a.w + w4 * bb.x + w5 * bb.y + w6 * bb.z + w7 * bb.w;
                }
        }
    }
    if (!live) return;
#pragma unroll
    for (int c = 0; c < kMaxMvCols; ++c)
        if (c < ncol) {
            const float v = warp_sum(s[c]);
            if (lane == 0) J.y[c * J.y_cstride + row] = mv_out(J.alpha, v, J.bias ? J.bias[row] : 0.0f);
        }
}
#include "glmd_mv_ext.cuh"   // glm-dsa B10.6/B10.7: more mv types and the sm_70 GEMV variants (ext_mv)

#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
// ---------------------------------------------------------------- the dense GEMV on RDNA3 (gfx11)
// Q6_K is ~64% of a decode token's bytes (Maya-S: the KDA/DSA projections, the shared experts, the dense FFN and the
// head), and on a Radeon 8065S row_dot<14> ran them at 165-220 GB/s of the 273 the LPDDR5X gives: its loop is not
// unrolled, so each wave keeps ONE 210-byte block (9 loads) in flight and then waits ~1-2 us for it - the APU's
// memory latency, not its bandwidth, set the pace.  These kernels issue the loads of U blocks before the arithmetic of
// the first, give a wave R output rows that share one activation load, and do Q6_K's "-32" with a second dot instead
// of __vsubss4's ten-instruction SWAR emulation (q - 32 never saturates: sum (q - 32) u = sum q u + sum (-32) u, both
// exact in v_dot4_i32_iu8).  Every row's value is still dot_q6_K's arithmetic in row_dot's order - lane L takes iqs L
// of every super-block, the blocks in order, then warp_sum - so the outputs are bit for bit mv_kernel_t's.
// (R60) The dp4a bias: each loaded word also carries its byte sum, which is a (row,super-block) or
// (column,super-block) invariant - q6_wload / q6_xload run once per such pair, so the sum is hoisted out of the
// column / row loop for free.  q0/q1 are the two 6-bit quants q6_val used to rebuild from vl/vh.
struct Q6W {   // one lane's share of one Q6_K super-block (dot_q6_K's loads)
    int vl, vh, sc0, sc1;
    int q0, q1, sq0, sq1;   // the two quant words and their byte sums (row x super-block)
    float d;
};
struct Q6X {   // ... and of the q8_1 activation blocks it meets
    int u0, u1;
    int w0, w1, su0, su1;   // u^0x80 and its byte sums (column x super-block)
    float d0, d1;
};
// (R60) sum of four byte values, exact.  The multiply form is only exact while the bytes sum to < 256: q's bytes
// are 6-bit (max 252), so it is used there; u^0x80 reaches 255 (max 1020) and takes the one-dot form instead.
__device__ __forceinline__ int q6_bsum6(int q) { return (int) (((unsigned) q * 0x01010101u) >> 24); }
__device__ __forceinline__ int q6_bsum8(int w) { return (int) __dp4a((unsigned) w, 0x01010101u, 0u); }
// MAYA_GLM_Q6_MERGED: the load form is a template parameter, so each form keeps its own register count (the merged
// one measured 49 against 51, R_STEP1_REPORT.md 5).  With it, Q6_K reads each field as one 32-bit word through
// R3's get_int_b2_merged (the helper dw<21> already uses for IQ3_S) instead of get_int_b2's two 16-bit loads.
// Same bytes and little-endian, so the same integer by construction: x16[2i] | x16[2i+1] << 16 is the 32-bit word
// at byte 4i, for any i.  This block's 210 B stride only leaves odd rows 2-byte aligned, the same situation R3
// validated on IQ3_S's 110 B blocks.  Off by default: the get_int_b2 form runs, statement for statement.
template<bool Q6M = false>
__device__ __forceinline__ Q6W q6_wload(const block_q6_K* w, int lane) {
    Q6W r;
    if constexpr (Q6M) {
        r.vl = get_int_b2_merged(w->ql, lane);
        r.vh = get_int_b2_merged(w->qh, 8 * (lane / 16) + lane % 8) >> (2 * ((lane % 16) / 8));
    } else {
        r.vl = get_int_b2(w->ql, lane);
        r.vh = get_int_b2(w->qh, 8 * (lane / 16) + lane % 8) >> (2 * ((lane % 16) / 8));
    }
    const int8_t* sc = w->scales + 8 * (lane / 16) + (lane % 16) / 4;
    r.sc0 = sc[0];
    r.sc1 = sc[4];
    r.q0 = (r.vl & 0x0f0f0f0f) | ((r.vh << 4) & 0x30303030);
    r.q1 = ((r.vl >> 4) & 0x0f0f0f0f) | (r.vh & 0x30303030);
    r.sq0 = q6_bsum6(r.q0);
    r.sq1 = q6_bsum6(r.q1);
    r.d = __half2float(w->d);
    return r;
}
__device__ __forceinline__ Q6X q6_xload(const block_q8_1* x, int lane) {   // x: the super-block's 8 q8_1 blocks
    const block_q8_1* b = x + 4 * (lane / 16) + (lane % 16) / 8;
    Q6X r;
    r.u0 = ((const int*) b[0].qs)[lane % 8];
    r.d0 = __low2float(b[0].ds);
    r.u1 = ((const int*) b[2].qs)[lane % 8];
    r.w0 = r.u0 ^ 0x80808080;
    r.w1 = r.u1 ^ 0x80808080;
    r.su0 = q6_bsum8(r.w0);
    r.su1 = q6_bsum8(r.w1);
    r.d1 = __low2float(b[2].ds);
    return r;
}
// sum (q_i - 32) s(u_i) for four 6-bit q and four signed u.
//   s(u) = (u ^ 0x80) - 128  =>  sum (q-32) s(u) = dot_u(q, u^0x80) - 128*S(q) - 32*S(u^0x80) + 16384
// The unsigned overload of __dp4a calls __musa_dot8_u32 directly; the int one builds two int4 vectors first
// (mp_ext_61_intrinsics.hpp, __MUSA_ARCH__ 220).  S(q) and S(u^0x80) are the hoisted byte sums.  Exact in int.
__device__ __forceinline__ int q6_idot(int q, int w, int sq, int sw) {
#if __has_builtin(__builtin_amdgcn_sudot4) && (defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    // that target has a real sudot4 and the original expression is right there: keep it verbatim
    (void) sq; (void) sw;
    const int u = w ^ 0x80808080;   // back to the signed activation word
    return __builtin_amdgcn_sudot4(true, (int) 0xe0e0e0e0u, true, u,
                                   __builtin_amdgcn_sudot4(false, q, true, u, 0, false), false);
#else
    return (int) __dp4a((unsigned) q, (unsigned) w, 0u) - 128 * sq - 32 * sw + 16384;
#endif
}
// dot_q6_K's float arithmetic, term for term (the same products, sums and order)
__device__ __forceinline__ float q6_val(const Q6W& w, const Q6X& x) {
    float sumf = 0.0f;
    sumf += x.d0 * (q6_idot(w.q0, x.w0, w.sq0, x.su0) * w.sc0);
    sumf += x.d1 * (q6_idot(w.q1, x.w1, w.sq1, x.su1) * w.sc1);
    return w.d * sumf;
}
// R weight rows (rb bytes apart) x NT activations (xs q8_1 blocks apart), nb super-blocks, U of them per step
template<int R, int NT, int U, bool Q6M = false>
__device__ __forceinline__ void q6_rows_rdna(const uint8_t* w0, size_t rb, const block_q8_1* x, size_t xs, int nb,
                                             int lane, float (&s)[R][NT]) {
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    int b = 0;
    for (; b + U <= nb; b += U) {
        Q6W w[U][R];
        Q6X xv[U][NT];
#pragma unroll
        for (int k = 0; k < U; ++k) {
#pragma unroll
            for (int r = 0; r < R; ++r) w[k][r] = q6_wload<Q6M>((const block_q6_K*) (w0 + (size_t) r * rb) + b + k, lane);
#pragma unroll
            for (int t = 0; t < NT; ++t) xv[k][t] = q6_xload(x + (size_t) t * xs + (size_t) (b + k) * 8, lane);
        }
#pragma unroll
        for (int k = 0; k < U; ++k)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[r][t] += q6_val(w[k][r], xv[k][t]);
    }
    for (; b < nb; ++b) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const Q6W w = q6_wload<Q6M>((const block_q6_K*) (w0 + (size_t) r * rb) + b, lane);
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[r][t] += q6_val(w, q6_xload(x + (size_t) t * xs + (size_t) b * 8, lane));
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) s[r][t] = warp_sum(acc[r][t]);
}
// rows_dot_bf16 / row_dot_bf16 with U loads in flight per lane (the same expression per 8 values, the same order)
template<int NT, int U>
__device__ __forceinline__ void bf16_rows_rdna(const uint16_t* row, const float* x, int n_in, int lane, float (&s)[NT]) {
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const uint4* r8 = (const uint4*) row;
#pragma unroll U
    for (int k = lane; k < n_in / 8; k += 32) {
        const uint4 w = r8[k];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* x4 = (const float4*) (x + (size_t) t * n_in);
            const float4 a = x4[2 * k], b = x4[2 * k + 1];
            acc[t] += __uint_as_float(w.x << 16) * a.x + __uint_as_float(w.x & 0xffff0000u) * a.y +
                      __uint_as_float(w.y << 16) * a.z + __uint_as_float(w.y & 0xffff0000u) * a.w +
                      __uint_as_float(w.z << 16) * b.x + __uint_as_float(w.z & 0xffff0000u) * b.y +
                      __uint_as_float(w.w << 16) * b.z + __uint_as_float(w.w & 0xffff0000u) * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = warp_sum(acc[t]);
}
// One launch for a batch's Q6_K AND BF16 jobs (the router, the KDA gates, the indexer projections ride along with the
// big Q6_K GEMVs instead of a second, 36-block launch behind them).  A Q6_K job's block holds WPB waves of R rows, a
// BF16 job's WPB waves of one row; the dispatcher puts the BF16 jobs first so their long-K rows start early.
template<int R, int NT, int U, int WPB, bool XL, bool Q6M = false>
__global__ void __launch_bounds__(WPB * 32) mv_rdna_kernel(const STRATA_GRID_CONSTANT MvBatch b) {
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    if (J.type == 14) {
        const block_q8_1* xq = (const block_q8_1*) J.xq;
        if constexpr (XL) {   // the block's activation rows staged in LDS once (dynamic: NT * n_in / 32 q8_1 blocks)
            extern __shared__ int mv_rdna_xs[];
            const int nw = NT * (J.n_in / 32) * (int) (sizeof(block_q8_1) / 4);
            for (int i = threadIdx.x; i < nw; i += WPB * 32) mv_rdna_xs[i] = ((const int*) J.xq)[i];
            __syncthreads();
            xq = (const block_q8_1*) mv_rdna_xs;
        }
        const int row = ((bid - blk0) * WPB + wave) * R;
        if (row >= J.n_out) return;
        const size_t rb = (size_t) (J.n_in / 256) * sizeof(block_q6_K);
        float s[R][NT];
        if (row + R <= J.n_out) {
            q6_rows_rdna<R, NT, U, Q6M>((const uint8_t*) J.w + (size_t) row * rb, rb, xq, (size_t) (J.n_in / 32),
                                        J.n_in / 256, lane, s);
        } else {   // the job's last rows: one at a time
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row + r >= J.n_out) break;
                float s1[1][NT];
                q6_rows_rdna<1, NT, U, Q6M>((const uint8_t*) J.w + (size_t) (row + r) * rb, rb, xq, (size_t) (J.n_in / 32),
                                            J.n_in / 256, lane, s1);
#pragma unroll
                for (int t = 0; t < NT; ++t) s[r][t] = s1[0][t];
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row + r >= J.n_out) break;
                const float bias = J.bias ? J.bias[row + r] : 0.0f;
#pragma unroll
                for (int t = 0; t < NT; ++t) J.y[(size_t) t * J.n_out + row + r] = mv_out(J.alpha, s[r][t], bias);
            }
        }
    } else {   // kTypeBF16
        const int row = (bid - blk0) * WPB + wave;
        if (row >= J.n_out) return;
        float s[NT];
        bf16_rows_rdna<NT, 4>((const uint16_t*) J.w + (size_t) row * J.n_in, J.xf, J.n_in, lane, s);
        if (lane == 0) {
            const float bias = J.bias ? J.bias[row] : 0.0f;
#pragma unroll
            for (int t = 0; t < NT; ++t) J.y[(size_t) t * J.n_out + row] = mv_out(J.alpha, s[t], bias);
        }
    }
}
#endif

#if defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA)
__global__ void q6_plan_dense_kernel(MoeDev d, const block_q8_1* xq) {
    if (d.skip && *d.skip) return;
    const int e = blockIdx.y, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = (blockIdx.x * 8 + wave) * 2;
    const auto base = (const uint8_t*) d.plan_ptr[e];
    float sums[2][1] = {};
    if (base) q6_rows_rdna<2, 1, 2>(base + (size_t)row * 3360, 3360, xq, 128, 16, lane, sums);
    if (lane == 0) for(int j=0;j<2;j++) d.q6_gu[e*4096+row+j] = sums[j][0];
}
__global__ void q6_plan_post_kernel(MoeDev d, float limit, block_q8_1* hq) {
    if (d.skip && *d.skip) return;
    if (!d.plan_ptr[blockIdx.y]) return;
    const int e=blockIdx.y, i=blockIdx.x*256+threadIdx.x;
    const float g=fminf(d.q6_gu[e*4096+i],limit);
    const float u=fminf(fmaxf(d.q6_gu[e*4096+2048+i],-limit),limit);
    q8_1_store_warp((g/(1.f+expf(-g)))*u,hq+e*64+i/32,threadIdx.x&31);
}
#endif

__global__ void quantize_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n % 32 == 0: whole warps only
    q8_1_store_warp(x[i], y + i / 32, threadIdx.x & 31);
}

// ---------------------------------------------------------------- mHC
constexpr int HC_CHUNK = 512;
constexpr int HC_THREADS = 256;
constexpr int HC_MIX = 24;      // (2 + hc) * hc for hc = 4
// hc3's phase 3 needs sum over the WHOLE grid of mixed[e]^2, and mixed[e] = sum_s pre[s] R[s][e], so that
// total is sum_{s,s'} pre[s] pre[s'] G[s][s'] with G[s][s'] = sum_e R[s][e] R[s'][e].  G depends only on R,
// which phase 1 already has, so each block publishes its own lower-triangular contribution (10 entries) in
// the same grid barrier the 24 mix rows use - and hc3's SECOND barrier disappears.  Arithmetic is unchanged
// (same sums, different association); glm_hc_parity and glm_rows_kernels_test pin the result.
constexpr int HC_G = 10;        // the 4x4 Gram's lower triangle, for hc = 4
// k-th entry of that lower triangle, in row-major order: 0 (0,0) 1 (0,1) 2 (0,2) 3 (0,3) 4 (1,1)
// 5 (1,2) 6 (1,3) 7 (2,2) 8 (2,3) 9 (3,3).  Arithmetic, not a table: a runtime-indexed local
// array would land in local memory inside a kernel this register-tight.
__device__ __forceinline__ void hc_gtri(int k, int& ga, int& gb) {
    int rem = k, a = 0;
    if (rem >= 4) { rem -= 4; a = 1; if (rem >= 3) { rem -= 3; a = 2; if (rem >= 2) { rem -= 2; a = 3; } } }
    ga = a;
    gb = a + rem;
}

__global__ void __launch_bounds__(HC_THREADS) hc_kernel(const STRATA_GRID_CONSTANT HcArgs a) {
    const int hc = 4;
    const int n_embd = a.n_embd;
    const int hc_dim = hc * n_embd;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sR[HC_CHUNK];
    __shared__ float sred[32];
    __shared__ float spart[HC_MIX];
    __shared__ bool s_last;

    // ---- phase 1: this block's chunk of R_new, its sum of squares and the 24 partial dots
    float ss = 0.0f;
    for (int i = tid; i < HC_CHUNK; i += HC_THREADS) {
        const int idx = b * HC_CHUNK + i;
        float r;
        if (a.block_out != nullptr) {
            const int d = idx / n_embd, e = idx - d * n_embd;
            r = a.block_out[e] * a.post_in[d];
#pragma unroll
            for (int s = 0; s < hc; ++s) r += a.comb_in[d * hc + s] * a.R_old[s * n_embd + e];
            a.R_new[idx] = r;
        } else {
            r = a.R_old[idx];
        }
        sR[i] = r;
        ss += r * r;
    }
    __syncthreads();
    for (int m = warp; m < HC_MIX; m += HC_THREADS / 32) {
        const uint16_t* wr = a.w_fn + (size_t) m * hc_dim + (size_t) b * HC_CHUNK;
        float acc = 0.0f;
        for (int i = lane; i < HC_CHUNK; i += 32) acc += sR[i] * bf(wr[i]);
        acc = warp_sum(acc);
        if (lane == 0) spart[m] = acc;
    }
    ss = block_sum(ss, sred);
    if (tid < HC_MIX) a.part[(size_t) b * 25 + tid] = spart[tid];
    if (tid == 0) a.part[(size_t) b * 25 + 24] = ss;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(a.counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!s_last) return;

    // ---- phase 2 (the last block): the gates, the Sinkhorn, mixed, the norm, q8_1
    __shared__ float smix[HC_MIX + 1];
    __shared__ float s_pre[4];
    __shared__ float s_mixed[4096];
    if (tid == 0) *a.counter = 0;
    if (tid < 25) {
        float acc = 0.0f;
        for (int bb = 0; bb < (int) gridDim.x; ++bb) acc += __ldcg(&a.part[(size_t) bb * 25 + tid]);
        smix[tid] = acc;
    }
    __syncthreads();
    const float inv = rsqrtf(smix[24] / (float) hc_dim + a.norm_eps);
    if (warp == 0) {
        if (lane < hc) {
            const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
            const float post_v = 2.0f * dsigmoid(smix[hc + lane] * inv * a.w_scale[1] + a.w_base[hc + lane]);
            a.pre[lane] = pre_v;
            s_pre[lane] = pre_v;
            a.post[lane] = post_v;
        }
        // comb[d][s] on lane d*4 + s (lanes 0..15); lanes 16..31 shadow harmlessly
        const int l = lane & 15, d = l >> 2, s = l & 3;
        float c = smix[2 * hc + d + hc * s] * inv * a.w_scale[2] + a.w_base[2 * hc + d + hc * s];
        // softmax over dst (d) per column s: lanes sharing s differ in bits 2..3
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        const float ex = __expf(c - mx);
        float den = ex + __shfl_xor_sync(0xffffffffu, ex, 4);
        den += __shfl_xor_sync(0xffffffffu, den, 8);
        c = ex / den + a.hc_eps;
        // dst-normalise: sum over s (bits 0..1); src-normalise: sum over d (bits 2..3)
        {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        for (int it = 1; it < a.iters; ++it) {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 4);
            sm += __shfl_xor_sync(0xffffffffu, sm, 8);
            c = c / (a.hc_eps + sm);
            sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        if (lane < 16) a.comb[d * hc + s] = c;
    }
    __syncthreads();
    const float* Rn = a.block_out != nullptr ? a.R_new : a.R_old;
    float ss2 = 0.0f;
    for (int e = tid; e < n_embd; e += HC_THREADS) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) acc += s_pre[s] * __ldcg(&Rn[s * n_embd + e]);
        s_mixed[e] = acc;
        ss2 += acc * acc;
    }
    ss2 = block_sum(ss2, sred);
    const float inv2 = rsqrtf(ss2 / (float) n_embd + a.norm_eps);
    for (int e = tid; e < n_embd; e += HC_THREADS) {   // warp w holds 32 consecutive e at every step
        const float xv = s_mixed[e] * inv2 * a.norm_w[e];
        a.x[e] = xv;
        q8_1_store_warp(xv, (block_q8_1*) a.xq + e / 32, lane);
    }
}

// ---- hc, take two: the grid splits by EMBEDDING range (all 4 streams of 128 values per block), so after the partial
// dots every block can finish its own range - two grid barriers (the blocks are co-resident: 32 blocks, checked
// at launch) instead of one block doing the whole tail.  Same arithmetic as hc_kernel.
constexpr int HC2_EB = 128;
__device__ __forceinline__ void grid_barrier(unsigned long long* ctr, unsigned int nb) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned long long v = atomicAdd(ctr, 1ull);
        const unsigned long long target = (v / nb + 1) * nb;
        while (*(volatile unsigned long long*) ctr < target) {
        }
        __threadfence();
    }
    __syncthreads();
}

__global__ void __launch_bounds__(HC_THREADS) hc2_kernel(const STRATA_GRID_CONSTANT HcArgs a) {
    const int hc = 4;
    const int n_embd = a.n_embd;
    const int hc_dim = hc * n_embd;
    const unsigned int nb = gridDim.x;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e0 = b * HC2_EB;
    unsigned long long* ctr = (unsigned long long*) a.counter;
    __shared__ float sR[4][HC2_EB];
    __shared__ float sred[32];
    __shared__ float spart[HC_MIX];
    __shared__ float smix[HC_MIX + 1];
    __shared__ float s_pre[4];
    __shared__ float s_mixed[HC2_EB];

    // ---- phase 1: this block's 4 x 128 values of R_new, their sum of squares and the 24 partial dots
    float ss = 0.0f;
    for (int i = tid; i < 4 * HC2_EB; i += HC_THREADS) {
        const int d = i / HC2_EB, j = i - d * HC2_EB, e = e0 + j;
        float r;
        if (a.block_out != nullptr) {
            r = a.block_out[e] * a.post_in[d];
#pragma unroll
            for (int s = 0; s < hc; ++s) r += a.comb_in[d * hc + s] * a.R_old[s * n_embd + e];
            a.R_new[d * n_embd + e] = r;
        } else {
            r = a.R_old[d * n_embd + e];
        }
        sR[d][j] = r;
        ss += r * r;
    }
    __syncthreads();
    for (int m = warp; m < HC_MIX; m += HC_THREADS / 32) {
        const uint16_t* wr = a.w_fn + (size_t) m * hc_dim + e0;
        float acc = 0.0f;
        for (int i = lane; i < 4 * HC2_EB; i += 32) {
            const int d = i / HC2_EB, j = i - d * HC2_EB;
            acc += sR[d][j] * bf(wr[(size_t) d * n_embd + j]);
        }
        acc = warp_sum(acc);
        if (lane == 0) spart[m] = acc;
    }
    ss = block_sum(ss, sred);
    if (tid < HC_MIX) a.part[(size_t) b * 25 + tid] = spart[tid];
    if (tid == 0) a.part[(size_t) b * 25 + 24] = ss;
    grid_barrier(ctr, nb);

    // ---- phase 2 (every block, redundantly): the gates and the Sinkhorn from the partial sums
    if (tid < 25) {
        float acc = 0.0f;
        for (int bb = 0; bb < (int) nb; ++bb) acc += __ldcg(&a.part[(size_t) bb * 25 + tid]);
        smix[tid] = acc;
    }
    __syncthreads();
    const float inv = rsqrtf(smix[24] / (float) hc_dim + a.norm_eps);
    if (warp == 0) {
        if (lane < hc) {
            const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
            s_pre[lane] = pre_v;
            if (b == 0) {
                a.pre[lane] = pre_v;
                a.post[lane] = 2.0f * dsigmoid(smix[hc + lane] * inv * a.w_scale[1] + a.w_base[hc + lane]);
            }
        }
        const int l = lane & 15, d = l >> 2, s = l & 3;
        float c = smix[2 * hc + d + hc * s] * inv * a.w_scale[2] + a.w_base[2 * hc + d + hc * s];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        const float ex = __expf(c - mx);
        float den = ex + __shfl_xor_sync(0xffffffffu, ex, 4);
        den += __shfl_xor_sync(0xffffffffu, den, 8);
        c = ex / den + a.hc_eps;
        {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        for (int it = 1; it < a.iters; ++it) {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 4);
            sm += __shfl_xor_sync(0xffffffffu, sm, 8);
            c = c / (a.hc_eps + sm);
            sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        if (b == 0 && lane < 16) a.comb[d * hc + s] = c;
    }
    __syncthreads();
    // ---- phase 3: mixed for this block's 128 values, the norm's sum of squares across the grid, x and q8_1
    float ss2 = 0.0f;
    if (tid < HC2_EB) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) acc += s_pre[s] * sR[s][tid];
        s_mixed[tid] = acc;
        ss2 = acc * acc;
    }
    ss2 = block_sum(ss2, sred);
    float* part2 = a.part + (size_t) nb * 25;
    if (tid == 0) part2[b] = ss2;
    grid_barrier(ctr, nb);
    float tot = 0.0f;
    for (int bb = 0; bb < (int) nb; ++bb) tot += __ldcg(&part2[bb]);
    const float inv2 = rsqrtf(tot / (float) n_embd + a.norm_eps);
    if (tid < HC2_EB) {   // warps 0..3: 32 consecutive values each
        const int e = e0 + tid;
        const float xv = s_mixed[tid] * inv2 * a.norm_w[e];
        a.x[e] = xv;
        q8_1_store_warp(xv, (block_q8_1*) a.xq + e / 32, lane);
    }
}

// ---- hc, take three: hc2's arithmetic with the latency taken out - every block issues its 24 weight rows' loads
// (8 bf16 per lane per stream segment, uint4) BEFORE it computes its R values, the partial sums are reduced by whole
// warps (lane = block) instead of one thread walking 32 of them, and the second barrier's total likewise.
// 32 blocks of 128 embedding values; n_embd == 4096 only.
// (block b of nb; the kernel's body, one row's or - hc3_rows_kernel - each row's own blocks: grid y is the row)
__device__ __forceinline__ void hc3_block(const HcArgs& a, const unsigned int nb, const int b) {
    const int hc = 4;
    const int n_embd = a.n_embd;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e0 = b * HC2_EB;
    unsigned long long* ctr = (unsigned long long*) a.counter;
    __shared__ float sR[4][HC2_EB];
    __shared__ float sred[32];
    __shared__ float smix[HC_MIX + 1 + HC_G];
    __shared__ float s_pre[4];
    __shared__ float s_mixed[HC2_EB];
    // the weights first: warp w owns mix rows w, w + 8, w + 16; per row and stream segment d a lane loads the 4 bf16
    // values j = 4 * lane .. 4 * lane + 3 of [e0, e0 + 128)
    uint2 wv[3][4];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int m = warp + 8 * r;
        const uint16_t* wr = a.w_fn + (size_t) m * (hc * n_embd) + e0 + 4 * lane;
#pragma unroll
        for (int d = 0; d < 4; ++d) wv[r][d] = *(const uint2*) (wr + (size_t) d * n_embd);
    }
    // R_new for this block's 4 x 128 values (thread t: stream t / 64... two values per thread)
    float ss = 0.0f;
    for (int i = tid; i < 4 * HC2_EB; i += HC_THREADS) {
        const int d = i / HC2_EB, j = i - d * HC2_EB, e = e0 + j;
        float r;
        if (a.block_out != nullptr) {
            r = a.block_out[e] * a.post_in[d];
#pragma unroll
            for (int s = 0; s < hc; ++s) r += a.comb_in[d * hc + s] * a.R_old[s * n_embd + e];
            a.R_new[d * n_embd + e] = r;
        } else {
            r = a.R_old[d * n_embd + e];
        }
        sR[d][j] = r;
        ss += r * r;
    }
    __syncthreads();
    float* part = a.part;   // [m][block]: 25 rows of nb partials (the 25th: the sum of squares)
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int m = warp + 8 * r;
        float acc = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const uint2 w = wv[r][d];
            const float* x = &sR[d][4 * lane];
            acc += __uint_as_float(w.x << 16) * x[0] + __uint_as_float(w.x & 0xffff0000u) * x[1] +
                   __uint_as_float(w.y << 16) * x[2] + __uint_as_float(w.y & 0xffff0000u) * x[3];
        }
        acc = warp_sum(acc);
        if (lane == 0) part[(size_t) m * nb + b] = acc;
    }
    ss = block_sum(ss, sred);
    if (tid == 0) part[(size_t) HC_MIX * nb + b] = ss;
    // this block's Gram contribution: one warp per entry (8 warps cover 10 in two passes), over the
    // segment already in sR - no extra __syncthreads, no extra pass over memory
    for (int k = warp; k < HC_G; k += 8) {
        int ga = 0, gb = 0;
        hc_gtri(k, ga, gb);
        float gt = 0.0f;
        for (int i = lane; i < HC2_EB; i += 32) gt += sR[ga][i] * sR[gb][i];
        gt = warp_sum(gt);
        if (lane == 0) part[(size_t) (HC_MIX + 1 + k) * nb + b] = gt;
    }
    grid_barrier(ctr, nb);
    // the 25 totals: warp w reduces rows w, w + 8, w + 16 (and warp 0 row 24), one partial per lane
    for (int m = warp; m < HC_MIX + 1 + HC_G; m += 8) {
        const float v = lane < (int) nb ? __ldcg(&part[(size_t) m * nb + lane]) : 0.0f;
        const float t = warp_sum(v);
        if (lane == 0) smix[m] = t;
    }
    __syncthreads();
    const float inv = rsqrtf(smix[24] / (float) (hc * n_embd) + a.norm_eps);
    if (warp == 0) {
        if (lane < hc) {
            const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
            s_pre[lane] = pre_v;
            if (b == 0) {
                a.pre[lane] = pre_v;
                a.post[lane] = 2.0f * dsigmoid(smix[hc + lane] * inv * a.w_scale[1] + a.w_base[hc + lane]);
            }
        }
        const int l = lane & 15, d = l >> 2, s = l & 3;
        float c = smix[2 * hc + d + hc * s] * inv * a.w_scale[2] + a.w_base[2 * hc + d + hc * s];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        const float ex = __expf(c - mx);
        float den = ex + __shfl_xor_sync(0xffffffffu, ex, 4);
        den += __shfl_xor_sync(0xffffffffu, den, 8);
        c = ex / den + a.hc_eps;
        {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        for (int it = 1; it < a.iters; ++it) {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 4);
            sm += __shfl_xor_sync(0xffffffffu, sm, 8);
            c = c / (a.hc_eps + sm);
            sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        if (b == 0 && lane < 16) a.comb[d * hc + s] = c;
    }
    __syncthreads();
    if (tid < HC2_EB) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) acc += s_pre[s] * sR[s][tid];
        s_mixed[tid] = acc;
    }
    // ---- phase 3's total, without the second grid barrier: mixed^2 summed over the grid is
    // sum_{s,s'} pre[s] pre[s'] G[s][s'], and every G[s][s'] was published before the first barrier.
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < HC_G; ++k) {
        int ga = 0, gb = 0;
        hc_gtri(k, ga, gb);
        const float wgt = ga == gb ? 1.0f : 2.0f;   // the off-diagonal entries appear twice
        tot += wgt * s_pre[ga] * s_pre[gb] * smix[HC_MIX + 1 + k];
    }
    const float inv2 = rsqrtf(tot / (float) n_embd + a.norm_eps);
    if (tid < HC2_EB) {
        const int e = e0 + tid;
        const float xv = s_mixed[tid] * inv2 * a.norm_w[e];
        a.x[e] = xv;
        q8_1_store_warp(xv, (block_q8_1*) a.xq + e / 32, lane);
    }
}
// ---- hc3, split in two (MAYA_GLM_HC_SPLIT): hc3_block's two halves as their own kernels, the kernel boundary in
// place of the grid barrier (32 blocks either way).  phase 1 publishes `part` (24 mix rows, the sum of squares and
// the 10 Gram rows) and writes R_new; the tail reduces those rows, runs the gates and the Sinkhorn, and finishes
// mixed/x/q8_1 from R_new (or R_old when there is no block_out).  Same arithmetic, same association, same warp
// layout - the isolated probe measured 1.63x with x/comb/pre/post/Rnew/xq bit-identical, and the engine's ABBA
// token md5 pins it.  hc3_block itself is untouched, so MAYA_GLM_HC_SPLIT unset is hc3_kernel statement for statement.
__device__ __forceinline__ void hc3_phase1_body(const HcArgs& a, const unsigned int nb, const int b) {
    const int hc = 4;
    const int n_embd = a.n_embd;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e0 = b * HC2_EB;
    __shared__ float sR[4][HC2_EB];
    __shared__ float sred[32];
    // the weights first: warp w owns mix rows w, w + 8, w + 16; per row and stream segment d a lane loads the 4 bf16
    // values j = 4 * lane .. 4 * lane + 3 of [e0, e0 + 128)
    uint2 wv[3][4];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int m = warp + 8 * r;
        const uint16_t* wr = a.w_fn + (size_t) m * (hc * n_embd) + e0 + 4 * lane;
#pragma unroll
        for (int d = 0; d < 4; ++d) wv[r][d] = *(const uint2*) (wr + (size_t) d * n_embd);
    }
    // R_new for this block's 4 x 128 values (thread t: stream t / 64... two values per thread)
    float ss = 0.0f;
    for (int i = tid; i < 4 * HC2_EB; i += HC_THREADS) {
        const int d = i / HC2_EB, j = i - d * HC2_EB, e = e0 + j;
        float r;
        if (a.block_out != nullptr) {
            r = a.block_out[e] * a.post_in[d];
#pragma unroll
            for (int s = 0; s < hc; ++s) r += a.comb_in[d * hc + s] * a.R_old[s * n_embd + e];
            a.R_new[d * n_embd + e] = r;
        } else {
            r = a.R_old[d * n_embd + e];
        }
        sR[d][j] = r;
        ss += r * r;
    }
    __syncthreads();
    float* part = a.part;   // [m][block]: 25 rows of nb partials (the 25th: the sum of squares)
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int m = warp + 8 * r;
        float acc = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const uint2 w = wv[r][d];
            const float* x = &sR[d][4 * lane];
            acc += __uint_as_float(w.x << 16) * x[0] + __uint_as_float(w.x & 0xffff0000u) * x[1] +
                   __uint_as_float(w.y << 16) * x[2] + __uint_as_float(w.y & 0xffff0000u) * x[3];
        }
        acc = warp_sum(acc);
        if (lane == 0) part[(size_t) m * nb + b] = acc;
    }
    ss = block_sum(ss, sred);
    if (tid == 0) part[(size_t) HC_MIX * nb + b] = ss;
    // this block's Gram contribution: one warp per entry (8 warps cover 10 in two passes), over the
    // segment already in sR - no extra __syncthreads, no extra pass over memory
    for (int k = warp; k < HC_G; k += 8) {
        int ga = 0, gb = 0;
        hc_gtri(k, ga, gb);
        float gt = 0.0f;
        for (int i = lane; i < HC2_EB; i += 32) gt += sR[ga][i] * sR[gb][i];
        gt = warp_sum(gt);
        if (lane == 0) part[(size_t) (HC_MIX + 1 + k) * nb + b] = gt;
    }
}

__device__ __forceinline__ void hc3_tail_body(const HcArgs& a, const unsigned int nb, const int b) {
    const int hc = 4;
    const int n_embd = a.n_embd;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e0 = b * HC2_EB;
    // the tail's R: phase 1's R_new when block_out asked for it, R_old otherwise (hc3_block had them in sR)
    const float* Rn = a.block_out != nullptr ? a.R_new : a.R_old;
    float* part = a.part;   // [m][block]: 25 rows of nb partials (the 25th: the sum of squares)
    __shared__ float smix[HC_MIX + 1 + HC_G];
    __shared__ float s_pre[4];
    __shared__ float s_mixed[HC2_EB];
    // the 25 totals: warp w reduces rows w, w + 8, w + 16 (and warp 0 row 24), one partial per lane
    for (int m = warp; m < HC_MIX + 1 + HC_G; m += 8) {
        const float v = lane < (int) nb ? __ldcg(&part[(size_t) m * nb + lane]) : 0.0f;
        const float t = warp_sum(v);
        if (lane == 0) smix[m] = t;
    }
    __syncthreads();
    const float inv = rsqrtf(smix[24] / (float) (hc * n_embd) + a.norm_eps);
    if (warp == 0) {
        if (lane < hc) {
            const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
            s_pre[lane] = pre_v;
            if (b == 0) {
                a.pre[lane] = pre_v;
                a.post[lane] = 2.0f * dsigmoid(smix[hc + lane] * inv * a.w_scale[1] + a.w_base[hc + lane]);
            }
        }
        const int l = lane & 15, d = l >> 2, s = l & 3;
        float c = smix[2 * hc + d + hc * s] * inv * a.w_scale[2] + a.w_base[2 * hc + d + hc * s];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        const float ex = __expf(c - mx);
        float den = ex + __shfl_xor_sync(0xffffffffu, ex, 4);
        den += __shfl_xor_sync(0xffffffffu, den, 8);
        c = ex / den + a.hc_eps;
        {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        for (int it = 1; it < a.iters; ++it) {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 4);
            sm += __shfl_xor_sync(0xffffffffu, sm, 8);
            c = c / (a.hc_eps + sm);
            sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        if (b == 0 && lane < 16) a.comb[d * hc + s] = c;
    }
    __syncthreads();
    if (tid < HC2_EB) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) acc += s_pre[s] * Rn[s * n_embd + e0 + tid];
        s_mixed[tid] = acc;
    }
    // ---- phase 3's total, without the second grid barrier: mixed^2 summed over the grid is
    // sum_{s,s'} pre[s] pre[s'] G[s][s'], and every G[s][s'] was published before the first barrier.
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < HC_G; ++k) {
        int ga = 0, gb = 0;
        hc_gtri(k, ga, gb);
        const float wgt = ga == gb ? 1.0f : 2.0f;   // the off-diagonal entries appear twice
        tot += wgt * s_pre[ga] * s_pre[gb] * smix[HC_MIX + 1 + k];
    }
    const float inv2 = rsqrtf(tot / (float) n_embd + a.norm_eps);
    if (tid < HC2_EB) {
        const int e = e0 + tid;
        const float xv = s_mixed[tid] * inv2 * a.norm_w[e];
        a.x[e] = xv;
        q8_1_store_warp(xv, (block_q8_1*) a.xq + e / 32, lane);
    }
}

__global__ void __launch_bounds__(HC_THREADS) hc3_phase1_kernel(const STRATA_GRID_CONSTANT HcArgs a) {
    hc3_phase1_body(a, gridDim.x, blockIdx.x);   // 32 blocks, hc3_block's phase 1 (no barrier)
}
__global__ void __launch_bounds__(HC_THREADS) hc3_tail_kernel(const STRATA_GRID_CONSTANT HcArgs a) {
    hc3_tail_body(a, gridDim.x, blockIdx.x);     // the same 32 blocks' tails, after the kernel boundary
}
__global__ void __launch_bounds__(HC_THREADS) hc3_kernel(const STRATA_GRID_CONSTANT HcArgs a) {
    hc3_block(a, gridDim.x, blockIdx.x);   // 32 blocks
}
// MAYA_GLM_ROWS_BATCH: the rows of a batched decode step in one launch - row y's blocks are hc3_kernel's for its
// args (its own partials and barrier counter): the same block function, so each row's arithmetic is meant to be the
// one-row kernel's (glm_rows_kernels_test compares them bitwise)
struct HcBatch {
    HcArgs a[kMaxMvNt];
};
__global__ void __launch_bounds__(HC_THREADS) hc3_rows_kernel(const STRATA_GRID_CONSTANT HcBatch rb) {
    hc3_block(rb.a[blockIdx.y], gridDim.x, blockIdx.x);
}
#ifdef STRATA_USE_MUSA
__global__ void __launch_bounds__(HC_THREADS) hc3_phase1_rows_kernel(const STRATA_GRID_CONSTANT HcBatch rb) {
    hc3_phase1_body(rb.a[blockIdx.y], gridDim.x, blockIdx.x);
}
__global__ void __launch_bounds__(HC_THREADS) hc3_tail_rows_kernel(const STRATA_GRID_CONSTANT HcBatch rb) {
    hc3_tail_body(rb.a[blockIdx.y], gridDim.x, blockIdx.x);
}
#endif

__global__ void hc_post_kernel(const float* __restrict__ block_out, const float* __restrict__ R_old,
                               const float* __restrict__ post, const float* __restrict__ comb, int n_embd,
                               float* __restrict__ R_new) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4 * n_embd) return;
    const int d = idx / n_embd, e = idx - d * n_embd;
    float acc = block_out[e] * post[d];
#pragma unroll
    for (int s = 0; s < 4; ++s) acc += comb[d * 4 + s] * R_old[s * n_embd + e];
    R_new[idx] = acc;
}

__global__ void head_prep_kernel(const float* __restrict__ R, const float* __restrict__ norm_w, float eps,
                                 int n_embd, float* __restrict__ x, block_q8_1* __restrict__ xq) {
    __shared__ float sred[32];
    __shared__ float sm[4096];
    const int tid = threadIdx.x, lane = tid & 31;
    float ss = 0.0f;
    for (int e = tid; e < n_embd; e += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < 4; ++s) acc += R[e + (size_t) n_embd * s];
        acc = acc / 4.0f;
        sm[e] = acc;
        ss += acc * acc;
    }
    ss = block_sum(ss, sred);
    const float inv = rsqrtf(ss / (float) n_embd + eps);
    for (int e = tid; e < n_embd; e += blockDim.x) {
        const float v = sm[e] * inv * norm_w[e];
        x[e] = v;
        q8_1_store_warp(v, xq + e / 32, lane);
    }
}

__global__ void embed_streams_kernel(const float* __restrict__ emb, float* __restrict__ R, int n_embd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4 * n_embd) return;
    R[idx] = emb[idx % n_embd];
}

// ---------------------------------------------------------------- KDA
// roles 3..10 with head_dim 128: the same per-lane j sequence (lane, lane+32, lane+64, lane+96) and the same FMAs as
// the scalar loop below, but with the quarter's row count and the inner 4-step loop as compile-time bounds so both
// unroll.  The runtime-bound loop is what makes this stage latency-bound: isolated 27.1 -> 19.2 us/call (1.41x).
// Bit identical by construction - only the instructions the compiler is allowed to schedule change.
__device__ __forceinline__ void kda_gate_rows_hd128(const KdaPrepArgs& a, int h, int role, int quarter,
                                                    const uint16_t* __restrict__ W, const float* __restrict__ sv) {
    constexpr int HD = 128;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bool is_g1 = role < 7;
    const int rbase = quarter * (HD / 4) + warp * (HD / 16);
#pragma unroll
    for (int r = rbase; r < rbase + HD / 16; ++r) {
        const int c = h * HD + r;
        const uint16_t* wr = W + (size_t) c * HD;
        float acc = 0.0f;
#pragma unroll
        for (int jj = 0; jj < HD / 32; ++jj) {
            const int j = lane + 32 * jj;
            acc += bf(wr[j]) * sv[j];
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            if (is_g1) {
                const float v = acc + a.dt_bias[c];
                a.g1[c] = a.lower_bound * dsigmoid(-v * a.ssm_a[h]);
            } else {
                a.g2[c] = acc;
            }
        }
    }
}

// one block of kda_prep (head h, role) - the one-layer kernel's and the layers' (kda_layers) alike
template <bool WIDE>
__device__ __forceinline__ void kda_prep_block(const KdaPrepArgs& a, int h, int role) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hd = a.head_dim;
    const int d_inner = a.n_head * hd;
    __shared__ float sred[32];
    __shared__ float sv[128];
    if (role < 3) {
        const int c = h * hd + tid;
        const int hist = a.d_conv - 1;
        float* st = a.conv_state + (size_t) role * d_inner * hist + (size_t) hist * c;
        const float* w = a.conv_w[role] + (size_t) a.d_conv * c;
        const float xp = a.proj[role][c];
        float acc = 0.0f;
        for (int tap = 0; tap < hist; ++tap) acc += w[tap] * st[tap];
        acc += w[hist] * xp;
        float y = acc / (1.0f + __expf(-acc));
        for (int j = 0; j + 1 < hist; ++j) st[j] = st[j + 1];
        st[hist - 1] = xp;
        if (role < 2) {
            const float ss = block_sum(y * y, sred);
            y = y * rsqrtf(ss + 1e-6f);
        }
        a.out[role][c] = y;
        return;
    }
    // roles 3..6: g1 = lb * sigmoid(-(f_b . fa + dt_bias) * ssm_a[h]) for a quarter of the head's rows each;
    // roles 7..10: g2 = g_b . ga, likewise (a quarter = 32 rows: 8 per warp)
    const bool is_g1 = role < 7;
    const int quarter = (role - 3) & 3;
    const float* in = is_g1 ? a.fa : a.ga;
    const uint16_t* W = is_g1 ? a.f_b : a.g_b;
    sv[tid] = in[tid];
    __syncthreads();
    if constexpr (WIDE) {
        if (hd == 128) {
            kda_gate_rows_hd128(a, h, role, quarter, W, sv);
            return;
        }
    }
    const int rbase = quarter * (hd / 4) + warp * (hd / 16);
    for (int r = rbase; r < rbase + hd / 16; ++r) {
        const int c = h * hd + r;
        const uint16_t* wr = W + (size_t) c * hd;
        float acc = 0.0f;
        for (int j = lane; j < hd; j += 32) acc += bf(wr[j]) * sv[j];
        acc = warp_sum(acc);
        if (lane == 0) {
            if (is_g1) {
                const float v = acc + a.dt_bias[c];
                a.g1[c] = a.lower_bound * dsigmoid(-v * a.ssm_a[h]);
            } else {
                a.g2[c] = acc;
            }
        }
    }
}

template <bool WIDE>
__global__ void __launch_bounds__(128) kda_prep_kernel(const STRATA_GRID_CONSTANT KdaPrepArgs a) {
    kda_prep_block<WIDE>(a, blockIdx.x, blockIdx.y);
}
struct KdaPrepBatch {
    KdaPrepArgs a[kKdaLayers];
};
template <bool WIDE>
__global__ void __launch_bounds__(128) kda_prep_layers_kernel(const STRATA_GRID_CONSTANT KdaPrepBatch b) {
    kda_prep_block<WIDE>(b.a[blockIdx.z], blockIdx.x, blockIdx.y);
}

// one block (head h) of kda_rec; out == nullptr: the state only (a commit's replay)
__device__ __forceinline__ void kda_rec_block(const float* __restrict__ q, const float* __restrict__ k,
                                              const float* __restrict__ v, const float* __restrict__ g1,
                                              const float* __restrict__ beta_raw, float* __restrict__ state,
                                              const float* __restrict__ g2, const float* __restrict__ norm_w,
                                              float eps, block_q8_1* __restrict__ out, int h) {
    constexpr int HD = 128;
    const int t = threadIdx.x, j = t & (HD - 1), half = t >> 7, lane = t & 31;
    __shared__ float sq[HD], sk[HD], sdec[HD], sdel[HD];
    __shared__ float sacc[2][HD];
    __shared__ float sred[32];
    if (t < HD) {
        sq[t] = q[h * HD + t];
        sk[t] = k[h * HD + t];
        sdec[t] = __expf(g1[h * HD + t]);
    }
    const float b = 1.0f / (1.0f + expf(-beta_raw[h]));
    __syncthreads();
    float* Sh = state + (size_t) h * HD * HD;
    float reg[64];
    float A = 0.0f;
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) {
        const int i = half * 64 + ii;
        const float s = Sh[i * HD + j] * sdec[i];
        reg[ii] = s;
        A += s * sk[i];
    }
    sacc[half][j] = A;
    __syncthreads();
    if (half == 0) sdel[j] = b * (v[h * HD + j] - (sacc[0][j] + sacc[1][j]));
    __syncthreads();
    const float dl = sdel[j];
    float O = 0.0f;
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) {
        const int i = half * 64 + ii;
        const float s2 = reg[ii] + sk[i] * dl;
        Sh[i * HD + j] = s2;
        O += s2 * sq[i];
    }
    __syncthreads();
    if (out == nullptr) return;   // (uniform: the whole block)
    sacc[half][j] = O;
    __syncthreads();
    const float o = (sacc[0][j] + sacc[1][j]) * rsqrtf((float) HD);
    // out gate over the head (threads 0..127 own j; the upper half mirrors and does not write)
    float ss = half == 0 ? o * o : 0.0f;
    ss = block_sum(ss, sred);
    const float inv = rsqrtf(ss / (float) HD + eps);
    if (half == 0) {
        const float gv = o * inv * norm_w[j] * dsigmoid(g2[h * HD + j]);
        q8_1_store_warp(gv, out + h * (HD / 32) + (j >> 5), lane);
    }
}

__global__ void __launch_bounds__(256) kda_rec_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                                      const float* __restrict__ v, const float* __restrict__ g1,
                                                      const float* __restrict__ beta_raw, float* __restrict__ state,
                                                      const float* __restrict__ g2, const float* __restrict__ norm_w,
                                                      float eps, int n_head, block_q8_1* __restrict__ out) {
    kda_rec_block(q, k, v, g1, beta_raw, state, g2, norm_w, eps, out, blockIdx.x);
}
struct KdaRecBatch {
    KdaRecArgs a[kKdaLayers];
    float eps;
};
__global__ void __launch_bounds__(256) kda_rec_layers_kernel(const STRATA_GRID_CONSTANT KdaRecBatch b) {
    const KdaRecArgs& r = b.a[blockIdx.y];
    kda_rec_block(r.q, r.k, r.v, r.g1, r.beta_raw, r.state, r.g2, r.norm_w, b.eps, (block_q8_1*) r.out, blockIdx.x);
}
#ifdef STRATA_USE_MUSA
// Fused 2-token KDA recurrence on MUSA mp_22: 1024 threads (8 physical waves, IPT=16 regs/thread),
// reads & writes the 4 MB state matrix ONCE for both speculative tokens (2.50x faster on MTT S4000).
template <int BS>
__global__ void __launch_bounds__(BS) kda_rec_2tok_kernel(
    const float* __restrict__ q0, const float* __restrict__ k0, const float* __restrict__ v0,
    const float* __restrict__ g1_0, const float* __restrict__ b0, const float* __restrict__ g2_0,
    block_q8_1* __restrict__ out0,
    const float* __restrict__ q1, const float* __restrict__ k1, const float* __restrict__ v1,
    const float* __restrict__ g1_1, const float* __restrict__ b1, const float* __restrict__ g2_1,
    block_q8_1* __restrict__ out1,
    float* __restrict__ state, const float* __restrict__ norm_w, float eps) {
    constexpr int HD = 128, NH = BS / HD, IPT = HD / NH;
    const int h = (int) blockIdx.x, t = (int) threadIdx.x, j = t & (HD - 1), hf = t >> 7, lane = t & 31;
    __shared__ float sq[2][HD], sk[2][HD], sdec[2][HD], sdel[HD], sacc[NH][HD], sred[8];
    if (t < HD) {
        sq[0][t] = q0[h * HD + t]; sk[0][t] = k0[h * HD + t]; sdec[0][t] = __expf(g1_0[h * HD + t]);
        sq[1][t] = q1[h * HD + t]; sk[1][t] = k1[h * HD + t]; sdec[1][t] = __expf(g1_1[h * HD + t]);
    }
    const float bv0 = 1.0f / (1.0f + expf(-b0[h]));
    const float bv1 = 1.0f / (1.0f + expf(-b1[h]));
    __syncthreads();
    float* Sh = state + (size_t) h * HD * HD;
    float reg[IPT];
    float A0 = 0.0f;
#pragma unroll
    for (int ii = 0; ii < IPT; ++ii) {
        const int i = hf * IPT + ii;
        const float s = Sh[i * HD + j] * sdec[0][i];
        reg[ii] = s;
        A0 += s * sk[0][i];
    }
    sacc[hf][j] = A0;
    __syncthreads();
    if (hf == 0) {
        float At = 0.0f;
#pragma unroll
        for (int p = 0; p < NH; ++p) At += sacc[p][j];
        sdel[j] = bv0 * (v0[h * HD + j] - At);
    }
    __syncthreads();
    const float dl0 = sdel[j];
    float O0 = 0.0f, A1 = 0.0f;
#pragma unroll
    for (int ii = 0; ii < IPT; ++ii) {
        const int i = hf * IPT + ii;
        const float s2 = reg[ii] + sk[0][i] * dl0;
        O0 += s2 * sq[0][i];
        const float s3 = s2 * sdec[1][i];
        reg[ii] = s3;
        A1 += s3 * sk[1][i];
    }
    sacc[hf][j] = O0;
    __syncthreads();
    float o0 = 0.0f, o1 = 0.0f;
    if (hf == 0) {
#pragma unroll
        for (int p = 0; p < NH; ++p) o0 += sacc[p][j];
        o0 *= rsqrtf((float) HD);
    }
    __syncthreads();
    sacc[hf][j] = A1;
    __syncthreads();
    if (hf == 0) {
        float At = 0.0f;
#pragma unroll
        for (int p = 0; p < NH; ++p) At += sacc[p][j];
        sdel[j] = bv1 * (v1[h * HD + j] - At);
    }
    __syncthreads();
    const float dl1 = sdel[j];
    float O1 = 0.0f;
#pragma unroll
    for (int ii = 0; ii < IPT; ++ii) {
        const int i = hf * IPT + ii;
        const float s2 = reg[ii] + sk[1][i] * dl1;
        Sh[i * HD + j] = s2;
        O1 += s2 * sq[1][i];
    }
    sacc[hf][j] = O1;
    __syncthreads();
    if (hf == 0) {
#pragma unroll
        for (int p = 0; p < NH; ++p) o1 += sacc[p][j];
        o1 *= rsqrtf((float) HD);
        const float s0 = warp_sum(o0 * o0), s1 = warp_sum(o1 * o1);
        if (lane == 0) { sred[j >> 5] = s0; sred[4 + (j >> 5)] = s1; }
    }
    __syncthreads();
    if (hf == 0) {
        const float ss0 = sred[0] + sred[1] + sred[2] + sred[3];
        const float ss1 = sred[4] + sred[5] + sred[6] + sred[7];
        const float nw = norm_w[j];
        const float gv0 = o0 * rsqrtf(ss0 / (float) HD + eps) * nw * dsigmoid(g2_0[h * HD + j]);
        const float gv1 = o1 * rsqrtf(ss1 / (float) HD + eps) * nw * dsigmoid(g2_1[h * HD + j]);
        q8_1_store_warp(gv0, out0 + h * (HD / 32) + (j >> 5), lane);
        q8_1_store_warp(gv1, out1 + h * (HD / 32) + (j >> 5), lane);
    }
}
#endif

// the DSA latent cache is FP16 (uint16_t bits): read / written in F32
__device__ __forceinline__ float lat_f(uint16_t v) { return __half2float(__ushort_as_half(v)); }
__device__ __forceinline__ uint16_t lat_h(float v) { return __half_as_ushort(__float2half(v)); }
// the INT8 latent records (lat8_rec_bytes): value c of the record at rec
__device__ __forceinline__ float lat8_f(const uint8_t* rec, int kv_lora, int c) {
    return (float) ((const int8_t*) rec)[c] * __half2float(((const __half*) (rec + kv_lora))[c >> 5]);
}
// latent value c of cell: FP16 rows or INT8 records
__device__ __forceinline__ float lat_any(const uint16_t* lat, bool q8, int kv_lora, int cell, int c) {
    return q8 ? lat8_f((const uint8_t*) lat + (size_t) lat8_rec_bytes(kv_lora) * cell, kv_lora, c)
              : lat_f(lat[(size_t) kv_lora * cell + c]);
}
// one latent row into its INT8 record: lane l of the warp holding values [32 w, 32 w + 32) stores value c
__device__ __forceinline__ void lat8_store_warp(float y, uint8_t* rec, int kv_lora, int c, int lane) {
    float amax = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half d16 = __float2half(amax / 127.0f);
    const float d = __half2float(d16);
    const int q = d > 0.0f ? max(-127, min(127, __float2int_rn(y / d))) : 0;
    ((int8_t*) rec)[c] = (int8_t) q;
    if (lane == 0) ((__half*) (rec + kv_lora))[c >> 5] = d16;
}
// value c of a latent row y into row `row` of a cache (FP16 rows, or INT8 records written by whole warps)
__device__ __forceinline__ void lat_put(uint16_t* lat, int64_t row, float y, bool q8, int kv_lora, int c) {
    if (q8)
        lat8_store_warp(y, (uint8_t*) lat + (size_t) lat8_rec_bytes(kv_lora) * row, kv_lora, c, c & 31);
    else
        lat[(size_t) kv_lora * row + c] = lat_h(y);
}
// ---------------------------------------------------------------- DSA
__global__ void __launch_bounds__(512) dsa_prep_kernel(const STRATA_GRID_CONSTANT DsaPrepArgs a) {
    __shared__ float sred[32];
    const int tid = threadIdx.x, lane = tid & 31;
    if (blockIdx.x == 0) {
        if (a.qr_raw == nullptr) return;   // the caches only (the one-GPU MTP decode's NextN cache fill)
        // q_a norm -> qr (f32) and qr_q (q8_1); q_lora <= 2048 (stride 512 keeps warps on 32-runs)
        float vals[4];
        float ss = 0.0f;
        int n = 0;
        for (int e = tid; e < a.q_lora; e += 512, ++n) {
            vals[n] = a.qr_raw[e];
            ss += vals[n] * vals[n];
        }
        ss = block_sum(ss, sred);
        const float inv = rsqrtf(ss / (float) a.q_lora + a.eps);
        n = 0;
        for (int e = tid; e < a.q_lora; e += 512, ++n) {
            const float y = vals[n] * inv * a.q_a_norm[e];
            a.qr[e] = y;
            q8_1_store_warp(y, (block_q8_1*) a.qr_q + e / 32, lane);
        }
        return;
    }
    if (blockIdx.x == 1) {
        float v = tid < a.kv_lora ? a.kv_raw[tid] : 0.0f;
        const float ss = block_sum(v * v, sred);
        const float inv = rsqrtf(ss / (float) a.kv_lora + a.eps);
        if (tid < a.kv_lora) {   // (kv_lora % 32 == 0: whole warps)
            const float y = v * inv * a.kv_norm[tid];
            if (a.lat != nullptr) lat_put(a.lat, a.p, y, a.lat_q8, a.kv_lora, tid);
            if (a.lat_host != nullptr) {   // KV streaming: the host copy, and the block's VRAM slot when it is resident
                lat_put(a.lat_host, a.p, y, a.lat_q8, a.kv_lora, tid);
                const int sl = a.lat_table[a.p / a.lat_page];
                if (sl >= 0) lat_put(a.lat_slots, (int64_t) sl * a.lat_page + a.p % a.lat_page, y, a.lat_q8, a.kv_lora, tid);
            }
        }
        return;
    }
    // block 2: the indexer key (layer norm) and the compressor gate into their caches; the pool
    const int K = a.idx_key;
    const float v = tid < K ? a.ik_raw[tid] : 0.0f;
    const float s1 = block_sum(v, sred);
    const float s2 = block_sum(v * v, sred);
    const float mu = s1 / (float) K;
    const float inv = rsqrtf(s2 / (float) K - mu * mu + a.eps);
    if (tid < K) {
        a.ik_cache[(size_t) K * (a.p % a.ring) + tid] = (v - mu) * inv * a.k_norm_w[tid] + a.k_norm_b[tid];
        a.ig_cache[(size_t) K * (a.p % a.ring) + tid] = a.ig_raw[tid];
    }
    if ((a.p + 1) % a.kpool != 0) return;
    __syncthreads();
    __threadfence_block();
    const int pi = (a.p + 1) / a.kpool - 1;
    if (tid < K) {
        float lg[16];
        float mx = -INFINITY;
        for (int m = 0; m < a.kpool; ++m) {
            lg[m] = a.ig_cache[(size_t) tid + (size_t) K * ((pi * a.kpool + m) % a.ring)] + a.ape[tid + K * m];
            mx = fmaxf(mx, lg[m]);
        }
        float den = 0.0f;
        for (int m = 0; m < a.kpool; ++m) {
            lg[m] = expf(lg[m] - mx);
            den += lg[m];
        }
        float acc = 0.0f;
        for (int m = 0; m < a.kpool; ++m)
            acc += (lg[m] / den) * a.ik_cache[(size_t) tid + (size_t) K * ((pi * a.kpool + m) % a.ring)];
        a.pooled[(size_t) tid + (size_t) K * pi] = acc;
    }
}

__device__ __forceinline__ void dsa_score_block(const float* __restrict__ iq, const float* __restrict__ pooled,
                                                const float* __restrict__ iw, int key_dim, int idx_heads, int n_pools,
                                                float* __restrict__ score);
__global__ void __launch_bounds__(256) dsa_score_kernel(const float* __restrict__ iq, const float* __restrict__ pooled,
                                                        const float* __restrict__ iw, int key_dim, int idx_heads,
                                                        int n_pools, float* __restrict__ score) {
    dsa_score_block(iq, pooled, iw, key_dim, idx_heads, n_pools, score);
}
// dsa_score of several rows (different sequences) in one launch: blockIdx.y the row, its blocks dsa_score_kernel's (a
// row's blocks past its own (n_pools + 7) / 8 return at once)
__global__ void __launch_bounds__(256) dsa_score_rows_kernel(DsaScoreRows a, int key_dim, int idx_heads) {
    const int r = blockIdx.y;
    if ((int) blockIdx.x * (int) (blockDim.x >> 5) >= a.n_pools[r]) return;
    dsa_score_block(a.iq[r], a.pooled[r], a.iw[r], key_dim, idx_heads, a.n_pools[r], a.score[r]);
}
__device__ __forceinline__ void dsa_score_block(const float* __restrict__ iq, const float* __restrict__ pooled,
                                                const float* __restrict__ iw, int key_dim, int idx_heads, int n_pools,
                                                float* __restrict__ score) {
    extern __shared__ float s_iq[];   // idx_heads * key_dim, then idx_heads weights
    float* s_iw = s_iq + idx_heads * key_dim;
    for (int i = threadIdx.x; i < idx_heads * key_dim; i += blockDim.x) s_iq[i] = iq[i];
    for (int i = threadIdx.x; i < idx_heads; i += blockDim.x) s_iw[i] = iw[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= n_pools) return;
    const float* pk = pooled + (size_t) key_dim * p;
    float acc = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        float dot = 0.0f;
        for (int e = lane; e < key_dim; e += 32) dot += s_iq[h * key_dim + e] * pk[e];
        dot = warp_sum(dot);
        acc += fmaxf(dot, 0.0f) * s_iw[h];
    }
    if (lane == 0) score[p] = acc;
}

// The indexer's scores, take two (MAYA_GLM_DSA_SCORE2, glm_attn_bench), idx_heads 32 x key_dim 128 only: each pool's
// arithmetic is dsa_score_block's - every head's dot from the lane's four products in key order, the butterfly,
// fmaxf(dot, 0) * w summed over the heads in order - so the same bits.  What changes is around it: dsa_score_kernel
// fills 16 KB of query into LDS for every 8 pools; here a grid of a few blocks a CU fills it once a block (or each lane
// keeps its 128 query values in registers: QR) and its warps loop over the pools, P at a time (independent chains),
// the butterfly across the VALU's lanes (L: warp_sum_lanes) or through the shuffles.
constexpr int kDsaH = 32, kDsaK = 128;
template<bool QR, bool L, int P>
__global__ void __launch_bounds__(256) dsa_score2_kernel(const float* __restrict__ iq, const float* __restrict__ pooled,
                                                         const float* __restrict__ iw, int n_pools, float* __restrict__ score) {
    __shared__ float s_iq[QR ? 1 : kDsaH * kDsaK];
    __shared__ float s_iw[kDsaH];
    const int lane = threadIdx.x & 31;
    float q[QR ? kDsaH * 4 : 1];
    if constexpr (QR) {
#pragma unroll
        for (int h = 0; h < kDsaH; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i) q[h * 4 + i] = iq[h * kDsaK + lane + 32 * i];
    } else {
        for (int i = threadIdx.x; i < kDsaH * kDsaK; i += blockDim.x) s_iq[i] = iq[i];
    }
    if (threadIdx.x < kDsaH) s_iw[threadIdx.x] = iw[threadIdx.x];
    __syncthreads();
    const int nw = gridDim.x * (blockDim.x >> 5);
    for (int p0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * P; p0 < n_pools; p0 += nw * P) {
        float pk[P][4], acc[P];
#pragma unroll
        for (int j = 0; j < P; ++j) {
            acc[j] = 0.0f;
            const float* pj = pooled + (size_t) kDsaK * min(p0 + j, n_pools - 1);   // (past the end: the last pool, unwritten)
#pragma unroll
            for (int i = 0; i < 4; ++i) pk[j][i] = pj[lane + 32 * i];
        }
#pragma unroll
        for (int h = 0; h < kDsaH; ++h) {
            float dot[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                dot[j] = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) dot[j] += (QR ? q[h * 4 + i] : s_iq[h * kDsaK + lane + 32 * i]) * pk[j][i];
            }
#pragma unroll
            for (int j = 0; j < P; ++j) dot[j] = wsum<L>(dot[j]);
#pragma unroll
            for (int j = 0; j < P; ++j) acc[j] += fmaxf(dot[j], 0.0f) * s_iw[h];
        }
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < P; ++j)
                if (p0 + j < n_pools) score[p0 + j] = acc[j];
        }
    }
}

__device__ __forceinline__ void dsa_select_block(const float* __restrict__ score, int n_vis, int kpool, int top_pools,
                                                 int n_sel, int pos, int* __restrict__ cells);
__global__ void __launch_bounds__(1024) dsa_select_kernel(const float* __restrict__ score, int n_vis, int kpool,
                                                          int top_pools, int n_sel, int pos, int* __restrict__ cells) {
    dsa_select_block(score, n_vis, kpool, top_pools, n_sel, pos, cells);
}
// dsa_select of several rows (different sequences) in one launch: a block a row, each dsa_select_kernel's own code
__global__ void __launch_bounds__(1024) dsa_select_rows_kernel(DsaSelectRows a, int kpool) {
    const int r = blockIdx.x;
    dsa_select_block(a.score[r], a.n_vis[r], kpool, a.top_pools[r], a.n_sel[r], a.pos[r], a.cells[r]);
}
__device__ __forceinline__ void dsa_select_block(const float* __restrict__ score, int n_vis, int kpool, int top_pools,
                                                 int n_sel, int pos, int* __restrict__ cells) {
    for (int i = threadIdx.x; i < n_sel; i += blockDim.x) cells[i] = -1;
    __syncthreads();
    // the top pools in rank order (score descending, ties by the lower index), O(n_vis) - src/kernels/cuda/dsa_topk.cuh
    if (n_vis > 0) strata::kernels::dsa::select_top_pools(score, n_vis, min(top_pools, n_vis), kpool, cells);
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int m = 0; m < kpool - 1; ++m) {
            const int cell = n_vis * kpool + m;
            if (cell <= pos) cells[top_pools * kpool + m] = cell;
        }
    }
}

// One block per head: q_abs = wk_b_h . q_h (kv_lora rows of qk_nope), scores over the selected latents,
// softmax, ctx, out = wv_b_h . ctx (v_head rows of kv_lora), q8_1 of out.
__global__ void __launch_bounds__(256) mla_kernel(const float* __restrict__ q, const uint16_t* __restrict__ wk_b,
                                                  const uint16_t* __restrict__ wv_b, const uint16_t* __restrict__ lat,
                                                  const int* __restrict__ cells, int n_sel, int qk_nope, int kv_lora,
                                                  int v_head, block_q8_1* __restrict__ out, bool q8) {
    extern __shared__ float smem[];
    float* s_q = smem;                    // qk_nope
    float* s_qa = s_q + qk_nope;          // kv_lora
    float* s_ctx = s_qa + kv_lora;        // kv_lora
    float* s_out = s_ctx + kv_lora;       // v_head
    float* s_p = s_out + v_head;          // n_sel
    __shared__ float sred[32];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    for (int i = tid; i < qk_nope; i += blockDim.x) s_q[i] = q[(size_t) qk_nope * h + i];
    __syncthreads();
    const uint16_t* wk = wk_b + (size_t) qk_nope * kv_lora * h;
    for (int c = warp; c < kv_lora; c += nw) {
        const uint16_t* wr = wk + (size_t) qk_nope * c;
        float acc = 0.0f;
        for (int e = lane; e < qk_nope; e += 32) acc += bf(wr[e]) * s_q[e];
        acc = warp_sum(acc);
        if (lane == 0) s_qa[c] = acc;
    }
    __syncthreads();
    const float scale = rsqrtf((float) qk_nope);
    for (int s = warp; s < n_sel; s += nw) {
        const int cell = cells[s];
        float dot = -INFINITY;
        if (cell >= 0) {
            float acc = 0.0f;
            for (int e = lane; e < kv_lora; e += 32) acc += s_qa[e] * lat_any(lat, q8, kv_lora, cell, e);
            dot = warp_sum(acc) * scale;
        }
        if (lane == 0) s_p[s] = dot;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int s = tid; s < n_sel; s += blockDim.x) mx = fmaxf(mx, s_p[s]);
    mx = block_max(mx, sred);
    float den = 0.0f;
    for (int s = tid; s < n_sel; s += blockDim.x) {
        const float e = s_p[s] == -INFINITY ? 0.0f : expf(s_p[s] - mx);
        s_p[s] = e;
        den += e;
    }
    den = block_sum(den, sred);
    const float invd = 1.0f / den;
    for (int c = tid; c < kv_lora; c += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_sel; ++s) {
            const int cell = cells[s];
            if (cell >= 0) acc += (s_p[s] * invd) * lat_any(lat, q8, kv_lora, cell, c);
        }
        s_ctx[c] = acc;
    }
    __syncthreads();
    const uint16_t* wv = wv_b + (size_t) kv_lora * v_head * h;
    for (int vv = warp; vv < v_head; vv += nw) {
        const uint16_t* wr = wv + (size_t) kv_lora * vv;
        float acc = 0.0f;
        for (int c = lane; c < kv_lora; c += 32) acc += bf(wr[c]) * s_ctx[c];
        acc = warp_sum(acc);
        if (lane == 0) s_out[vv] = acc;
    }
    __syncthreads();
    for (int vv = tid; vv < v_head; vv += blockDim.x)   // warp-aligned runs of 32
        q8_1_store_warp(s_out[vv], out + ((size_t) v_head * h + vv) / 32, lane);
}

// ---- MLA, take two: the absorbed projections as head-wise GEMVs over the whole GPU (warp per row, 32 rows per
// block - 4 per warp) and the attention proper in between
// out[h * R + r] = W[h][r][:] . in[h * K : h * K + K] (W BF16, rows of K); q8 != nullptr also writes the q8_1
__global__ void __launch_bounds__(256) headwise_gemv_kernel(const uint16_t* __restrict__ W, const float* __restrict__ in,
                                                           int R, int K, float* __restrict__ out,
                                                           block_q8_1* __restrict__ q8) {
    __shared__ float s_o[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = blockIdx.x * 32;   // R % 32 == 0: a block never straddles heads
    const int h = row0 / R;
    const float* x = in + (size_t) h * K;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = row0 + warp * 4 + j;
        const float s = row_dot_bf16(W + (size_t) row * K, x, K, lane);
        if (lane == 0) s_o[warp * 4 + j] = s;
    }
    __syncthreads();
    if (warp == 0) {
        const float v = s_o[lane];
        if (out) out[row0 + lane] = v;
        if (q8) q8_1_store_warp(v, q8 + row0 / 32, lane);
    }
}

// ... the same for ncol columns at once (a verify window's tokens): column c reads in + c * in_s and writes out + c *
// out_s / q8 + c * q8_s blocks; each row's BF16 weights are loaded once for every column, and each (row, column) sum is
// row_dot_bf16's arithmetic, bit for bit
__global__ void __launch_bounds__(256) headwise_gemv_cols_kernel(const uint16_t* __restrict__ W, const float* __restrict__ in,
                                                                int64_t in_s, int R, int K, int ncol,
                                                                float* __restrict__ out, int64_t out_s,
                                                                block_q8_1* __restrict__ q8, int64_t q8_s) {
    __shared__ float s_o[kMaxMvCols][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = blockIdx.x * 32;   // R % 32 == 0: a block never straddles heads
    const int h = row0 / R;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = row0 + warp * 4 + j;
        const uint4* r8 = (const uint4*) (W + (size_t) row * K);
        float s[kMaxMvCols];
#pragma unroll
        for (int c = 0; c < kMaxMvCols; ++c) s[c] = 0.0f;
        for (int k = lane; k < K / 8; k += 32) {
            const uint4 w = r8[k];
#pragma unroll
            for (int c = 0; c < kMaxMvCols; ++c)
                if (c < ncol) {
                    const float4* x4 = (const float4*) (in + c * in_s + (size_t) h * K);
                    const float4 a = x4[2 * k], b = x4[2 * k + 1];
                    s[c] += __uint_as_float(w.x << 16) * a.x + __uint_as_float(w.x & 0xffff0000u) * a.y +
                            __uint_as_float(w.y << 16) * a.z + __uint_as_float(w.y & 0xffff0000u) * a.w +
                            __uint_as_float(w.z << 16) * b.x + __uint_as_float(w.z & 0xffff0000u) * b.y +
                            __uint_as_float(w.w << 16) * b.z + __uint_as_float(w.w & 0xffff0000u) * b.w;
                }
        }
#pragma unroll
        for (int c = 0; c < kMaxMvCols; ++c)
            if (c < ncol) {
                const float v = warp_sum(s[c]);
                if (lane == 0) s_o[c][warp * 4 + j] = v;
            }
    }
    __syncthreads();
    if (warp == 0)
        for (int c = 0; c < ncol; ++c) {
            const float v = s_o[c][lane];
            if (out) out[c * out_s + row0 + lane] = v;
            if (q8) q8_1_store_warp(v, q8 + c * q8_s + row0 / 32, lane);
        }
}

__global__ void __launch_bounds__(256) mla_attn_kernel(const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
                                                       const int* __restrict__ cells, int n_sel, int qk_nope,
                                                       int kv_lora, float* __restrict__ ctx, bool q8) {
    extern __shared__ float smem[];
    float* s_qa = smem;               // kv_lora
    float* s_p = s_qa + kv_lora;      // n_sel
    __shared__ float sred[32];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    for (int i = tid; i < kv_lora; i += blockDim.x) s_qa[i] = q_abs[(size_t) kv_lora * h + i];
    __syncthreads();
    const float scale = rsqrtf((float) qk_nope);
    for (int s = warp; s < n_sel; s += nw) {
        const int cell = cells[s];
        float dot = -INFINITY;
        if (cell >= 0) {
            float acc = 0.0f;
            for (int e = lane; e < kv_lora; e += 32) acc += s_qa[e] * lat_any(lat, q8, kv_lora, cell, e);
            dot = warp_sum(acc) * scale;
        }
        if (lane == 0) s_p[s] = dot;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int s = tid; s < n_sel; s += blockDim.x) mx = fmaxf(mx, s_p[s]);
    mx = block_max(mx, sred);
    float den = 0.0f;
    for (int s = tid; s < n_sel; s += blockDim.x) {
        const float e = s_p[s] == -INFINITY ? 0.0f : expf(s_p[s] - mx);
        s_p[s] = e;
        den += e;
    }
    den = block_sum(den, sred);
    const float invd = 1.0f / den;
    for (int c = tid; c < kv_lora; c += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_sel; ++s) {
            const int cell = cells[s];
            if (cell >= 0) acc += (s_p[s] * invd) * lat_any(lat, q8, kv_lora, cell, c);
        }
        ctx[(size_t) kv_lora * h + c] = acc;
    }
}

// ---- MLA attention, split over the selected cells (flash-decoding): every head reads the SAME latents, so a block
// loads a chunk of MLA_CHUNK latent rows into shared memory once and scores it against ALL heads; per head it keeps
// its chunk's max, sum of exponentials and exp-weighted context, and the combine kernel merges the chunks.  At 2k
// selected cells this reads the latents once per layer instead of once per head (64x less).
// The grid is (chunks, head groups of MLA_HPB): ~20 chunks at 600 cells would leave most SMs idle with every head in
// one block (208 us a call on a V100); a group re-reads its chunk's latents, which is cheap next to the arithmetic.
// The latents stay FP16 in shared memory, as in the cache (34 KB at kv_lora 512; F32 rows were over Turing's 64 KB).
constexpr int MLA_CHUNK = 32;
constexpr int MLA_HPB = 16;
// R15: threads a block for mla_split2_kernel (the decode token path's take-two attention).  At 256 (8 warps) with
// HPB 16 a warp runs TWO heads; at 512 (16 warps) it runs one, which doubles an SM's resident warps from 16 to 32 and
// is the whole of the gain: 556.1 -> 322.4 us a call (-42.0%), bit-identical, measured isolated (/tmp/r15_warps).
// 1024 (32 warps) is 328.0 - past the head count, so the block sits idle in the score phase; 128 is +91%.
constexpr int MLA2_THREADS = 512;
__global__ void __launch_bounds__(256) mla_split_kernel(const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
                                                        const int* __restrict__ cells, int n_sel, int n_head, int qk_nope,
                                                        int kv_lora, float* __restrict__ part, bool q8) {
    extern __shared__ float smem[];
    uint16_t* sL = (uint16_t*) smem;                   // MLA_CHUNK x kv_lora, FP16
    float* sS = smem + MLA_CHUNK * kv_lora / 2;        // MLA_HPB x MLA_CHUNK scores -> weights
    __shared__ int s_cell[MLA_CHUNK];
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const int h0 = blockIdx.y * MLA_HPB, nh = min(MLA_HPB, n_head - h0);
    const int s0 = b * MLA_CHUNK;
    const int ns = min(MLA_CHUNK, n_sel - s0);
    if (tid < MLA_CHUNK) s_cell[tid] = tid < ns ? cells[s0 + tid] : -1;
    __syncthreads();
    for (int i = tid; i < MLA_CHUNK * kv_lora; i += blockDim.x) {
        const int s = i / kv_lora, c = i - s * kv_lora;
        const int cell = s_cell[s];
        sL[i] = cell < 0 ? (uint16_t) 0 : q8 ? lat_h(lat_any(lat, true, kv_lora, cell, c)) : lat[(size_t) kv_lora * cell + c];
    }
    __syncthreads();
    const float scale = rsqrtf((float) qk_nope);
    // scores: a warp per head, the head's q in registers (kv_lora / 32 per lane), one warp reduction per cell
    for (int hh = warp; hh < nh; hh += nw) {
        float q[16];
        const float* qh = q_abs + (size_t) kv_lora * (h0 + hh);
#pragma unroll
        for (int j = 0; j < 16; ++j) q[j] = (lane + 32 * j) < kv_lora ? qh[lane + 32 * j] : 0.0f;
        for (int s = 0; s < MLA_CHUNK; ++s) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if (lane + 32 * j < kv_lora) acc += q[j] * lat_f(sL[s * kv_lora + lane + 32 * j]);
            acc = warp_sum(acc);
            if (lane == 0) sS[hh * MLA_CHUNK + s] = s_cell[s] >= 0 ? acc * scale : -INFINITY;
        }
    }
    __syncthreads();
    // per head: the chunk's max and sum; the scores become exp-weights
    float* pm = part + ((size_t) b * n_head + h0) * (kv_lora + 2);
    for (int hh = warp; hh < nh; hh += nw) {
        const float v = lane < MLA_CHUNK ? sS[hh * MLA_CHUNK + lane] : -INFINITY;
        const float m = warp_max(v);
        const float e = (v == -INFINITY) ? 0.0f : expf(v - m);
        const float l = warp_sum(e);
        if (lane < MLA_CHUNK) sS[hh * MLA_CHUNK + lane] = e;
        if (lane == 0) {
            pm[(size_t) hh * (kv_lora + 2) + kv_lora] = m;
            pm[(size_t) hh * (kv_lora + 2) + kv_lora + 1] = l;
        }
    }
    __syncthreads();
    // exp-weighted context per head over this chunk
    for (int i = tid; i < nh * kv_lora; i += blockDim.x) {
        const int hh = i / kv_lora, c = i - hh * kv_lora;
        float acc = 0.0f;
#pragma unroll 8
        for (int s = 0; s < MLA_CHUNK; ++s) acc += sS[hh * MLA_CHUNK + s] * lat_f(sL[s * kv_lora + c]);
        pm[(size_t) hh * (kv_lora + 2) + c] = acc;
    }
}

__global__ void mla_combine_kernel(const float* __restrict__ part, int n_chunks, int n_head, int kv_lora,
                                   float* __restrict__ ctx) {
    const int h = blockIdx.x;
    float M = -INFINITY;
    for (int b = 0; b < n_chunks; ++b) M = fmaxf(M, part[((size_t) b * n_head + h) * (kv_lora + 2) + kv_lora]);
    float L = 0.0f;
    for (int b = 0; b < n_chunks; ++b) {
        const float* pb = part + ((size_t) b * n_head + h) * (kv_lora + 2);
        if (pb[kv_lora] != -INFINITY) L += expf(pb[kv_lora] - M) * pb[kv_lora + 1];
    }
    const float invL = L > 0.0f ? 1.0f / L : 0.0f;
    for (int c = threadIdx.x; c < kv_lora; c += blockDim.x) {
        float acc = 0.0f;
        for (int b = 0; b < n_chunks; ++b) {
            const float* pb = part + ((size_t) b * n_head + h) * (kv_lora + 2);
            if (pb[kv_lora] != -INFINITY) acc += expf(pb[kv_lora] - M) * pb[c];
        }
        ctx[(size_t) kv_lora * h + c] = acc * invL;
    }
}

// The split attention, take two (MAYA_GLM_MLA_ATTN2, glm_attn_bench): every head's arithmetic is mla_split_kernel's
// and mla_combine_kernel's - the same 32-cell chunks, each (head, cell) score from the lane's 16 products and the
// butterfly, the chunk's max / exp / sum, each column's context over the chunk's cells in order, then the chunks merged
// in order - so the same bits.  What changes is around it: HPB heads a block (each head is independent; 16 stages
// every chunk four times over 64 heads, 64 once), the butterflies across the VALU's lanes (L), the chunk's latent rows
// staged 16 bytes a lane (V, FP16 latents) instead of a division and a 2-byte load an element; and the merge
// (mla_combine2_kernel) takes each chunk's exp factor once a block instead of once a column, 128 columns a block.
template<int HPB, bool L, bool V, bool XV>
__global__ void __launch_bounds__(MLA2_THREADS, 2) mla_split2_kernel(const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
                                                         const int* __restrict__ cells, int n_sel, int n_head, int qk_nope,
                                                         int kv_lora, float* __restrict__ part, bool q8) {
    extern __shared__ float smem[];
    uint16_t* sL = (uint16_t*) smem;                   // MLA_CHUNK x kv_lora, FP16
    float* sS = smem + MLA_CHUNK * kv_lora / 2;        // HPB x MLA_CHUNK scores -> weights
    __shared__ int s_cell[MLA_CHUNK];
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const int h0 = blockIdx.y * HPB, nh = min(HPB, n_head - h0);
    const int s0 = b * MLA_CHUNK;
    const int ns = min(MLA_CHUNK, n_sel - s0);
    if (tid < MLA_CHUNK) s_cell[tid] = tid < ns ? cells[s0 + tid] : -1;
    __syncthreads();
    if (XV) {
        // R16: stage the row TRANSPOSED (position l*16 + j = column l + 32j), because the score loop reads each lane's
        // 16 values as 8 adjacent words.  A lane owns columns lane + 32j, which are 32 halves apart, so no row padding
        // can make them adjacent - R15's "16 bytes of pad a row" was geometrically impossible (padding moves a row's
        // start, not the stride inside it).  A warp takes one latent row and reads column lane + 32j for j = 0..15, so
        // each j is one coalesced 64 B warp read and lane l writes its 16 halves (32 B, two uint4s) contiguously.
        // 32 rows over nw warps, at most two a warp (nw = 16 at MLA2_THREADS).
        const int rows_a_warp = (MLA_CHUNK + nw - 1) / nw;
        for (int q2 = 0; q2 < rows_a_warp; ++q2) {
            const int r = warp + q2 * nw;
            if (r >= MLA_CHUNK) break;
            const int cell = s_cell[r];
            uint16_t v[16];
#pragma unroll
            for (int j = 0; j < 16; ++j)
                v[j] = cell < 0 ? (uint16_t) 0 : lat[(size_t) kv_lora * cell + lane + 32 * j];
            uint4* d = (uint4*) (sL + r * kv_lora + lane * 16);
            d[0] = make_uint4(*(const uint32_t*) &v[0], *(const uint32_t*) &v[2],
                              *(const uint32_t*) &v[4], *(const uint32_t*) &v[6]);
            d[1] = make_uint4(*(const uint32_t*) &v[8], *(const uint32_t*) &v[10],
                              *(const uint32_t*) &v[12], *(const uint32_t*) &v[14]);
        }
    } else if (V && !q8 && kv_lora % 8 == 0 && ((size_t) lat & 15) == 0) {
        const int per = kv_lora / 8;                   // a row's 16-byte pieces (the same halves as the element loop)
        for (int i = tid; i < MLA_CHUNK * per; i += blockDim.x) {
            const int r = i / per, c8 = i - r * per;
            const int cell = s_cell[r];
            ((uint4*) sL)[i] = cell < 0 ? make_uint4(0u, 0u, 0u, 0u) : ((const uint4*) (lat + (size_t) kv_lora * cell))[c8];
        }
    } else {
        for (int i = tid; i < MLA_CHUNK * kv_lora; i += blockDim.x) {
            const int r = i / kv_lora, c = i - r * kv_lora;
            const int cell = s_cell[r];
            sL[i] = cell < 0 ? (uint16_t) 0 : q8 ? lat_h(lat_any(lat, true, kv_lora, cell, c)) : lat[(size_t) kv_lora * cell + c];
        }
    }
    __syncthreads();
    const float scale = rsqrtf((float) qk_nope);
    for (int hh = warp; hh < nh; hh += nw) {
        float q[16];
        const float* qh = q_abs + (size_t) kv_lora * (h0 + hh);
#pragma unroll
        for (int j = 0; j < 16; ++j) q[j] = (lane + 32 * j) < kv_lora ? qh[lane + 32 * j] : 0.0f;
        for (int r = 0; r < MLA_CHUNK; ++r) {
            float acc = 0.0f;
            if (XV) {
                // the lane's 16 values as 8 words instead of 16 halves.  Word i of lane l's run carries j = 2i and
                // 2i + 1, so the loop still runs j = 0,1,...,15 in that order: the same FMAs on the same values in the
                // same order, so the same bits (isolated: 0 of 2105344 floats differ, both layouts, three rounds).
                const uint32_t* w = (const uint32_t*) (sL + r * kv_lora + lane * 16);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 f = __half22float2(*(const __half2*) &w[i]);
                    acc += q[2 * i] * f.x;
                    acc += q[2 * i + 1] * f.y;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    if (lane + 32 * j < kv_lora) acc += q[j] * lat_f(sL[r * kv_lora + lane + 32 * j]);
            }
            acc = wsum<L>(acc);
            if (lane == 0) sS[hh * MLA_CHUNK + r] = s_cell[r] >= 0 ? acc * scale : -INFINITY;
        }
    }
    __syncthreads();
    float* pm = part + ((size_t) b * n_head + h0) * (kv_lora + 2);
    for (int hh = warp; hh < nh; hh += nw) {
        const float v = lane < MLA_CHUNK ? sS[hh * MLA_CHUNK + lane] : -INFINITY;
        const float m = wmax<L>(v);
        const float e = (v == -INFINITY) ? 0.0f : expf(v - m);
        const float l = wsum<L>(e);
        if (lane < MLA_CHUNK) sS[hh * MLA_CHUNK + lane] = e;
        if (lane == 0) {
            pm[(size_t) hh * (kv_lora + 2) + kv_lora] = m;
            pm[(size_t) hh * (kv_lora + 2) + kv_lora + 1] = l;
        }
    }
    __syncthreads();
    // R15: one 32-bit shared read a thread - two adjacent columns - instead of one 16-bit read a column.  A warp whose
    // lanes read adjacent halves spans 64 B = 16 banks of the 4-byte array, so each read cost two cycles; a 32-bit read
    // halves the instructions and drops the conflict.  This changes which thread computes which output, not the order
    // any output accumulates in: a column still sums r = 0..MLA_CHUNK-1 in that order, so the result is the same bit
    // for bit (isolated: 0 of 2105344 floats differ against the 16-bit loop).  kv_lora % 32 == 0 is already required
    // by mla_attend's gate, so a pair never straddles a row.
    for (int i = tid; i < nh * kv_lora / 2; i += blockDim.x) {
        const int hh = i / (kv_lora / 2), c2 = i - hh * (kv_lora / 2);
        // R16: a transposed row puts the two halves a word carries 32 columns apart, not adjacent.  This changes which
        // thread computes which output and which pair shares one read, not the order any output accumulates in: a
        // column still sums r = 0..MLA_CHUNK-1 in that order, so the same bits.
        const int c = XV ? (c2 / 8) + 32 * (2 * (c2 % 8)) : 2 * c2;
        const int c1 = XV ? c + 32 : c + 1;
        const int off = XV ? (c2 / 8) * 16 + 2 * (c2 % 8) : c;
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 8
        for (int r = 0; r < MLA_CHUNK; ++r) {
            const float2 f = __half22float2(*(const __half2*) (sL + r * kv_lora + off));
            const float s = sS[hh * MLA_CHUNK + r];
            a0 += s * f.x;
            a1 += s * f.y;
        }
        pm[(size_t) hh * (kv_lora + 2) + c] = a0;
        pm[(size_t) hh * (kv_lora + 2) + c1] = a1;
    }
}

// mla_combine_kernel's merge, each chunk's factor expf(m_b - M) taken once a block (thread 0 runs the original's M and
// L loops in their order), a block a head and 128 columns; n_chunks <= kMlaCombine2Max (else the original)
constexpr int kMlaCombine2Max = 256;
__global__ void __launch_bounds__(128) mla_combine2_kernel(const float* __restrict__ part, int n_chunks, int n_head,
                                                           int kv_lora, float* __restrict__ ctx) {
    __shared__ float s_f[kMlaCombine2Max];
    __shared__ unsigned char s_ok[kMlaCombine2Max];
    __shared__ float s_ml[2];
    const int h = blockIdx.x;
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int b = 0; b < n_chunks; ++b) M = fmaxf(M, part[((size_t) b * n_head + h) * (kv_lora + 2) + kv_lora]);
        float Lsum = 0.0f;
        for (int b = 0; b < n_chunks; ++b) {
            const float* pb = part + ((size_t) b * n_head + h) * (kv_lora + 2);
            if (pb[kv_lora] != -INFINITY) Lsum += expf(pb[kv_lora] - M) * pb[kv_lora + 1];
        }
        s_ml[0] = M;
        s_ml[1] = Lsum;
    }
    __syncthreads();
    const float M = s_ml[0], Lsum = s_ml[1];
    for (int b = threadIdx.x; b < n_chunks; b += blockDim.x) {
        const float mb = part[((size_t) b * n_head + h) * (kv_lora + 2) + kv_lora];
        s_ok[b] = mb != -INFINITY;
        s_f[b] = mb != -INFINITY ? expf(mb - M) : 0.0f;
    }
    __syncthreads();
    const float invL = Lsum > 0.0f ? 1.0f / Lsum : 0.0f;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= kv_lora) return;
    float acc = 0.0f;
    for (int b = 0; b < n_chunks; ++b) {
        const float* pb = part + ((size_t) b * n_head + h) * (kv_lora + 2);
        if (s_ok[b]) acc += s_f[b] * pb[c];
    }
    ctx[(size_t) kv_lora * h + c] = acc * invL;
}

// mla_split_kernel's chunk on tensor cores (NVIDIA sm_80+, kv_lora 512): the scores are a 16-head x 32-cell product
// over 512 latent values and the context a 16 x 512 product over the 32 cells, so FP16 mma.sync (F32 sums) takes both
// instead of one shared-memory read per multiply-add.  q (with the score scale folded in) and the exp-weights enter as
// FP16 high + low parts, two mma each, so the products keep F32's precision; the latents are FP16 already.
// The 4 warps split the scores' 512 values (their partial scores summed in a fixed order) and the context's columns.
constexpr int MLA_KV = 512;
constexpr int MLA_ROW = MLA_KV + 8;   // halves per shared latent row: 16 bytes of pad put ldmatrix's 8 rows on distinct banks
constexpr int MLA_PROW = MLA_CHUNK + 8;
constexpr size_t MLA_MMA_SMEM = (size_t) MLA_CHUNK * MLA_ROW * 2 + (size_t) 4 * 16 * MLA_CHUNK * 4 + (size_t) 2 * 16 * MLA_PROW * 2;
__device__ __forceinline__ void mla_h2(float a, float b, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(a, b);
    const float2 r = __half22float2(h);
    const __half2 l = __floats2half2_rn(a - r.x, b - r.y);
    hi = *(const uint32_t*) &h;
    lo = *(const uint32_t*) &l;
}
// a token's cells per block: at most MLA_NC blocks per head group, whole MLA_CHUNKs - a function of its cell count
// alone, so a token's sums are the same whichever tokens share its launch
constexpr int MLA_NC = 16;
__host__ __device__ __forceinline__ int mla_cblk(int n_sel) {
    return max(MLA_CHUNK, ((n_sel + MLA_NC - 1) / MLA_NC + MLA_CHUNK - 1) / MLA_CHUNK * MLA_CHUNK);
}
// the tokens of one launch (blockIdx.z): each one's selected cell count; mla_attend_rows: each one's own latents and
// cells too (tokens of different sequences: lat[tk] set), else the launch's lat and cells + tk * c_stride
struct MlaToks {
    int n_sel[kMlaTokMax];
    const uint16_t* lat[kMlaTokMax];
    const int* cells[kMlaTokMax];
};
// a block: 16 heads of one token over its cells [blockIdx.x * cblk, + cblk), MLA_CHUNK at a time with a running max
// and sum per head (the context rows rescaled when the max grows), so a block's partial covers cblk cells
__global__ void __launch_bounds__(128) mla_split_mma_kernel(const float* __restrict__ q_abs, int64_t q_stride,
                                                            const uint16_t* __restrict__ lat,
                                                            const int* __restrict__ cells, int64_t c_stride, MlaToks nt,
                                                            int n_head, int qk_nope, float* __restrict__ part, bool q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    extern __shared__ uint4 smem4[];
    uint16_t* sL = (uint16_t*) smem4;                       // MLA_CHUNK x MLA_ROW
    float* sS = (float*) (sL + MLA_CHUNK * MLA_ROW);        // per warp: 16 heads x MLA_CHUNK partial scores
    uint16_t* sP = (uint16_t*) (sS + 4 * 16 * MLA_CHUNK);   // exp-weights' high / low parts: 2 x 16 x MLA_PROW
    __shared__ int s_cell[MLA_CHUNK];
    __shared__ float s_m[16], s_l[16], s_a[16];
    const int tk = blockIdx.z, n_sel = nt.n_sel[tk], cblk = mla_cblk(n_sel);
    const int c_begin = blockIdx.x * cblk;
    if (c_begin >= n_sel) return;
    const int c_end = min(n_sel, c_begin + cblk);
    q_abs += tk * q_stride;
    if (nt.lat[tk] != nullptr) {
        lat = nt.lat[tk];
        cells = nt.cells[tk];
    } else {
        cells += tk * c_stride;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int h0 = blockIdx.y * 16, nh = min(16, n_head - h0);
    float* pm = part + (((size_t) tk * MLA_NC + blockIdx.x) * n_head + h0) * (MLA_KV + 2);
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    const float scale = rsqrtf((float) qk_nope);
    const uint32_t sL_a = (uint32_t) __cvta_generic_to_shared(sL);
    const int m = lane >> 3, r = lane & 7;
    float ctx[8][2][4] = {};   // this warp's 128 context columns of the 16 heads
    for (int sc = c_begin; sc < c_end; sc += MLA_CHUNK) {
        if (tid < MLA_CHUNK) s_cell[tid] = sc + tid < c_end ? cells[sc + tid] : -1;
        __syncthreads();
        if (!q8) {
            uint4 v[MLA_CHUNK * MLA_KV / 8 / 128];
#pragma unroll
            for (int j = 0; j < MLA_CHUNK * MLA_KV / 8 / 128; ++j) {
                const int i = tid + 128 * j, s = i / (MLA_KV / 8), c8 = i % (MLA_KV / 8);
                const int cell = s_cell[s];
                v[j] = cell < 0 ? make_uint4(0, 0, 0, 0) : ((const uint4*) (lat + (size_t) MLA_KV * cell))[c8];
            }
#pragma unroll
            for (int j = 0; j < MLA_CHUNK * MLA_KV / 8 / 128; ++j) {
                const int i = tid + 128 * j, s = i / (MLA_KV / 8), c8 = i % (MLA_KV / 8);
                *(uint4*) (sL + s * MLA_ROW + 8 * c8) = v[j];
            }
        } else {
            for (int i = tid; i < MLA_CHUNK * MLA_KV; i += 128) {
                const int s = i / MLA_KV, c = i - s * MLA_KV, cell = s_cell[s];
                sL[s * MLA_ROW + c] = cell < 0 ? (uint16_t) 0 : lat_h(lat_any(lat, true, MLA_KV, cell, c));
            }
        }
        __syncthreads();
        {   // scores over this warp's 128 latent values
            float acc[4][4] = {};
            const float* q0 = q_abs + (size_t) MLA_KV * (h0 + g) + 128 * warp + 2 * t;
            const float* q1 = q0 + (size_t) MLA_KV * 8;
            const bool r0 = g < nh, r1 = g + 8 < nh;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = 128 * warp + 16 * ks;
                const float2 x[4] = {r0 ? *(const float2*) (q0 + 16 * ks) : make_float2(0.f, 0.f),
                                     r1 ? *(const float2*) (q1 + 16 * ks) : make_float2(0.f, 0.f),
                                     r0 ? *(const float2*) (q0 + 16 * ks + 8) : make_float2(0.f, 0.f),
                                     r1 ? *(const float2*) (q1 + 16 * ks + 8) : make_float2(0.f, 0.f)};
                uint32_t ah[4], al[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) mla_h2(x[i].x * scale, x[i].y * scale, ah[i], al[i]);
#pragma unroll
                for (int np = 0; np < 2; ++np) {   // two cell tiles of 8 per ldmatrix.x4
                    uint32_t b[4];
                    const uint32_t addr =
                        sL_a + 2u * (uint32_t) ((16 * np + (m >> 1) * 8 + r) * MLA_ROW + k0 + (m & 1) * 8);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float* c = acc[2 * np + h];
#pragma unroll
                        for (int lo = 0; lo < 2; ++lo) {
                            const uint32_t* a = lo ? al : ah;
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
                                         "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[2 * h]), "r"(b[2 * h + 1]));
                        }
                    }
                }
            }
            float* sw = sS + warp * 16 * MLA_CHUNK;
#pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                *(float2*) (sw + g * MLA_CHUNK + 8 * n8 + 2 * t) = make_float2(acc[n8][0], acc[n8][1]);
                *(float2*) (sw + (g + 8) * MLA_CHUNK + 8 * n8 + 2 * t) = make_float2(acc[n8][2], acc[n8][3]);
            }
        }
        __syncthreads();
        // per head: the running max and sum, the rescale of the context so far, the exp-weights' FP16 parts
        for (int hh = warp; hh < 16; hh += 4) {
            const float sc4 = sS[hh * MLA_CHUNK + lane] + sS[(16 + hh) * MLA_CHUNK + lane] +
                              sS[(32 + hh) * MLA_CHUNK + lane] + sS[(48 + hh) * MLA_CHUNK + lane];
            const float v = s_cell[lane] >= 0 && hh < nh ? sc4 : -INFINITY;
            const float m_old = s_m[hh], m_new = fmaxf(m_old, warp_max(v));
            const float alpha = m_old == -INFINITY ? 0.0f : expf(m_old - m_new);
            const float e = (v == -INFINITY) ? 0.0f : expf(v - m_new);
            const float l = warp_sum(e);
            const __half eh = __float2half_rn(e);
            sP[hh * MLA_PROW + lane] = __half_as_ushort(eh);
            sP[(16 + hh) * MLA_PROW + lane] = __half_as_ushort(__float2half_rn(e - __half2float(eh)));
            __syncwarp();
            if (lane == 0) {
                s_m[hh] = m_new;
                s_l[hh] = s_l[hh] * alpha + l;
                s_a[hh] = alpha;
            }
        }
        __syncthreads();
        {   // the exp-weighted context over this warp's 128 columns
            uint32_t ah[2][4], al[2][4];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const uint16_t* P = sP + 16 * q * MLA_PROW;
                    uint32_t* a = q ? al[ks] : ah[ks];
                    a[0] = *(const uint32_t*) (P + g * MLA_PROW + 16 * ks + 2 * t);
                    a[1] = *(const uint32_t*) (P + (g + 8) * MLA_PROW + 16 * ks + 2 * t);
                    a[2] = *(const uint32_t*) (P + g * MLA_PROW + 16 * ks + 8 + 2 * t);
                    a[3] = *(const uint32_t*) (P + (g + 8) * MLA_PROW + 16 * ks + 8 + 2 * t);
                }
            }
            const float a0 = s_a[g], a1 = s_a[g + 8];
#pragma unroll
            for (int np = 0; np < 8; ++np) {   // two column tiles of 8 per ldmatrix.x4.trans
                const int c0 = 128 * warp + 16 * np;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    ctx[np][h][0] *= a0;
                    ctx[np][h][1] *= a0;
                    ctx[np][h][2] *= a1;
                    ctx[np][h][3] *= a1;
                }
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t b[4];
                    const uint32_t addr =
                        sL_a + 2u * (uint32_t) ((16 * ks + (m & 1) * 8 + r) * MLA_ROW + c0 + (m >> 1) * 8);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            const uint32_t* a = q ? al[ks] : ah[ks];
                            float* c = ctx[np][h];
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
                                         "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[2 * h]), "r"(b[2 * h + 1]));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int np = 0; np < 8; ++np) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = 128 * warp + 16 * np + 8 * h + 2 * t;
            if (g < nh) *(float2*) (pm + (size_t) g * (MLA_KV + 2) + c) = make_float2(ctx[np][h][0], ctx[np][h][1]);
            if (g + 8 < nh)
                *(float2*) (pm + (size_t) (g + 8) * (MLA_KV + 2) + c) = make_float2(ctx[np][h][2], ctx[np][h][3]);
        }
    }
    if (tid < nh) {
        pm[(size_t) tid * (MLA_KV + 2) + MLA_KV] = s_m[tid];
        pm[(size_t) tid * (MLA_KV + 2) + MLA_KV + 1] = s_l[tid];
    }
#endif
}

// the merge of mla_split_mma_kernel's partials (MLA_NC slots a token): a block per (head, 128 columns, token), the
// chunks' weights computed once into shared memory, then one coalesced pass over the chunks' partial rows
__global__ void __launch_bounds__(128) mla_combine_wide_kernel(const float* __restrict__ part, MlaToks nt, int n_head,
                                                               int kv_lora, float* __restrict__ ctx, int64_t ctx_stride) {
    __shared__ float s_w[MLA_NC];
    __shared__ float s_red[4];
    const int h = blockIdx.x, tk = blockIdx.z, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n_chunks = (nt.n_sel[tk] + mla_cblk(nt.n_sel[tk]) - 1) / mla_cblk(nt.n_sel[tk]);
    const size_t st = (size_t) n_head * (kv_lora + 2);
    const float* ph = part + (size_t) tk * MLA_NC * st + (size_t) h * (kv_lora + 2);
    float M = -INFINITY;
    for (int b = tid; b < n_chunks; b += 128) M = fmaxf(M, ph[b * st + kv_lora]);
    M = warp_max(M);
    if (lane == 0) s_red[warp] = M;
    __syncthreads();
    M = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    __syncthreads();
    float L = 0.0f;
    for (int b = tid; b < n_chunks; b += 128) {
        const float mb = ph[b * st + kv_lora];
        const float w = mb == -INFINITY ? 0.0f : expf(mb - M);
        s_w[b] = w;
        L += w * ph[b * st + kv_lora + 1];
    }
    L = warp_sum(L);
    if (lane == 0) s_red[warp] = L;
    __syncthreads();
    L = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    const float invL = L > 0.0f ? 1.0f / L : 0.0f;
    const int c = blockIdx.y * 128 + tid;
    if (c >= kv_lora) return;
    float acc = 0.0f;
#pragma unroll 8
    for (int b = 0; b < n_chunks; ++b) acc += s_w[b] * ph[b * st + c];
    ctx[tk * ctx_stride + (size_t) kv_lora * h + c] = acc * invL;
}

__global__ void swiglu_q8_kernel(const float* __restrict__ gate, const float* __restrict__ up, float limit, int n,
                                 block_q8_1* __restrict__ hq) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n % 32 == 0
    const float g = fminf(gate[i], limit);
    const float u = fminf(fmaxf(up[i], -limit), limit);
    q8_1_store_warp((g / (1.0f + expf(-g))) * u, hq + i / 32, threadIdx.x & 31);
}

// ---------------------------------------------------------------- routed experts
constexpr int ROUTE_THREADS = 320;

// the k largest of sel[0..E) in descending order, ties by the lower index - exactly the stable-descending rank rule
// (rank(e) = #{f: sel f > sel e} + #{f < e: sel f == sel e}) - as k rounds of a block argmax; sel is consumed
// (the picked entries become -inf).  All threads of the block call it.
__device__ void topk_argmax(float* sel, int E, int k, int* out, float* s_bv, int* s_bi) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int e = tid; e < E; e += blockDim.x) {
            const float v = sel[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_bv[warp] = bv;
            s_bi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float v = s_bv[0];
            int i = s_bi[0];
            for (int w = 1; w < nw; ++w)
                if (s_bv[w] > v || (s_bv[w] == v && s_bi[w] < i)) {
                    v = s_bv[w];
                    i = s_bi[w];
                }
            out[r] = i >= 0 && i < E && isfinite(v) ? i : -1;
            if (out[r] >= 0) sel[i] = -INFINITY;
        }
        __syncthreads();
    }
}

// topk_argmax's picks (the largest first, ties to the lower id, a non-finite pick -1; the picks left at -inf in sel)
// for E <= 512, by warp 0 alone: its 16 values a lane in registers and k rounds of a warp arg-max, no block barrier -
// topk_argmax's k rounds of two barriers each were half of a 20 us route on an RTX 5060 Ti.  The block waits for it
__device__ void topk_warp(float* sel, int E, int k, int* out) {
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + 32 * j;
            v[j] = e < E ? sel[e] : -INFINITY;
        }
        for (int r = 0; r < k; ++r) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int e = lane + 32 * j;
                if (e < E && (v[j] > bv || (v[j] == bv && e < bi))) {
                    bv = v[j];
                    bi = e;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const bool ok = bi >= 0 && bi < E && isfinite(bv);
            if (ok) {
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    if (lane + 32 * j == bi) v[j] = -INFINITY;
            }
            if (lane == 0) out[r] = ok ? bi : -1;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + 32 * j;
            if (e < E) sel[e] = v[j];
        }
    }
    __syncthreads();
}

// topk_warp's picks by rank instead of k rounds (MAYA_GLM_ROUTE_RANK, on by default; =0: topk_warp): thread e counts
// the scores that beat its own - larger, or equal at a lower id - and the experts of rank < k write their id at their
// rank, those of rank k .. k + n2 - 1 theirs in out2 (the near misses).  The same order as topk_warp's k rounds (the
// largest first, ties to the lower id), every thread at once - topk_warp's one warp of serial rounds was 6.5 us of a
// V100 route, this 2.3.  A warp's 32 ids [wb, wb + 32) are one span: a score at an id below it beats e when it is >=
// e's, above it when it is >, and only the span's own 32 need the id compare.  For E % 32 == 0, E <= blockDim.x and
// finite scores (a route with a non-finite one is refused - its picks unused; the slots no rank fills stay -1).  sel
// is left as it was (topk_warp leaves its picks at -inf: nothing reads them)
__device__ void topk_rank(const float* sel, int E, int k, int* out, int n2 = 0, int* out2 = nullptr) {
    const int e = threadIdx.x, wb = e & ~31;
    if (e < k) out[e] = -1;
    if (e < n2) out2[e] = -1;
    __syncthreads();
    if (e < E) {
        const float v = sel[e];
        int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        const float4* s4 = (const float4*) sel;
#pragma unroll 4
        for (int q = 0; q < wb / 4; ++q) {
            const float4 o = s4[q];
            r0 += o.x >= v;
            r1 += o.y >= v;
            r2 += o.z >= v;
            r3 += o.w >= v;
        }
#pragma unroll
        for (int j = wb; j < wb + 32; ++j) {
            const float o = sel[j];
            r0 += (o > v) | ((o == v) & (j < e));
        }
#pragma unroll 4
        for (int q = (wb + 32) / 4; q < E / 4; ++q) {
            const float4 o = s4[q];
            r0 += o.x > v;
            r1 += o.y > v;
            r2 += o.z > v;
            r3 += o.w > v;
        }
        const int r = r0 + r1 + r2 + r3;
        if (r < k) out[r] = e;
        else if (r - k < n2) out2[r - k] = e;
    }
    __syncthreads();
}

struct RouteArgs {
    const float* logits;
    const float* bias;
    int n_expert, k;
    float w_scale;
    int norm_w;
    int layer;
    const float* x;
    int n_embd;
    MoeDev d;
    const float* sh_gate;
    const float* sh_up;
    float sh_limit;
    int n_ff_sh;
    block_q8_1* sh_hq;
    const float* pred_logits;   // the next layer's router on this layer's input (nullptr: no prediction)
    const float* pred_bias;
    int max_pf;                 // prefetch at most this many predicted non-resident experts of the next layer
    const float* ahead_logits;  // n_ahead x n_expert: the next layers' routers on this layer's input (LOOKAHEAD)
    const float* ahead_bias[kAhead];
    int n_ahead;
    int skip_from;              // experts not in VRAM at route rank >= skip_from are left out (no fetch, no wait):
                                // the draft block, MAYA_GLM_TRUNK_KEEP (0: all of them; >= k: none)
    unsigned long long cpu_plan;   // the CPU LANE: of f RAM-tier experts, (plan >> 4 f) & 15 go to the host (0: off)
    int promote_min;            // MAYA_GLM_PROMOTE_MIN: keep a fetched expert only when its aged route count
                                // clears this; 0 keeps the old rule (a spare, if one is free)
    int pf_rank;                // MAYA_GLM_PREFETCH_RANK: prefetch only the prediction's first pf_rank ranks
    int near_n;                 // MAYA_GLM_ROUTE_LOG: the route's next near_n ranks after the top k (0: none)
    int win;                    // a verify window's token: the CPU lane's answer slot (0: the lone one)
    unsigned int* scr_used;     // a verify window's layer: the scratch slots its tokens took (bit 31: one was taken
                                // twice), so the batched experts read each token's own (null: entry i's slot)
    const int* skip;            // set_skip's flag: non-zero = a token past a wrong draft (see moe_route_kernel)
    int win_n;                  // a batched verify window's tokens (0: not one) - the host spreads their CPU lanes
    int disk_skip_from;         // MAYA_GLM_DISK_SKIP_FROM: experts in neither VRAM nor the RAM tier at route rank
                                // >= this are left out (no disk read); >= k: none
    float disk_skip_w;          // MAYA_GLM_DISK_SKIP_W: ... and, at any rank, those whose share of the route's
                                // weights is below this (0: none)
    float miss_skip_w;          // MAYA_GLM_MISS_SKIP_W (prototype): experts not in VRAM whose share of the route's
                                // weights is below this are left out like skip_from's, at any rank (0: none)
    int win_rows;               // win / win_n are a batched rows step's row and rows (MAYA_GLM_GROUP_EXPERTS)
    int selfx = 1;              // MAYA_GLM_ROUTE_SELFX: the normalisation's fmax as a compare-select (the same double);
                                // the launcher's positional initialiser stops at win_rows, this one is set beside it
    float affinity;             // MAYA_GLM_ROUTE_AFFINITY: added to a VRAM-resident expert's selection score (its
                                // weight stays its own probability) - LOSSY, it changes which experts run (0: off)
    int rank_sel;               // the selections by topk_rank (MAYA_GLM_ROUTE_RANK; the host checks E fits it)
    unsigned long long* prof;   // MAYA_GLM_ROUTE_PROF (measurement): block 0's cycles from its start to each phase's
                                // end, summed over routes (host-mapped; [15] counts the routes); null: off
    int xw = 2;                 // MAYA_GLM_ROUTE_XW (R69): 1 = write x on every route (the old behaviour),
                                // 2 = only when the host can answer one (cpu_plan or a helper), 0 = never
    int host_may_answer;        // (R69) cpu_plan != 0 or a helper is attached: the only ways rq->cpu_mask gets a bit
    int fast;                   // MAYA_GLM_ROUTE_FAST (on by default; =0: the old order, A/B): the error flag from
                                // its device copy, the request's x out at the start, the plan's reads in parallel
                                // into shared memory, the request head a thread a field - the same plan and request
    float res_w;                // MAYA_GLM_RESIDENT_SKIP_W (CHANGES THE ANSWERS - Turbo): a routed expert, in VRAM or not,
                                // whose share of the route's weights is below this is left out (0: none) ...
    int res_k;                  // ... MAYA_GLM_RESIDENT_TOPK: only the res_k heaviest of the route's experts run
                                // (0: all); the top-1 always runs, the kept weights are renormalised when the model's are
    int norm_mode;              // glm-dsa B5.1: kRouteNormClamp (Maya, llama.cpp) or kRouteNormHf (glm-dsa, + 1e-20)
    unsigned long long rand_seed = 0;   // glm-dsa B15.7: MAYA_GLM_RANDOM_ROUTING's seed (0: the router's own ids)
};

// kExt: the glm-dsa additions to the route - the HF weight normalisation (norm_mode, B5.1) and the bench mode's random
// ids (rand_seed, B15.7) - are compiled into their own instance only.  moe_route launches kExt = false for Maya's
// route (the clamp normalisation, no bench seed: GLM-5.3-Flash), which is v1.1.56's kernel line for line: in the one
// shared kernel the extra branch and its local arrays moved the whole kernel's register allocation and schedule
// (nvcc 12.4, sm_70: 72 registers / 64 B of stack -> 64 / 176 B).  Same arithmetic either way.
template <bool kExt>
__global__ void __launch_bounds__(ROUTE_THREADS) moe_route_kernel(const STRATA_GRID_CONSTANT RouteArgs a) {
    const int tid = threadIdx.x, lane = tid & 31;
    const long long rp_t0 = clock64();
#define ROUTE_MARK(i) do { if (a.prof != nullptr && tid == 0) atomicAdd(a.prof + (i), (unsigned long long) (clock64() - rp_t0)); } while (0)
    // a token past a wrong draft (set_skip): every expert not in VRAM is left out - no fetch, no CPU work, no counts
    const bool skipped = a.skip != nullptr && *a.skip;
    const int skip_from = skipped ? 0 : a.skip_from;
    if (blockIdx.x > 0) {
        if (skipped) return;
        // the shared expert's swiglu + q8_1 (warp-aligned 32-runs)
        const int i = (blockIdx.x - 1) * ROUTE_THREADS + tid;
        if (i >= a.n_ff_sh) return;
        const float g = fminf(a.sh_gate[i], a.sh_limit);
        const float u = fminf(fmaxf(a.sh_up[i], -a.sh_limit), a.sh_limit);
        q8_1_store_warp((g / (1.0f + expf(-g))) * u, a.sh_hq + i / 32, lane);
        return;
    }
    const int E = a.n_expert;
    __shared__ float s_p[512];
    __shared__ __align__(16) float s_sel[512];   // (topk_rank reads it as float4)
    __shared__ int s_ids[8];
    __shared__ float s_w[8];
    __shared__ unsigned int s_mask, s_seq;
    __shared__ int bad;
    if (tid == 0)
        bad = a.fast && a.d.route_err_d != nullptr ? (*a.d.route_err_d != 0 ? 1 : 0)
                                                   : (a.d.route_error != nullptr && *a.d.route_error != 0 ? 1 : 0);
    // ROUTE_FAST: the FFN input out to the request's slot now (this route's slot: seq is this kernel's to advance),
    // its PCIe writes beside the selection instead of after the plan - whether or not the CPU lane takes an expert
    // the FFN input to the request's slot: only the host's CPU lane and its helper ever read it back (rq->x, under
    // "rq->cpu_mask != 0"), and cpu_mask is non-zero only when cpu_plan is on or a helper is attached - so with
    // neither, this 16 KB PCIe write is dead traffic (the slow path below already gates the same write that way)
    if (a.fast && a.xw != 0 && (a.xw == 1 || a.host_may_answer != 0)) {
        MoeRequest* rq0 = ring_entry(a.d.ring, *a.d.seq + 1, a.d.ring_n, a.d.ring_stride);
        for (int e = tid; e < a.n_embd; e += ROUTE_THREADS) rq0->x[e] = a.x[e];
    }
    __syncthreads();
    // the CPU lane's frequency counts age: every 4096 routes all of them halve (the whole block, before any use)
    if (a.cpu_plan != 0ull && a.d.dcnt != nullptr && ((*a.d.seq + 1) & 4095u) == 0u)
        for (int i = tid; i < a.d.n_keys; i += ROUTE_THREADS) a.d.dcnt[i] >>= 1;
    for (int e = tid; e < E; e += ROUTE_THREADS) {
        const float p = 1.0f / (1.0f + expf(-a.logits[e]));
        s_p[e] = p;
        s_sel[e] = a.bias ? p + a.bias[e] : p;
        if (a.affinity > 0.0f && a.d.tab != nullptr && a.d.tab[(size_t) a.layer * E + e] != 0ull) s_sel[e] += a.affinity;
        if (!isfinite(a.logits[e]) || !isfinite(s_sel[e])) atomicMax(&bad, 1);
    }
    __shared__ float s_bv[32];
    __shared__ int s_bi[32];
    __syncthreads();
    ROUTE_MARK(0);   // the sigmoid scores
    // the NEAR MISSES (MAYA_GLM_ROUTE_LOG only, cache studies): ranks k+1 .. k+near_n by the same selection score -
    // topk_rank has them with the top k; else the top k are -inf in s_sel after the selection, so it simply goes on
    // (s_sel is rewritten for the prediction below)
    __shared__ int s_near[16];
    if (a.rank_sel) topk_rank(s_sel, E, a.k, s_ids, a.near_n, s_near);
    else if (E <= 512) topk_warp(s_sel, E, a.k, s_ids);
    else topk_argmax(s_sel, E, a.k, s_ids, s_bv, s_bi);
    if (kExt && a.rand_seed != 0ull && tid == 0) glmd::random_route_apply(a.rand_seed, (uint32_t) a.layer, *a.d.seq, E, a.k, s_ids, s_p);   // glm-dsa B15.7
    ROUTE_MARK(1);   // the top k
    if (tid == 0)
        for (int i = 0; i < a.k; ++i)
            if (s_ids[i] < 0 || s_ids[i] >= E) atomicMax(&bad, 1);
    if (a.near_n > 0 && !a.rank_sel) {
        if (E <= 512) topk_warp(s_sel, E, a.near_n, s_near);
        else topk_argmax(s_sel, E, a.near_n, s_near, s_bv, s_bi);
    }
    // the next layer's predicted top-k (same selection rule, its own bias)
    __shared__ int s_pred[8];
    if (tid < 8) s_pred[tid] = -1;
    if (a.pred_logits != nullptr) {
        __syncthreads();
        for (int e = tid; e < E; e += ROUTE_THREADS) {
            const float p = 1.0f / (1.0f + expf(-a.pred_logits[e]));
            s_sel[e] = a.pred_bias ? p + a.pred_bias[e] : p;   // s_sel is free again: the selection is done
            if (!isfinite(a.pred_logits[e]) || !isfinite(s_sel[e])) atomicMax(&bad, 2);
        }
        __syncthreads();
        if (a.rank_sel) topk_rank(s_sel, E, a.k, s_pred);
        else if (E <= 512) topk_warp(s_sel, E, a.k, s_pred);
        else topk_argmax(s_sel, E, a.k, s_pred, s_bv, s_bi);
        if (tid == 0)
            for (int i = 0; i < a.k; ++i)
                if (s_pred[i] < 0 || s_pred[i] >= E) atomicMax(&bad, 2);
    }
    // LOOKAHEAD: one warp per later layer, its top-k in registers (E <= 512; the same selection rule and ties)
    __shared__ short s_ah[kAhead][8];
    if ((tid >> 5) < a.n_ahead) {
        const int w = tid >> 5;
        const float* lg = a.ahead_logits + (size_t) w * E;
        const float* bs = a.ahead_bias[w];
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + 32 * j;
            float x = -INFINITY;
            if (e < E) {
                const float p = 1.0f / (1.0f + expf(-lg[e]));
                x = bs ? p + bs[e] : p;
                if (!isfinite(lg[e]) || !isfinite(x)) atomicMax(&bad, 3);
            }
            v[j] = x;
        }
        for (int r = 0; r < a.k; ++r) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if (lane + 32 * j < E && (v[j] > bv || (v[j] == bv && lane + 32 * j < bi))) {
                    bv = v[j];
                    bi = lane + 32 * j;
                }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if (lane + 32 * j == bi) v[j] = -INFINITY;
            if (lane == 0) {
                const bool valid = bi >= 0 && bi < E && isfinite(bv);
                s_ah[w][r] = (short) (valid ? bi : -1);
                if (!valid) atomicMax(&bad, 3);
            }
        }
    }
    // the routed experts' VRAM and RAM-tier table entries, loaded at once (thread 0's plan below read them one after
    // another, each a dependent global load)
    __shared__ unsigned long long s_tab[8], s_rtab[8];
    if (tid < a.k && tid < 8) {
        const int e = s_ids[tid];
        const size_t key = (size_t) a.layer * E + (size_t) (e >= 0 && e < E ? e : 0);
        s_tab[tid] = a.d.tab[key];
        s_rtab[tid] = a.d.tab[(size_t) a.d.n_keys + key];
    }
    __syncthreads();
    ROUTE_MARK(2);   // near misses, prediction, lookahead, the table entries
    if (bad != 0) {
        if (tid == 0) {
            // No probability/table lookup or DMA for an invalid route. Still publish and retire its sequence.
            if (a.d.route_error != nullptr && *a.d.route_error == 0) *a.d.route_error = 4 * a.layer + bad;
            if (a.d.route_err_d != nullptr && *a.d.route_err_d == 0) *a.d.route_err_d = 4 * a.layer + bad;
            *a.d.wait_seq = 0u;
            if (a.d.cpu_seq != nullptr) *a.d.cpu_seq = 0u;
            *a.d.cpu_flag = 0;
            *a.d.pf_n = 0;
            for (int i = 0; i < a.k; ++i) {
                a.d.plan_ptr[i] = a.d.fetch_src[i] = 0ull;
                a.d.plan_w[i] = 0.0f;
                a.d.plan_id[i] = -1;
            }
            const unsigned int seq = *a.d.seq + 1;
            *a.d.seq = seq;
            MoeRequest* rq = ring_entry(a.d.ring, seq, a.d.ring_n, a.d.ring_stride);
            rq->layer = a.layer;
            rq->error = bad;
            rq->win = a.win;
            rq->win_n = a.win_n;
            rq->win_rows = a.win_rows;
            __threadfence_system();
            rq->seq = seq;
            __threadfence_system();
        }
        return;
    }
    __shared__ unsigned int s_fetch, s_promo, s_cpu, s_skip;
    __shared__ unsigned long long s_pp[8], s_cs[8];
    __shared__ int s_npf, s_pfid[8];
    __shared__ unsigned long long s_pfptr[8];
    // the route counts the CPU lane's plan reads, one thread an expert (a route's experts are distinct keys): thread
    // 0's loop below took them one dependent read-modify-write after another
    __shared__ unsigned int s_cnt[8];
    __shared__ unsigned long long s_plan[8], s_fsrc[8];
    const bool lane_plan = a.cpu_plan != 0ull && skip_from > 0;
    if (tid < a.k && tid < 8)
        s_cnt[tid] = lane_plan && a.d.dcnt != nullptr ? ++a.d.dcnt[(size_t) a.layer * E + s_ids[tid]] : 0u;
    // ROUTE_FAST: what thread 0's plan reads from global memory, loaded at once - the route experts' counts (after the
    // increments above: a route's keys are distinct) and helper flags, this layer's spares, and the next layer's
    // spares and the predicted experts' entries.  The plan keeps its own copies of the spares it takes and writes
    // the global ones as before; nothing else it reads changes under it (its table writes are other keys)
    __shared__ unsigned int s_rc[8];
    __shared__ uint8_t s_ho[8], s_pho[8];
    __shared__ unsigned long long s_sp[kSpares], s_sp1[kSpares], s_ptab[8], s_prtab[8];
    if (a.fast) {
        const size_t lk = (size_t) a.layer * E;
        if (tid < a.k && tid < 8) {
            const size_t key = lk + s_ids[tid];
            s_rc[tid] = a.d.dcnt == nullptr ? 0u : lane_plan ? s_cnt[tid] : a.d.dcnt[key];
            s_ho[tid] = a.d.helper_owned ? a.d.helper_owned[key] : (uint8_t) 0;
        } else if (tid >= 32 && tid < 32 + kSpares) {
            s_sp[tid - 32] = a.d.tab[2 * (size_t) a.d.n_keys + (size_t) a.layer * kSpares + (tid - 32)];
        } else if (tid >= 64 && tid < 64 + kSpares && a.pred_logits != nullptr) {
            s_sp1[tid - 64] = a.d.tab[2 * (size_t) a.d.n_keys + (size_t) (a.layer + 1) * kSpares + (tid - 64)];
        } else if (tid >= 96 && tid < 96 + a.k && tid < 104 && a.pred_logits != nullptr) {
            const int i = tid - 96, e = s_pred[i];
            if (e >= 0) {
                const size_t key = (size_t) (a.layer + 1) * E + e;
                s_ptab[i] = a.d.tab[key];
                s_prtab[i] = a.d.tab[(size_t) a.d.n_keys + key];
                s_pho[i] = a.d.helper_owned ? a.d.helper_owned[key] : (uint8_t) 0;
            }
        }
    }
    __syncthreads();
    ROUTE_MARK(3);   // the route counts
    // ROUTE_FAST: the weights' sum and the CPU lane's picks in warp 0 - each lane adds the k weights in route order
    // (thread 0's sum, the same bits); the picks, thread 0's coldest-first (ties: the later in route order) taken
    // to_cpu times, are the experts whose rank in that order is below to_cpu: a lane an expert, its rank by shuffles
    float inv_w = 1.0f;
    unsigned int host_w = 0;
    long long r68_w0 = 0;   // R68_PROF: warp 0's sum ends here (prof[13]); thread 0's plan begins at prof[14]
    if (a.fast && tid < 32) {
        const float pv = tid < a.k ? s_p[s_ids[tid]] : 0.0f;
        double sum = 0.0;
        for (int i = 0; i < a.k; ++i) sum += (double) __shfl_sync(0xffffffffu, pv, i);
        inv_w = (float) (!a.norm_w ? 1.0
                        : kExt && a.norm_mode == kRouteNormHf ? 1.0 / (sum + 1e-20)
                        : 1.0 / (a.selfx ? (sum > 6.103515625e-5 ? sum : 6.103515625e-5) : fmax(sum, 6.103515625e-5)))   /* glm-dsa B5.1 */;
        if (lane_plan) {
            const float msw = skipped ? 0.0f : a.miss_skip_w;
            const bool light = msw > 0.0f && (float) ((double) pv * inv_w) < msw;
            const bool ram = tid < a.k && tid < skip_from && !light && s_tab[tid] == 0ull && s_rtab[tid] != 0ull &&
                             s_ho[tid] == 0;
            const unsigned int rm = __ballot_sync(0xffffffffu, ram);
            const int to_cpu = (int) ((a.cpu_plan >> (4 * __popc(rm))) & 15ull);
            const unsigned int c = ram ? s_cnt[tid] : 0u;
            int rank = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned int cj = __shfl_sync(0xffffffffu, c, j);
                if (((rm >> j) & 1u) && (cj < c || (cj == c && j > tid))) ++rank;
            }
            host_w = __ballot_sync(0xffffffffu, ram && rank < to_cpu);
        }
        if (tid == 0) r68_w0 = clock64();   // (R68_PROF: prod[13])
    }
    if (tid == 0) {
        const long long pt0 = clock64();   // (ROUTE_PROF: the plan's own phases, prof[9..12])
        if (a.prof != nullptr) {           // (R68_PROF: prof[14], this plan's start, from the kernel's start)
            atomicAdd(a.prof + 13, (unsigned long long) (r68_w0 ? r68_w0 - rp_t0 : 0));
            atomicAdd(a.prof + 14, (unsigned long long) (pt0 - rp_t0));
        }
        long long pt[4] = {pt0, pt0, pt0, pt0};
        float inv = inv_w;
        if (!a.fast) {
            double sum = 0.0;
            for (int i = 0; i < a.k; ++i) sum += (double) s_p[s_ids[i]];
            inv = (float) (!a.norm_w ? 1.0
                          : kExt && a.norm_mode == kRouteNormHf ? 1.0 / (sum + 1e-20)
                          : 1.0 / (a.selfx ? (sum > 6.103515625e-5 ? sum : 6.103515625e-5) : fmax(sum, 6.103515625e-5)))   /* glm-dsa B5.1 */;
        }
        unsigned int mask = 0, fetch = 0, promo = 0, cpu = 0, skip = 0;
        // RESIDENT_SKIP_W / _TOPK: the experts the token goes without, wherever they live (not for a token past a wrong
        // draft: that one already leaves out everything it can).  Rank = the weight order, ties by route order.
        unsigned int drop = 0;
        if (!skipped && a.k > 1 && (a.res_w > 0.0f || a.res_k > 0)) {
            double all = 0.0;
            for (int i = 0; i < a.k; ++i) all += (double) s_p[s_ids[i]];
            double kept = 0.0;
            for (int i = 0; i < a.k; ++i) {
                const float v = s_p[s_ids[i]];
                int rank = 0;
                for (int j = 0; j < a.k; ++j) {
                    const float u = s_p[s_ids[j]];
                    rank += (j != i) && (u > v || (u == v && j < i));
                }
                const bool out = rank != 0 && ((a.res_k > 0 && rank >= a.res_k) || (a.res_w > 0.0f && (double) v < (double) a.res_w * all));
                if (out) drop |= 1u << i;
                else kept += (double) v;
            }
            if (a.norm_w && drop != 0u) inv = (float) (kExt && a.norm_mode == kRouteNormHf ? 1.0 / (kept + 1e-20) : 1.0 / fmax(kept, 6.103515625e-5));
        }
        unsigned long long* rtab = a.d.tab + a.d.n_keys;
        unsigned long long* spares = a.d.tab + 2 * (size_t) a.d.n_keys + (size_t) a.layer * kSpares;
        int next_spare = 0;
        // MAYA_GLM_MISS_SKIP_W: a light expert (its share of the route's weights below the bar) that is not in VRAM
        // is left out instead of fetched or computed on the CPU - the weight it carries is what the token loses
        const float msw = skipped ? 0.0f : a.miss_skip_w;
        const auto light_miss = [&](int i) { return msw > 0.0f && (float) ((double) s_p[s_ids[i]] * inv) < msw; };
        // the CPU LANE: of this route's f RAM-tier experts, cpu_take(f) (the plan's split table) are computed by the
        // host from their RAM-tier blobs while the device pulls the others over PCIe - the COLDEST by the route counts
        // (ties: the later in route order), so the hot ones are still promoted into VRAM
        unsigned int host_set = host_w;
        pt[0] = clock64();   // the weights' sum
        if (!a.fast && lane_plan) {
            int f_ram = 0, ri[8];
            unsigned int rcnt[8];
            for (int i = 0; i < a.k; ++i) {
                const size_t key = (size_t) a.layer * E + s_ids[i];
                const unsigned int c = s_cnt[i];
                if (i < skip_from && !light_miss(i) && s_tab[i] == 0ull && s_rtab[i] != 0ull &&
                    !(a.fast ? s_ho[i] != 0 : a.d.helper_owned && a.d.helper_owned[key])) {
                    ri[f_ram] = i;
                    rcnt[f_ram++] = c;
                }
            }
            const int to_cpu = (int) ((a.cpu_plan >> (4 * f_ram)) & 15ull);
            for (int t = 0; t < to_cpu && t < f_ram; ++t) {
                int best = -1;
                for (int j = 0; j < f_ram; ++j)
                    if (((host_set >> ri[j]) & 1u) == 0u && (best < 0 || rcnt[j] <= rcnt[best])) best = j;
                host_set |= 1u << ri[best];
            }
        }
        pt[1] = clock64();   // the CPU lane's picks
        for (int i = 0; i < a.k; ++i) {
            const bool dropped = (drop >> i) & 1u;
            const float w = dropped ? 0.0f : (float) ((double) s_p[s_ids[i]] * inv * a.w_scale);
            s_w[i] = w;
            const size_t key = (size_t) a.layer * E + s_ids[i];
            unsigned long long ptr = s_tab[i];
            unsigned long long src = 0ull;
            s_pp[i] = 0ull;
            s_cs[i] = 0ull;
            if (dropped) {
                ptr = 0ull;   // RESIDENT_SKIP_W / _TOPK: left out (a null plan entry, no fetch, no CPU work, weight 0)
            } else if (ptr == 0ull && (i >= skip_from || light_miss(i))) {
                // left out: the expert kernels skip a null plan entry (a draft only has to be a good guess)
            } else if (ptr == 0ull && (a.fast ? s_ho[i] != 0 : a.d.helper_owned && a.d.helper_owned[key])) {
                // A helper resident is claimed BEFORE PCIe quotas, promotion or disk skipping.
                // cpu_src stays zero: the host resolves this key in the helper's own cache.
                cpu |= 1u << i;
            } else if (ptr == 0ull) {
                src = s_rtab[i];
                if (src != 0ull && ((host_set >> i) & 1u)) {
                    // to the host: a null plan entry (the expert kernels skip it), no spare, no fetch
                    cpu |= 1u << i;
                    s_cs[i] = src;
                    src = 0ull;
                } else if (src == 0ull && (i >= a.disk_skip_from || (float) ((double) s_p[s_ids[i]] * inv) < a.disk_skip_w)) {
                    // on disk only and ranked low: left out like a draft's miss (the expert kernels skip a null
                    // plan entry) - this token goes without it instead of waiting on a disk read
                    skip |= 1u << i;
                } else {
                    // not in VRAM: land it in a spare slot of this layer (it becomes resident: the table says so
                    // from here on) or, with none left, in this entry's scratch slot.  promote_min > 1: keep it
                    // only when its aged route count clears the bar - one-offs take scratch and do not churn the tier
                    const unsigned int rc = a.fast ? s_rc[i] : a.d.dcnt != nullptr ? a.d.dcnt[key] : 0u;
                    unsigned long long* const sp = a.fast ? s_sp : spares;
                    while (next_spare < kSpares && sp[next_spare] == 0ull) ++next_spare;
                    if (next_spare < kSpares && (a.promote_min <= 1 || rc >= (unsigned int) a.promote_min)) {
                        ptr = sp[next_spare];
                        sp[next_spare] = 0ull;
                        if (a.fast) spares[next_spare] = 0ull;
                        a.d.tab[key] = ptr;
                        promo |= 1u << i;
                        s_pp[i] = ptr;
                    } else if (a.scr_used != nullptr) {
                        // a verify window: a scratch slot no earlier token of the layer took
                        const unsigned int u = *a.scr_used;
                        int j = 0;
                        while (j < 8 && ((u >> j) & 1u)) ++j;
                        if (j < 8) {
                            *a.scr_used = u | (1u << j);
                            ptr = a.d.scratch[j];
                        } else {
                            a.scr_used[1] |= 0x80000000u;   // sticky for the window (word 0 resets each layer)
                            // a staggered group (bits 8-15 of the word: its own slots) reuses one of ITS slots: the
                            // other group's still hold the experts of a layer it has yet to compute - maybe of another
                            // type, whose garbage can be non-finite, and after a non-finite route every later one is
                            // refused (the redo too)
                            const unsigned int own = (u >> 8) & 0xFFu;
                            int f = i;
                            if (own != 0u) {
                                const int n = i % __popc(own);
                                f = 0;
                                for (int c = 0; f < 8; ++f)
                                    if (((own >> f) & 1u) && c++ == n) break;
                            }
                            ptr = a.d.scratch[f];
                        }
                    } else {
                        ptr = a.d.scratch[i];
                    }
                    if (src != 0ull) fetch |= 1u << i;
                    else mask |= 1u << i;   // only on disk: the host provides the source
                }
            }
            s_plan[i] = ptr;   // (out to the device's plan below, a thread an entry)
            s_fsrc[i] = src;
        }
        s_mask = mask;
        s_fetch = fetch;
        s_promo = promo;
        s_cpu = cpu;
        s_skip = skip;
        pt[2] = clock64();   // the entries' plan
        // PREFETCH: the predicted experts of the next layer that are not in VRAM but are in the RAM tier claim
        // that layer's spares now (one spare stays for its real misses); the side stream copies them while this
        // layer and the next one's attention compute, and the next route sees them as resident.  Only the
        // prediction's first pf_rank ranks (MAYA_GLM_PREFETCH_RANK): its top guesses are right almost always (Maya-M
        // on a 3090 + 3060, the next layer used rank 0 / 1 / 2 / 3 96 / 88 / 75 / 62 % of the time, ranks 4..7 52 .. 24 %)
        // - the first NON-resident guess is often a low rank, and a wrong copy costs the link what a right one saves
        int npf = 0;
        if (a.pred_logits != nullptr && a.max_pf > 0 && !skipped) {
            const int L1 = a.layer + 1;
            unsigned long long* sp1 = a.d.tab + 2 * (size_t) a.d.n_keys + (size_t) L1 * kSpares;
            for (int i = 0; i < a.k && i < a.pf_rank && npf < a.max_pf; ++i) {
                const int e = s_pred[i];
                if (e < 0) continue;
                const size_t key = (size_t) L1 * E + e;
                if (a.fast ? s_ptab[i] != 0ull || s_pho[i] != 0
                           : a.d.tab[key] != 0ull || (a.d.helper_owned && a.d.helper_owned[key])) continue;
                const unsigned long long src = a.fast ? s_prtab[i] : rtab[key];
                if (src == 0ull) continue;
                unsigned long long* const q1 = a.fast ? s_sp1 : sp1;
                int navail = 0, first = -1;
                for (int j = 0; j < kSpares; ++j)
                    if (q1[j] != 0ull) {
                        ++navail;
                        if (first < 0) first = j;
                    }
                if (navail < 2) break;
                const unsigned long long dst = q1[first];
                q1[first] = 0ull;
                if (a.fast) sp1[first] = 0ull;
                a.d.tab[key] = dst;
                a.d.pf_src[npf] = src;
                a.d.pf_dst[npf] = dst;
                s_pfid[npf] = e;
                s_pfptr[npf] = dst;
                ++npf;
            }
        }
        *a.d.pf_n = npf;
        s_npf = npf;
        const unsigned int seq = *a.d.seq + 1;
        *a.d.seq = seq;
        s_seq = seq;
        *a.d.wait_seq = mask ? seq : 0u;
        if (a.d.cpu_seq != nullptr) *a.d.cpu_seq = cpu ? seq : 0u;
        *a.d.cpu_flag = 0;
        pt[3] = clock64();   // the prefetch and the sequence
        if (a.prof != nullptr) {
            atomicAdd(a.prof + 9, (unsigned long long) (pt[0] - pt0));
            atomicAdd(a.prof + 10, (unsigned long long) (pt[1] - pt[0]));
            atomicAdd(a.prof + 11, (unsigned long long) (pt[2] - pt[1]));
            atomicAdd(a.prof + 12, (unsigned long long) (pt[3] - pt[2]));
        }
    }
    __syncthreads();
    ROUTE_MARK(4);   // thread 0's plan
    if (tid < 8) {
        const bool on = tid < a.k;
        if (on) {
            a.d.plan_ptr[tid] = s_plan[tid];
            a.d.plan_w[tid] = s_w[tid];
            a.d.plan_id[tid] = s_ids[tid];
            // R75: a hot expert the pool expanded reads its weights from the 262-byte blob instead
            if (a.d.exp_ptr != nullptr)
                a.d.exp_ptr[tid] = a.d.exp_table != nullptr
                                       ? a.d.exp_table[(size_t) a.layer * (size_t) a.n_expert + (size_t) s_ids[tid]]
                                       : 0ull;
        }
        a.d.fetch_src[tid] = on ? s_fsrc[tid] : 0ull;
    }
    MoeRequest* rq = ring_entry(a.d.ring, s_seq, a.d.ring_n, a.d.ring_stride);
    if (s_cpu != 0u && !a.fast)
        for (int e = tid; e < a.n_embd; e += ROUTE_THREADS) rq->x[e] = a.x[e];
    // the request's fields before x: put together in shared memory by thread 0, then out over PCIe in 8-byte words by
    // as many threads at once (thread 0's ~70 scalar stores to host memory one after another were most of the
    // kernel's time); the first word holds seq (written last, below) and layer - layer goes alone
    constexpr int kHeadWords = (int) (offsetof(MoeRequest, x) / 8);
    static_assert(offsetof(MoeRequest, x) % 8 == 0 && offsetof(MoeRequest, layer) == 4, "MoeRequest's head");
    __shared__ unsigned long long s_rq[kHeadWords];
    ROUTE_MARK(5);   // the plan out, the request's x
    if (a.fast) {
        // the same fields as thread 0's loop below, a thread a field (or a route entry's fields)
        MoeRequest* q = (MoeRequest*) s_rq;
        if (tid == 0) {
            q->layer = a.layer;
            q->error = 0;
            q->miss_mask = s_mask;
            q->fetch_mask = s_fetch;
            q->promo_mask = s_promo;
            q->cpu_mask = s_cpu;
            q->win = a.win;
            q->win_n = a.win_n;
            q->win_rows = a.win_rows;
            q->pad_ = 0;
            q->skip_mask = s_skip;
            q->pf_n = s_npf;
            rq->layer = a.layer;
        } else if (tid >= 32 && tid < 40) {
            const int i = tid - 32;
            const bool on = i < a.k;
            q->ids[i] = on ? s_ids[i] : 0;
            q->w[i] = on ? s_w[i] : 0.0f;
            q->promo_ptr[i] = on ? s_pp[i] : 0ull;
            q->pred[i] = on ? s_pred[i] : 0;
            q->cpu_src[i] = on ? s_cs[i] : 0ull;
            q->pf_ids[i] = i < s_npf ? s_pfid[i] : 0;
            q->pf_ptr[i] = i < s_npf ? s_pfptr[i] : 0ull;
        } else if (tid >= 64 && tid < 64 + kAhead * 8) {
            const int d2 = (tid - 64) / 8, i = (tid - 64) % 8;
            q->ahead[d2][i] = d2 < a.n_ahead && i < a.k ? s_ah[d2][i] : (short) -1;
        } else if (tid >= 128 && tid < 144) {
            const int i = tid - 128;
            q->near_ids[i] = i < a.near_n ? (short) s_near[i] : (short) -1;
        }
    } else if (tid == 0) {
        MoeRequest* q = (MoeRequest*) s_rq;
        q->layer = a.layer;
        q->error = 0;
        q->miss_mask = s_mask;
        q->fetch_mask = s_fetch;
        q->promo_mask = s_promo;
        q->cpu_mask = s_cpu;
        q->win = a.win;
        q->win_n = a.win_n;
        q->win_rows = a.win_rows;
        q->pad_ = 0;
        q->skip_mask = s_skip;
        for (int i = 0; i < 8; ++i) {
            const bool on = i < a.k;   // (the entries past k as the host never reads them: zero)
            q->ids[i] = on ? s_ids[i] : 0;
            q->w[i] = on ? s_w[i] : 0.0f;
            q->promo_ptr[i] = on ? s_pp[i] : 0ull;
            q->pred[i] = on ? s_pred[i] : 0;
            q->cpu_src[i] = on ? s_cs[i] : 0ull;
            q->pf_ids[i] = i < s_npf ? s_pfid[i] : 0;
            q->pf_ptr[i] = i < s_npf ? s_pfptr[i] : 0ull;
        }
        q->pf_n = s_npf;
        for (int d2 = 0; d2 < kAhead; ++d2)
            for (int i = 0; i < 8; ++i) q->ahead[d2][i] = d2 < a.n_ahead && i < a.k ? s_ah[d2][i] : (short) -1;
        for (int i = 0; i < 16; ++i) q->near_ids[i] = i < a.near_n ? (short) s_near[i] : (short) -1;
        rq->layer = a.layer;
    }
    __syncthreads();
    ROUTE_MARK(6);   // the request's head put together
    for (int w8 = 1 + tid; w8 < kHeadWords; w8 += ROUTE_THREADS) ((unsigned long long*) rq)[w8] = s_rq[w8];
    __threadfence_system();
    __syncthreads();
    ROUTE_MARK(7);   // the head out to host memory and fenced
    if (tid == 0) {
        __threadfence_system();
        rq->seq = s_seq;
#if defined(__HIPCC__)
        // The CPU polls this signal without a stream query. As in upstream #697,
        // publish the signal itself after publishing the request payload.
        __threadfence_system();
#endif
    }
    ROUTE_MARK(8);   // the sequence published
    if (a.prof != nullptr && tid == 0) atomicAdd(a.prof + 15, 1ull);
#undef ROUTE_MARK
}

// a bounded wait for the host's answer gave up (MoeDev::wait_diag, read by the host's stall report): one thread
__device__ inline void wait_gave_up(unsigned int* diag, unsigned int kind, unsigned int need, unsigned int saw) {
    if (diag == nullptr) return;
    volatile unsigned int* v = diag;
    v[1] = kind;
    v[2] = need;
    v[3] = saw;
    __threadfence_system();
    v[0] = v[0] + 1u;
    __threadfence_system();
}

__global__ void moe_wait_kernel(MoeDev d, int n_embd) {
    __shared__ unsigned int s_need;
    const int tid = threadIdx.x;
    if (tid == 0) s_need = *d.wait_seq;
    __syncthreads();
    if (s_need == 0) return;
    const MoeResponse* r = (const MoeResponse*) d.resp;
    if (tid == 0) {
        // spin on the host's answer (bounded: a dead host must not hang the GPU forever - ~60 s)
        const long long t0 = clock64();
        while (r->seq != s_need) {
            if (clock64() - t0 > (1ll << 36)) { wait_gave_up(d.wait_diag, 1u, s_need, r->seq); break; }
        }
        __threadfence_system();
    }
    __syncthreads();
    // the disk-only experts: the host read each into host-mapped memory and answers with that SOURCE; the
    // fetch kernel copies it into the slot the route already planned
    const unsigned int pm = ((volatile const MoeResponse*) r)->ptr_mask;
    if (tid < 8 && (pm >> tid) & 1u) d.fetch_src[tid] = ((volatile const MoeResponse*) r)->ptr[tid];
    const int nu = ((volatile const MoeResponse*) r)->n_upd;
    for (int u = tid; u < nu && u < 64; u += blockDim.x)
        d.tab[((volatile const MoeResponse*) r)->upd_key[u]] = ((volatile const MoeResponse*) r)->upd_val[u];
    if (((volatile const MoeResponse*) r)->cpu) {
        for (int e = tid; e < n_embd; e += blockDim.x) d.cpu_part[e] = ((volatile const MoeResponse*) r)->cpu_part[e];
        if (tid == 0) *d.cpu_flag = 1;
    }
}

// the CPU LANE's answer for the last route (when it sent experts to the host): spin, then out += its weighted sum
__global__ void moe_cpu_wait_kernel(MoeDev d, int n_embd, float* out) {
    __shared__ unsigned int s_need;
    const int tid = threadIdx.x;
    if (tid == 0) s_need = *d.cpu_seq;
    __syncthreads();
    if (s_need == 0) return;
    const CpuAnswer* r = (const CpuAnswer*) d.cpu_ans;
    if (tid == 0) {
        const long long t0 = clock64();   // bounded like moe_wait (~60 s)
        while (r->seq != s_need) {
            if (clock64() - t0 > (1ll << 36)) { wait_gave_up(d.wait_diag, 2u, s_need, r->seq); break; }
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int e = tid; e < n_embd; e += blockDim.x) out[e] += ((volatile const CpuAnswer*) r)->part[e];
}

// the deferred form (MAYA_GLM_DEFER_CPU): the answer of a layer whose FFN write already went out without it, added to
// the streams it would have reached - R[j] += post[j] * part (the layer's FFN-side post weights)
__global__ void moe_cpu_wait_streams_kernel(MoeDev d, int n_embd, const float* post, float* R, int hc) {
    __shared__ unsigned int s_need;
    __shared__ float s_post[8];
    const int tid = threadIdx.x;
    if (tid == 0) s_need = *d.cpu_seq;
    if (tid < hc) s_post[tid] = post[tid];
    __syncthreads();
    if (s_need == 0) return;
    const CpuAnswer* r = (const CpuAnswer*) d.cpu_ans;
    if (tid == 0) {
        const long long t0 = clock64();
        while (r->seq != s_need) {
            if (clock64() - t0 > (1ll << 36)) { wait_gave_up(d.wait_diag, 3u, s_need, r->seq); break; }
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int e = tid; e < n_embd; e += blockDim.x) {
        const float v = ((volatile const CpuAnswer*) r)->part[e];
        for (int j = 0; j < hc; ++j) R[(size_t) j * n_embd + e] += s_post[j] * v;
    }
}

__global__ void __launch_bounds__(256) moe_prefetch_kernel(MoeDev d, size_t n16) {
    const int n = *d.pf_n;
    for (int i = 0; i < n; ++i) {
        const uint4* s = (const uint4*) d.pf_src[i];
        uint4* t = (uint4*) d.pf_dst[i];
        for (size_t j = blockIdx.x * (size_t) blockDim.x + threadIdx.x; j < n16; j += (size_t) gridDim.x * blockDim.x)
            t[j] = s[j];
    }
}

// MAYA_GLM_STREAM_FETCH: the response's streamed entries (posted before their disk reads finished).  0 when the
// route had no disk misses, or the answer is not this route's (a wait that gave up).
__device__ unsigned int moe_stream_mask(const MoeDev& d) {
    if (d.wait_seq == nullptr || d.resp == nullptr) return 0u;
    const unsigned int need = *(volatile const unsigned int*) d.wait_seq;
    if (need == 0u) return 0u;
    const volatile MoeResponse* r = (const volatile MoeResponse*) d.resp;
    return r->seq == need ? r->stream_mask : 0u;
}

// entry i of a streamed response: each chunk copied from its RAM landing slot once the host's read of it set its
// ready bit (part * n + chunk, fast_read_part's layout), so the PCIe pull runs behind the SSD read instead of after
// it (zephel01/Abyss d626d96).  Block b takes the chunks b modulo their count; with more blocks than chunks each chunk
// is split between them.  A bit that never comes gives up after ~60 s like moe_wait.  (Every value deciding this
// block's path is the same for all its threads: the __syncthreads below are reached by all or none.)
__device__ void moe_stream_copy(const MoeDev& d, int i, const uint8_t* s, uint8_t* t) {
    const volatile MoeResponse* r = (const volatile MoeResponse*) d.resp;
    const int rch = r->s_chunks;
    const unsigned long long gu = r->s_gu, dn = r->s_dn;
    const int nb = 3 * rch, G = (int) gridDim.x, b = (int) blockIdx.x;
    const bool split = G >= nb;
    const int nsub = split ? G / nb : 1, sub = split ? b / nb : 0;
    if (nb <= 0 || sub >= nsub) return;
    for (int bit = split ? b % nb : b; bit < nb; bit += split ? nb : G) {
        const int part = bit / rch, c = bit % rch;
        const unsigned long long len = part == 2 ? dn : gu;
        const unsigned long long piece = ((len + (unsigned long long) rch - 1) / rch + 4095ull) & ~4095ull;
        const unsigned long long c0 = min(len, (unsigned long long) c * piece), c1 = min(len, c0 + piece);
        if (c1 <= c0) continue;
        const unsigned long long n = c1 - c0, per = ((n + nsub - 1) / nsub + 15ull) & ~15ull;
        const unsigned long long a0 = min(n, (unsigned long long) sub * per), a1 = min(n, a0 + per);
        if (a1 <= a0) continue;
        if (threadIdx.x == 0) {
            const long long t0 = clock64();
            while (((r->ready[i] >> bit) & 1u) == 0u) {
                if (clock64() - t0 > (1ll << 36)) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(128);   // (fewer polls over PCIe beside the copies)
#endif
            }
            __threadfence_system();
        }
        __syncthreads();
        const unsigned long long off = (part == 0 ? 0ull : part == 1 ? gu : 2ull * gu) + c0 + a0;
        const uint8_t* sp = s + off;
        uint8_t* tp = t + off;
        const size_t nbytes = (size_t) (a1 - a0);
        if ((((unsigned long long) sp | (unsigned long long) tp) & 15ull) == 0ull) {
            const size_t m16 = nbytes / 16;
            for (size_t j = threadIdx.x; j < m16; j += blockDim.x) ((uint4*) tp)[j] = ((const uint4*) sp)[j];
            for (size_t j = m16 * 16 + threadIdx.x; j < nbytes; j += blockDim.x) tp[j] = sp[j];
        } else {
            for (size_t j = threadIdx.x; j < nbytes; j += blockDim.x) tp[j] = sp[j];
        }
        __syncthreads();
    }
}

// one block per SM, 16-byte loads: the PCIe pull measured 11.5 GB/s (a little over cudaMemcpy's 10.7)
__global__ void __launch_bounds__(256) moe_fetch_kernel(MoeDev d, int k, size_t n16) {
    __shared__ unsigned int s_sm;
    if (threadIdx.x == 0) s_sm = moe_stream_mask(d);
    __syncthreads();
    for (int i = 0; i < k; ++i) {
        const unsigned long long src = d.fetch_src[i];
        if (src == 0ull) continue;
        if ((s_sm >> i) & 1u) {
            moe_stream_copy(d, i, (const uint8_t*) src, (uint8_t*) d.plan_ptr[i]);
            continue;
        }
        const uint4* s = (const uint4*) src;
        uint4* t = (uint4*) d.plan_ptr[i];
        for (size_t j = blockIdx.x * (size_t) blockDim.x + threadIdx.x; j < n16; j += (size_t) gridDim.x * blockDim.x)
            t[j] = s[j];
    }
}

// moe_wait + moe_fetch in one launch (MAYA_GLM_SKIP_EMPTY, the batched rows): block 0 waits for the host's answer to
// the route's disk misses (when it had any) and applies it as moe_wait does, then hands the misses' sources to the
// other blocks through fetch_src and a reset wait_seq (device memory: they spin on L2, not on the host over PCIe); every
// block then copies its share of each entry with a source, as moe_fetch does.  A route with neither (most of them)
// costs one near-empty launch instead of two launches and the gap between them.
__global__ void __launch_bounds__(256) moe_wait_fetch_kernel(MoeDev d, int n_embd, int k, size_t n16) {
    __shared__ unsigned int s_need;
    __shared__ unsigned long long s_src[8];
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_need = *(volatile unsigned int*) d.wait_seq;
        __threadfence();   // (0 read after block 0's reset: its fetch_src writes are seen below)
    }
    __syncthreads();
    if (s_need != 0u) {
        if (blockIdx.x == 0) {
            const MoeResponse* r = (const MoeResponse*) d.resp;
            if (tid == 0) {
                const long long t0 = clock64();   // bounded like moe_wait (~60 s)
                while (((volatile const MoeResponse*) r)->seq != s_need) {
                    if (clock64() - t0 > (1ll << 36)) {
                        wait_gave_up(d.wait_diag, 5u, s_need, ((volatile const MoeResponse*) r)->seq);
                        break;
                    }
                }
                __threadfence_system();
            }
            __syncthreads();
            const unsigned int pm = ((volatile const MoeResponse*) r)->ptr_mask;
            if (tid < 8 && (pm >> tid) & 1u) d.fetch_src[tid] = ((volatile const MoeResponse*) r)->ptr[tid];
            const int nu = ((volatile const MoeResponse*) r)->n_upd;
            for (int u = tid; u < nu && u < 64; u += blockDim.x)
                d.tab[((volatile const MoeResponse*) r)->upd_key[u]] = ((volatile const MoeResponse*) r)->upd_val[u];
            if (((volatile const MoeResponse*) r)->cpu) {
                for (int e = tid; e < n_embd; e += blockDim.x)
                    d.cpu_part[e] = ((volatile const MoeResponse*) r)->cpu_part[e];
                if (tid == 0) *d.cpu_flag = 1;
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) *(volatile unsigned int*) d.wait_seq = 0u;   // (the next route sets it again)
        } else if (tid == 0) {
            // the grid is one block an SM, all resident at once: block 0 runs while the others spin
            const long long t0 = clock64();
            while (*(volatile unsigned int*) d.wait_seq == s_need) {
                if (clock64() - t0 > (1ll << 36)) { wait_gave_up(d.wait_diag, 5u, s_need, 0u); break; }
            }
            __threadfence();
        }
        __syncthreads();
    }
    if (tid < 8) s_src[tid] = tid < k ? ((volatile const unsigned long long*) d.fetch_src)[tid] : 0ull;
    __shared__ unsigned int s_sm;   // MAYA_GLM_STREAM_FETCH's streamed entries (block 0 reset wait_seq: s_need)
    if (tid == 0)
        s_sm = s_need != 0u && d.resp != nullptr && ((volatile const MoeResponse*) d.resp)->seq == s_need
                   ? ((volatile const MoeResponse*) d.resp)->stream_mask : 0u;
    __syncthreads();
    for (int i = 0; i < k; ++i) {
        const unsigned long long src = s_src[i];
        if (src == 0ull) continue;
        if ((s_sm >> i) & 1u) {
            moe_stream_copy(d, i, (const uint8_t*) src, (uint8_t*) d.plan_ptr[i]);
            continue;
        }
        const uint4* s = (const uint4*) src;
        uint4* t = (uint4*) d.plan_ptr[i];
        for (size_t j = blockIdx.x * (size_t) blockDim.x + threadIdx.x; j < n16; j += (size_t) gridDim.x * blockDim.x)
            t[j] = s[j];
    }
}

// a batched step's CPU-lane answers, one block a row (moe_cpu_wait_kernel's, n launches in one)
__global__ void moe_cpu_wait_rows_kernel(CpuWaitRows w, int n_embd) {
    __shared__ unsigned int s_need;
    const int r = blockIdx.x, tid = threadIdx.x;
    if (tid == 0) s_need = *w.seq[r];
    __syncthreads();
    if (s_need == 0) return;
    const CpuAnswer* a = (const CpuAnswer*) w.ans[r];
    if (tid == 0) {
        const long long t0 = clock64();   // bounded like moe_wait (~60 s)
        while (a->seq != s_need) {
            if (clock64() - t0 > (1ll << 36)) break;
        }
        __threadfence_system();
    }
    __syncthreads();
    float* out = w.out[r];
    for (int e = tid; e < n_embd; e += blockDim.x) out[e] += ((volatile const CpuAnswer*) a)->part[e];
}

constexpr int GU_ROWS = 32;   // h values (gate rows = up rows) per block: one q8_1 block of h
constexpr int GU_WARPS = 16;  // ... 2 gate + 2 up rows per warp (8 per warp measured 90 vs 65 us a layer: occupancy)
// R6: the words of one q8_1 activation row at the experts' largest n_embd (4096): 1152 words = 4608 B.
constexpr int R6_GX_WORDS = (4096 / 32) * (int) (sizeof(block_q8_1) / 4);

// grid (n_ff / GU_ROWS, k [+ 1]): the extra row of blocks (blockIdx.y == k) computes the SHARED expert's down rows
// into sh_out while the routed experts' blocks run - in moe_down it was a serial tail (~25 us of 72)
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
template<int TG, int NW = GU_WARPS, bool LUT = false, bool GLOBAL = false, bool SPLIT = false,
         bool DIRECT = false, bool WIDE = false, int MINWAVES = 0, bool MULTI = false, bool STG = false,
         int KU = 1, bool EXP = false>
__attribute__((amdgpu_waves_per_eu(MINWAVES > 0 ? MINWAVES : 1)))
__global__ void __launch_bounds__(NW * 32)
#else
template<int TG>
__global__ void __launch_bounds__(GU_WARPS * 32)
#endif
moe_gate_up_kernel(MoeDev d, int k, int n_embd, int n_ff, float limit,
                                                                    const block_q8_1* __restrict__ xq,
                                                                    block_q8_1* __restrict__ hq,
                                                                    const uint8_t* __restrict__ sh_down, int sh_type,
                                                                    const block_q8_1* __restrict__ sh_hq, int n_ff_sh,
                                                                    float* __restrict__ sh_out, int sign_tab,
                                                                    const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
#if !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    constexpr int NW = GU_WARPS;
    const int ei = blockIdx.y, chunk = blockIdx.x, n_chunks = (int) gridDim.x;
#else
    int ei = blockIdx.y, chunk = blockIdx.x, n_chunks = (int) gridDim.x;
    if constexpr (MULTI) {
        // moe_experts_multi: x = (expert, token) with the token fastest, y = the chunk - every token's blocks for a chunk
        // run together; token t's plan, input, h and shared expert at d's mt_ strides
        const int t = (int) blockIdx.x % d.mt_T;
        ei = (int) blockIdx.x / d.mt_T;
        chunk = blockIdx.y;
        n_chunks = (int) gridDim.y;
        d.plan_ptr += 8 * t;
        xq += (size_t) t * d.mt_xq_s;
        hq += (size_t) t * d.mt_hq_s;
        if (sh_hq != nullptr) sh_hq += (size_t) t * d.mt_sh_hq_s;
        if (sh_out != nullptr) sh_out += (size_t) t * d.mt_out_s;
    }
#endif
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    if constexpr (!SPLIT)
#endif
    if (ei == k) {
        const int per = (n_embd + n_chunks - 1) / n_chunks;
        const int r1 = min(n_embd, (chunk + 1) * per);
        for (int r = chunk * per + warp; r < r1; r += NW) {
            const float v = any_row_dot(sh_type, sh_down, r, sh_hq, nullptr, n_ff_sh, lane);
            if (lane == 0) sh_out[r] = v;
        }
        return;
    }
    const unsigned long long ptr = d.plan_ptr[ei];
    if (ptr == 0ull) return;
    // R75: this expert's weights may be in the 262-byte expanded layout (a hot expert the pool expanded).
    // EXP is compile-time: with it off the pointer, the branch and rows_dot_exp21 all vanish, so a model with
    // nothing expanded compiles and runs exactly as it did before this change.
    const uint8_t* exp_blob = nullptr;
    if constexpr (EXP) {
        if (TG == 21 && d.exp_ptr != nullptr) {
            if (threadIdx.x == 0 && d.exp_stat != nullptr) atomicAdd((unsigned long long*) &d.exp_stat[1], 1ull);
            exp_blob = (const uint8_t*) d.exp_ptr[ei];
            if (exp_blob != nullptr && threadIdx.x == 0 && d.exp_stat != nullptr)
                atomicAdd((unsigned long long*) &d.exp_stat[0], 1ull);
        }
    }
    __shared__ float sg[GU_ROWS], su[GU_ROWS];
    __shared__ uint32_t s_tab[TabWords<TG>::n > 0 ? TabWords<TG>::n : 1];
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    // R6: STG makes the shared pointer, not a run-time branch, choose the activation's address space.  The two
    // arms are separate instantiations; the branch version measured -15% against the shipped kernel even with the
    // staging off (the loads lose their address space).  4608 B on top of the codebook + sign tables.
    __shared__ int s_gx[STG ? R6_GX_WORDS : 1];
#endif
    const block_q8_1* xg = xq;
#if GLMF_SM60
    __shared__ __align__(16) uint32_t s_sg[sm60_sign_on<TG> ? sm60_sign_n<TG> * sm60_sign_w<TG> : 1];
    if constexpr (sm60_sign_on<TG>) sm60_load_signs<TG>(s_sg);
    // the layer input staged in shared memory when the launch gives it the room (moe_gate_up on cc 6.0: every block
    // reads the same 4.6 KB, the calls' activation loads then hit shared memory - IQ2_S 274 -> 256 us on a PH402 die)
    {
        extern __shared__ int s_gx[];
        uint32_t dyn;
        asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn));
        const int nxw = (n_embd / 32) * (int) (sizeof(block_q8_1) / 4);
        if (dyn >= (uint32_t) nxw * 4u) {
            for (int i = threadIdx.x; i < nxw; i += blockDim.x) s_gx[i] = ((const int*) xq)[i];
            xg = (const block_q8_1*) s_gx;
        }
    }
#endif
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    __shared__ uint4 s_sign[LUT && !DIRECT ? sign_count<TG> : 1];
    if constexpr (LUT && !DIRECT) load_signs<TG>(s_sign);
    // R3: the 256-entry sign table (4 KB), for the types sign_tab_on<TG> admits when the caller asked for it.
    __shared__ uint4 s_stab[sign_tab_on<TG> ? 256 : 1];
    if constexpr (sign_tab_on<TG>) {
        if (sign_tab) load_sign_tab21(s_stab);
    }
    if constexpr (!GLOBAL)
#endif
    load_tab<TG>(s_tab);
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    if constexpr (STG) {
        const int nxw = (n_embd / 32) * (int) (sizeof(block_q8_1) / 4);
        for (int i = threadIdx.x; i < nxw && i < R6_GX_WORDS; i += blockDim.x) s_gx[i] = ((const int*) xq)[i];
        xg = (const block_q8_1*) s_gx;
    }
#endif
    __syncthreads();
    const bool expanded = exp_blob != nullptr;
    const size_t rb = expanded ? (size_t) (n_embd / 256) * 262 : rbytes<TG>(n_embd);
    const uint8_t* blob = expanded ? (gbase + (size_t) exp_blob) : (gbase + (size_t) ptr);
    // each warp: 2 gate + 2 up rows in ONE pass (one activation load per call for all four)
    constexpr int RPW = GU_ROWS / NW;
    const uint8_t* rows[2 * RPW];
#pragma unroll
    for (int j = 0; j < RPW; ++j) {
        const int r = chunk * GU_ROWS + warp * RPW + j;
        rows[j] = blob + (size_t) r * rb;
        rows[RPW + j] = blob + (size_t) n_ff * rb + (size_t) r * rb;
    }
    float s[2 * RPW];
    const uint32_t* tab = s_tab;
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    if constexpr (GLOBAL) tab = TG == 16 ? (const uint32_t*) iq2xxs_grid :
                                TG == 18 ? (const uint32_t*) iq3xxs_grid : (const uint32_t*) iq2s_grid;
    if constexpr (LUT) {
        // R3: the sign table when the launch asked for it (sign_tab_on<TG> only admits IQ3_S)
        if constexpr (sign_tab_on<TG>) {
            if (expanded) {
                // R75b: one row a warp, like the probe that measured 1.77x (rows_dot_tab's 2 rows a warp share the
                // activation load but put two dp4a chains in one warp - measured 3.4x *slower* than packed, so the
                // shape matters more than the saved loads).
                rows_dot_exp21<RPW>(rows, xg, n_embd, lane, s);
                rows_dot_exp21<RPW>(rows + RPW, xg, n_embd, lane, s + RPW);
            }
            else if (sign_tab) rows_dot_tab<TG, 2 * RPW, KU>(rows, xg, n_embd, lane, tab, s_stab, s);
            else rows_dot_rdna<TG, 2 * RPW>(rows, xg, n_embd, lane, tab, s_sign, s, DIRECT, WIDE);
        } else {
            rows_dot_rdna<TG, 2 * RPW>(rows, xg, n_embd, lane, tab, s_sign, s, DIRECT, WIDE);
        }
    } else
#endif
#if GLMF_SM60
    if constexpr (sm60_sign_on<TG>) rows_dot<TG, 2 * RPW, true>(rows, xg, n_embd, lane, tab, s, s_sg); else
#endif
    rows_dot<TG, 2 * RPW>(rows, xg, n_embd, lane, tab, s);
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < RPW; ++j) {
            sg[warp * RPW + j] = s[j];
            su[warp * RPW + j] = s[RPW + j];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float g = fminf(sg[lane], limit);
        const float u = fminf(fmaxf(su[lane], -limit), limit);
        q8_1_store_warp((g / (1.0f + expf(-g))) * u, hq + (size_t) ei * (n_ff / 32) + chunk, lane);
    }
}

constexpr int DOWN_ROWS = 4;

#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
template<int TD, int NR = DOWN_ROWS, bool LUT = false, bool GLOBAL = false, bool DIRECT = false, bool WIDE = false,
         bool MULTI = false>
#else
template<int TD>
#endif
__global__ void __launch_bounds__(256) moe_down_kernel(MoeDev d, int k, int n_embd, int n_ff, size_t down_off,
                                                       const block_q8_1* __restrict__ hq,
                                                       const float* __restrict__ sh_out, float* __restrict__ out,
                                                       const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
#if !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    constexpr int NR = DOWN_ROWS;
    const int rb0 = blockIdx.x;
#else
    int rb0 = blockIdx.x;
    if constexpr (MULTI) {
        // moe_experts_multi: x = (row block, token) with the token fastest; token t's plan, h, shared expert output,
        // output and CPU part at d's mt_ strides
        const int t = (int) blockIdx.x % d.mt_T;
        rb0 = (int) blockIdx.x / d.mt_T;
        d.plan_ptr += 8 * t;
        d.plan_w += 8 * t;
        hq += (size_t) t * d.mt_hq_s;
        if (sh_out != nullptr) sh_out += (size_t) t * d.mt_out_s;
        out += (size_t) t * d.mt_out_s;
        d.cpu_flag += t;
        d.cpu_part += (size_t) t * d.mt_cpu_s;
    }
#endif
    // NR output rows per block; warp w computes those rows for expert w (one activation load per call
    // for all of them), the combine runs in plan order like the reference's axpy chain
    __shared__ unsigned long long s_ptr[8];
    __shared__ float s_w[8];
    __shared__ float s_part[8][NR];
    __shared__ uint32_t s_tab[TabWords<TD>::n > 0 ? TabWords<TD>::n : 1];
#if GLMF_SM60
    __shared__ __align__(16) uint32_t s_sg[sm60_sign_on<TD> ? sm60_sign_n<TD> * sm60_sign_w<TD> : 1];
    if constexpr (sm60_sign_on<TD>) sm60_load_signs<TD>(s_sg);
#endif
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    __shared__ uint4 s_sign[LUT && !DIRECT ? sign_count<TD> : 1];
    if constexpr (LUT && !DIRECT) load_signs<TD>(s_sign);
    if constexpr (!GLOBAL)
#endif
    load_tab<TD>(s_tab);
    if (threadIdx.x < 8) {
        s_ptr[threadIdx.x] = (int) threadIdx.x < k ? d.plan_ptr[threadIdx.x] : 0ull;
        s_w[threadIdx.x] = (int) threadIdx.x < k ? d.plan_w[threadIdx.x] : 0.0f;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = rb0 * NR;
    const size_t drb = rbytes<TD>(n_ff);
    {
        float s[NR];
        if (warp < k && s_ptr[warp] != 0ull) {
            const uint8_t* rows[NR];
#pragma unroll
            for (int j = 0; j < NR; ++j) rows[j] = gbase + (size_t) s_ptr[warp] + down_off + (size_t) (r0 + j) * drb;
            const uint32_t* tab = s_tab;
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
            if constexpr (GLOBAL) tab = TD == 16 ? (const uint32_t*) iq2xxs_grid :
                                        TD == 18 ? (const uint32_t*) iq3xxs_grid : (const uint32_t*) iq2s_grid;
            if constexpr (LUT) {
                rows_dot_rdna<TD, NR>(rows, hq + (size_t) warp * (n_ff / 32), n_ff, lane, tab, s_sign, s, DIRECT, WIDE);
            } else
#endif
#if GLMF_SM60
            if constexpr (sm60_sign_on<TD>) rows_dot<TD, NR, true>(rows, hq + (size_t) warp * (n_ff / 32), n_ff, lane, tab, s, s_sg); else
#endif
            rows_dot<TD, NR>(rows, hq + (size_t) warp * (n_ff / 32), n_ff, lane, tab, s);
        } else {
#pragma unroll
            for (int j = 0; j < NR; ++j) s[j] = 0.0f;
        }
        if (lane == 0)
#pragma unroll
            for (int j = 0; j < NR; ++j) s_part[warp][j] = s[j];
    }
    __syncthreads();
    if (threadIdx.x < NR) {
        const int j = threadIdx.x, r = r0 + j;
        float m = 0.0f;
        for (int i = 0; i < k; ++i) m += s_w[i] * s_part[i][j];
        if (*d.cpu_flag) m += d.cpu_part[r];
        out[r] = m + (sh_out != nullptr ? sh_out[r] : 0.0f);
    }
}

// ---------------------------------------------------------------- the prompt path's lightly routed experts
// An expert with a few rows (tokens) of a prompt chunk: its weights read ONCE, each 32-value sub-block decoded once
// and dotted with up to LR_MT tokens at a time (MMQ computes tiles of 64-128 tokens - mostly empty at ~10 rows an
// expert, as at a 300-token prompt).  The sub-block decode is the decode path's dw<T>, split from its dot.
constexpr int LR_MT = 4;
#ifndef GLMF_LR_MT2
#define GLMF_LR_MT2 8
#endif
constexpr int LR_MT2 = GLMF_LR_MT2;   // tokens a pass of the light kernels (rows_multi2)
template<int T>
__device__ __forceinline__ void dwm(const uint8_t* row, int kbx, int iqs, const XV* x, int nt, const uint32_t* tab,
                                    float* acc) {
    int g[8];
    if constexpr (T == 19) {
        const block_iq1_s* bq1 = (const block_iq1_s*) row + kbx;
        const int qs_packed = get_int_b2(bq1->qs, iqs);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq1->qh[iqs];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid = tab[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
            g[l0] = (grid >> 0) & 0x0F0F0F0F;
            g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
        }
        const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
        const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
#pragma unroll
        for (int t = 0; t < LR_MT; ++t) {
            if (t >= nt) break;
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) sumi = __dp4a(g[i], x[t].u[i], sumi);
            acc[t] += d1q * (x[t].d * sumi + x[t].s * delta);
        }
    } else if constexpr (T == 18) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            g[l0] = (int) __vsub4(grid_pos.x ^ signs0, signs0);
            g[l0 + 1] = (int) __vsub4(grid_pos.y ^ signs1, signs1);
        }
        const int ls = aux32 >> 28;
        const float d = __half2float(bq3->d);
#pragma unroll
        for (int t = 0; t < LR_MT; ++t) {
            if (t >= nt) break;
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) sumi = __dp4a(g[i], x[t].u[i], sumi);
            sumi = (ls * sumi + sumi / 2) / 2;
            acc[t] += d * x[t].d * sumi;
        }
    } else {   // 16: IQ2_XXS
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) row + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = (const uint8_t*) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2*) tab)[aux8[k0 / 2]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            g[k0] = (int) __vsub4(grid_pos.x ^ signs0, signs0);
            g[k0 + 1] = (int) __vsub4(grid_pos.y ^ signs1, signs1);
        }
        const int ls = aux32 >> 27 | 1;
        const float d = __half2float(bq2->d);
#pragma unroll
        for (int t = 0; t < LR_MT; ++t) {
            if (t >= nt) break;
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) sumi = __dp4a(g[i], x[t].u[i], sumi);
            sumi = sumi * ls / 8;
            acc[t] += d * x[t].d * sumi;
        }
    }
}

// one 32-value sub-block decoded (dwm's first half), then dotted with any number of activations
struct Dec {
    int g[8];
    float a, b;   // IQ1_S: d1q, delta; IQ3_XXS / IQ2_XXS: d, -
    int ls;
};
template<int T>
__device__ __forceinline__ void dec_sub(const uint8_t* row, int kbx, int iqs, const uint32_t* tab, Dec& o) {
    if constexpr (T == 19) {
        const block_iq1_s* bq1 = (const block_iq1_s*) row + kbx;
        const int qs_packed = get_int_b2(bq1->qs, iqs);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq1->qh[iqs];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid = tab[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
            o.g[l0] = (grid >> 0) & 0x0F0F0F0F;
            o.g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
        }
        o.a = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
        o.b = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    } else if constexpr (T == 18) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            o.g[l0] = (int) __vsub4(grid_pos.x ^ signs0, signs0);
            o.g[l0 + 1] = (int) __vsub4(grid_pos.y ^ signs1, signs1);
        }
        o.ls = aux32 >> 28;
        o.a = __half2float(bq3->d);
    } else {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) row + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = (const uint8_t*) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2*) tab)[aux8[k0 / 2]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            o.g[k0] = (int) __vsub4(grid_pos.x ^ signs0, signs0);
            o.g[k0 + 1] = (int) __vsub4(grid_pos.y ^ signs1, signs1);
        }
        o.ls = aux32 >> 27 | 1;
        o.a = __half2float(bq2->d);
    }
}
template<int T>
__device__ __forceinline__ float dec_dot(const Dec& o, const XV& x) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sumi = __dp4a(o.g[i], x.u[i], sumi);
    if constexpr (T == 19) return o.a * (x.d * sumi + x.s * o.b);
    else if constexpr (T == 18) return o.a * x.d * ((o.ls * sumi + sumi / 2) / 2);
    else return o.a * x.d * (sumi * o.ls / 8);
}

// NR weight rows x MT tokens a pass: each k step decodes the NR rows' sub-blocks once, then every token's activation
// is loaded once and dotted with all NR (dwm decoded per row and per token group)
template<int T, int NR, int MT, typename XF>
__device__ __forceinline__ void rows_multi2(const uint8_t* const* rows, int n_in, int ntok, int lane, const uint32_t* tab,
                                            XF x_of, float (&out)[NR][MT], int t0) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
    const int nt = min(MT, ntok - t0);
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) out[r][t] = 0.0f;
    for (int k = lane; k < nb * Fm::ipb; k += 32) {
        const int kbx = k / Fm::ipb, ki = k % Fm::ipb, iqs = Fm::step * ki;
        Dec dr[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) dec_sub<T>(rows[r], kbx, iqs, tab, dr[r]);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= nt) break;
            const XV xv = load_xv(x_of(t0 + t) + kbx * (Fm::qk / 32) + ki);
#pragma unroll
            for (int r = 0; r < NR; ++r) out[r][t] += dec_dot<T>(dr[r], xv);
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) out[r][t] = warp_sum(out[r][t]);
}

// NR weight rows (pointers) x the rows' tokens, LR_MT tokens a pass; x(t) = the q8_1 activation of token t
template<int T, int NR, typename XF>
__device__ __forceinline__ void rows_multi(const uint8_t* const* rows, int n_in, int ntok, int lane, const uint32_t* tab,
                                           XF x_of, float (&out)[NR][LR_MT], int t0) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
    const int nt = min(LR_MT, ntok - t0);
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < LR_MT; ++t) out[r][t] = 0.0f;
    for (int k = lane; k < nb * Fm::ipb; k += 32) {
        const int kbx = k / Fm::ipb, ki = k % Fm::ipb, iqs = Fm::step * ki;
        XV xv[LR_MT];
#pragma unroll
        for (int t = 0; t < LR_MT; ++t)
            if (t < nt) xv[t] = load_xv(x_of(t0 + t) + kbx * (Fm::qk / 32) + ki);
#pragma unroll
        for (int r = 0; r < NR; ++r) dwm<T>(rows[r], kbx, iqs, xv, nt, tab, out[r]);
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < LR_MT; ++t) out[r][t] = warp_sum(out[r][t]);
}

// light[i] = {slot, r0, nr}: grid (n_ff / 32, n); 16 warps x (1 gate + 1 up row)... as the decode kernel: 2 + 2
template<int TG>
__global__ void __launch_bounds__(GU_WARPS * 32) rows_gate_up_kernel(const uint8_t* __restrict__ base, size_t stride,
                                                                     const int* __restrict__ light,
                                                                     const int* __restrict__ row_tok,
                                                                     const block_q8_1* __restrict__ xq, int n_embd,
                                                                     int n_ff, float* __restrict__ out, int ld) {
    const int i = blockIdx.y, chunk = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ uint32_t s_tab[TabWords<TG>::n > 0 ? TabWords<TG>::n : 1];
    load_tab<TG>(s_tab);
    __syncthreads();
    const int slot = light[3 * i], R0 = light[3 * i + 1], NR = light[3 * i + 2];
    const uint8_t* blob = base + (size_t) slot * stride;
    const size_t rb = rbytes<TG>(n_embd);
    constexpr int RPW = GU_ROWS / GU_WARPS;
    const uint8_t* rows[2 * RPW];
    int col[2 * RPW];
#pragma unroll
    for (int j = 0; j < RPW; ++j) {
        const int r = chunk * GU_ROWS + warp * RPW + j;
        rows[j] = blob + (size_t) r * rb;
        rows[RPW + j] = blob + (size_t) (n_ff + r) * rb;
        col[j] = r;
        col[RPW + j] = n_ff + r;
    }
    const int nblk = n_embd / 32;
    const auto x_of = [&](int t) { return xq + (size_t) row_tok[R0 + t] * nblk; };
    for (int t0 = 0; t0 < NR; t0 += LR_MT2) {
        float s[2 * RPW][LR_MT2];
        rows_multi2<TG, 2 * RPW, LR_MT2>(rows, n_embd, NR, lane, s_tab, x_of, s, t0);
        if (lane == 0)
#pragma unroll
            for (int j = 0; j < 2 * RPW; ++j)
#pragma unroll
                for (int t = 0; t < LR_MT2; ++t)
                    if (t0 + t < NR) out[(size_t) (R0 + t0 + t) * ld + col[j]] = s[j][t];
    }
}

// h = swiglu(gate, up) of the light rows [rlo, rhi) (GU at out rows, ld floats apart) -> q8_1 rows (n_ff / 32 each)
__global__ void rows_swiglu_q8_kernel(const float* __restrict__ gu, int ld, int rlo, int rhi, int n_ff, float limit,
                                      block_q8_1* __restrict__ hq) {
    const int64_t w = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31, per = n_ff / 32;
    const int64_t r = rlo + w / per, b = w % per;
    if (r >= rhi) return;
    const float* row = gu + (size_t) r * ld;
    const float gv = fminf(row[b * 32 + lane], limit);
    const float uv = fminf(fmaxf(row[n_ff + b * 32 + lane], -limit), limit);
    q8_1_store_warp((gv / (1.0f + expf(-gv))) * uv, hq + (size_t) (r - rlo) * per + b, lane);
}

// the down rows: grid (n_embd / 32, n); 16 warps x 2 rows; out row r (ld floats) cols [0, n_embd)
template<int TD>
__global__ void __launch_bounds__(GU_WARPS * 32) rows_down_kernel(const uint8_t* __restrict__ base, size_t stride,
                                                                  size_t down_off, const int* __restrict__ light,
                                                                  const block_q8_1* __restrict__ hq, int rlo, int n_ff,
                                                                  int n_embd, float* __restrict__ out, int ld) {
    const int i = blockIdx.y, chunk = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ uint32_t s_tab[TabWords<TD>::n > 0 ? TabWords<TD>::n : 1];
    load_tab<TD>(s_tab);
    __syncthreads();
    const int slot = light[3 * i], R0 = light[3 * i + 1], NR = light[3 * i + 2];
    const uint8_t* blob = base + (size_t) slot * stride + down_off;
    const size_t rb = rbytes<TD>(n_ff);
    constexpr int RPW = 2;
    const uint8_t* rows[RPW];
    int col[RPW];
#pragma unroll
    for (int j = 0; j < RPW; ++j) {
        col[j] = chunk * (GU_WARPS * RPW) + warp * RPW + j;
        rows[j] = blob + (size_t) col[j] * rb;
    }
    const int per = n_ff / 32;
    const auto x_of = [&](int t) { return hq + (size_t) (R0 + t - rlo) * per; };
    for (int t0 = 0; t0 < NR; t0 += LR_MT2) {
        float s[RPW][LR_MT2];
        rows_multi2<TD, RPW, LR_MT2>(rows, n_ff, NR, lane, s_tab, x_of, s, t0);
        if (lane == 0)
#pragma unroll
            for (int j = 0; j < RPW; ++j)
#pragma unroll
                for (int t = 0; t < LR_MT2; ++t)
                    if (t0 + t < NR) out[(size_t) (R0 + t0 + t) * ld + col[j]] = s[j][t];
    }
}

// x rows (ld floats apart) -> q8_1 rows (n / 32 blocks each): a warp a block
__global__ void rows_q8_kernel(const float* __restrict__ x, int ld, int rows, int n, block_q8_1* __restrict__ q) {
    const int64_t w = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31, per = n / 32;
    if (w >= (int64_t) rows * per) return;
    const int64_t r = w / per, b = w % per;
    q8_1_store_warp(x[(size_t) r * ld + b * 32 + lane], q + (size_t) r * per + b, lane);
}

// ---------------------------------------------------------------- the NextN block's glue
// A chained draft's embedding row: row *tok of token_embd kept on the device, the token the previous draft step's argmax
// left there.  Dequantized as ggml's to_float does it, so the floats are the host's bit for bit: Q6_K d * scale * q (the
// two products in that order, dequantize_row_q6_K), Q8_0 q * d.  One thread a value.
__global__ void embed_tok_kernel(const void* __restrict__ table, int type, int n_rows, const int* __restrict__ tok,
                                 int n_embd, float* __restrict__ out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_embd) return;
    const int t = *tok;
    if (t < 0 || t >= n_rows) {   // (never: a draft is a row of the head)
        out[e] = 0.0f;
        return;
    }
    if (type == 8) {
        const block_q8_0* b = (const block_q8_0*) table + (size_t) t * (n_embd / QK8_0) + e / QK8_0;
        out[e] = (float) b->qs[e % QK8_0] * __half2float(b->d);
        return;
    }
    // Q6_K: 256 values a block in two halves of 128, each four runs of 32 (ggml-quants.c's loop order)
    const block_q6_K* b = (const block_q6_K*) table + (size_t) t * (n_embd / QK_K) + e / QK_K;
    const int j = e % QK_K, h = j / 128, r = j % 128, quarter = r / 32, l = r % 32, is = l / 16;
    const uint8_t* ql = b->ql + 64 * h;
    const uint8_t* qh = b->qh + 32 * h;
    const int8_t* sc = b->scales + 8 * h;
    const int lo = quarter & 1 ? ql[l + 32] : ql[l];
    const int q = (quarter < 2 ? (lo & 0xF) : (lo >> 4)) | (((qh[l] >> (2 * quarter)) & 3) << 4);
    out[e] = __half2float(b->d) * (float) sc[is + 2 * quarter] * (float) (int8_t) (q - 32);
}

// cat = [rms(emb) * enorm, rms(h) * hnorm] as q8_1 (eh_proj's input); NV 4: n_embd <= 4096 (glm5-next), NV 8: up to
// kMaxEmbd (glm-dsa); one block of 1024, the same sums for n <= 4096 either way
template <int NV>
__global__ void __launch_bounds__(1024) mtp_in_kernel(const float* __restrict__ emb, const float* __restrict__ h,
                                                      const float* __restrict__ enorm, const float* __restrict__ hnorm,
                                                      float eps, int n, block_q8_1* __restrict__ catq) {
    __shared__ float sred[32];
    const int tid = threadIdx.x, lane = tid & 31;
    float a[NV], b[NV];
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int e = tid + 1024 * i;
        a[i] = e < n ? emb[e] : 0.0f;
        b[i] = e < n ? h[e] : 0.0f;
        sa += a[i] * a[i];
        sb += b[i] * b[i];
    }
    sa = block_sum(sa, sred);
    sb = block_sum(sb, sred);
    const float ia = rsqrtf(sa / (float) n + eps), ib = rsqrtf(sb / (float) n + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int e = tid + 1024 * i;
        if (e >= n) break;
        q8_1_store_warp(a[i] * ia * enorm[e], catq + e / 32, lane);
        q8_1_store_warp(b[i] * ib * hnorm[e], catq + (n + e) / 32, lane);
    }
}
// h += add (when given), then x = rms(h) * w and its q8_1; n_embd <= 1024 NV, one block of 1024
template<int NV>
__global__ void __launch_bounds__(1024) rms_q8_kernel(float* __restrict__ h, const float* __restrict__ add,
                                                      const float* __restrict__ w, float eps, int n,
                                                      float* __restrict__ x, block_q8_1* __restrict__ xq) {
    __shared__ float sred[32];
    const int tid = threadIdx.x, lane = tid & 31;
    float v[NV];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int e = tid + 1024 * i;
        float t = e < n ? h[e] : 0.0f;
        if (add != nullptr && e < n) {
            t += add[e];
            h[e] = t;
        }
        v[i] = t;
        ss += t * t;
    }
    ss = block_sum(ss, sred);
    const float inv = rsqrtf(ss / (float) n + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int e = tid + 1024 * i;
        if (e >= n) break;
        const float xv = v[i] * inv * w[e];
        x[e] = xv;
        q8_1_store_warp(xv, xq + e / 32, lane);
    }
}

// argmax_kernel's calls that found no finite value (argmax_nonfinite reads it; one word a device)
__device__ unsigned int g_argmax_nonfinite = 0;

// one block: float4 loads, four in flight per thread (the vocabulary is ~0.6 MB; scalar loads ran at ~10 GB/s)
__global__ void __launch_bounds__(1024) argmax_kernel(const float* __restrict__ x, int n, int* __restrict__ out,
                                                      const int* __restrict__ map, int map_from) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float best = -INFINITY;
    int bi = 0x7fffffff;
    const auto take = [&](float v, int i) {
        if (v > best || (v == best && i < bi)) {
            best = v;
            bi = i;
        }
    };
    const int B = (int) blockDim.x;
    int tail = 0;
    if ((((uintptr_t) x) & 15u) == 0) {
        const float4* x4 = (const float4*) x;
        const int n4 = n >> 2;
        int i = threadIdx.x;
        for (; i + 3 * B < n4; i += 4 * B) {
            float4 a[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) a[u] = x4[i + u * B];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int b = 4 * (i + u * B);
                take(a[u].x, b);
                take(a[u].y, b + 1);
                take(a[u].z, b + 2);
                take(a[u].w, b + 3);
            }
        }
        for (; i < n4; i += B) {
            const float4 a = x4[i];
            take(a.x, 4 * i);
            take(a.y, 4 * i + 1);
            take(a.z, 4 * i + 2);
            take(a.w, 4 * i + 3);
        }
        tail = 4 * n4;
    }
    for (int i = tail + threadIdx.x; i < n; i += B) take(x[i], i);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) { sv[w] = best; si[w] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i)
            if (sv[i] > best || (sv[i] == best && si[i] < bi)) { best = sv[i]; bi = si[i]; }
        if (bi >= n) {   // nothing finite (#860): a valid id instead of 0x7fffffff, and map[] is not read past its end
            atomicAdd(&g_argmax_nonfinite, 1u);
            *out = 0;
        } else {
            *out = map != nullptr && bi >= map_from ? map[bi - map_from] : bi;
        }
    }
}

int mv_type_ok(int t) {
    switch (t) {
        case kTypeF32: case kTypeBF16: case 12: case 13: case 14: case 8: case 16: case 18: case 19: case 23: case 10: case 11:
        case 17: case 22: case 21: case 29: case kTypeQ6_U8: return 1;
        case exl3::kTypeEXL3: return 1;   // forwarded to the EXL3 kernels (mv below)
        default: return ext_mv_type_ok(t);   // glm-dsa B10.7
    }
}

// a failed launch is STICKY: the forward that issued it reports an error (launch_errors) instead of computing on
std::atomic<int> g_launch_errors{0};
void launch_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glm_fast %s: %s\n", what, cudaGetErrorString(e));
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
    }
}
// a shape a kernel cannot take (B2.2): refused before the launch and counted like a failed launch, so the forward
// that asked for it fails instead of computing on stale buffers
void shape_refused(const char* what, int n) {
    std::fprintf(stderr, "glm_fast %s: shape %d unsupported (refused)\n", what, n);
    g_launch_errors.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

// Maya's list (v1.1.55): what the Flash setup and the DFlash2 drafter accept.  mv() itself serves the glm-dsa extra
// types too (mv_type_ok's default), which only glm-dsa binds (mv_supported_ext).
bool mv_supported(int type) { return mv_type_ok(type) != 0 && ext_mv_type_ok(type) == 0; }
bool mv_supported_ext(int type) { return mv_type_ok(type) != 0; }   // glm-dsa B10.7: + Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/F16
bool mv_dsa(const MvJob* jobs, int n, cudaStream_t s, int cfg) { return ext_mv_dsa(jobs, n, s, cfg); }   // glm-dsa L1-4

struct block_iq3s_exp4 {
    half d;
    uint16_t pad;
    uint8_t scales[4];
    uint8_t qs[128];
};
static_assert(sizeof(block_iq3s_exp4) == 136, "block_iq3s_exp4 must be 136 bytes");

struct __align__(16) block_q6_u8_288 {
    half d;
    uint16_t pad[7];
    int8_t scales[16];
    uint8_t qs[256];
};
static_assert(sizeof(block_q6_u8_288) == 288, "block_q6_u8_288 must be 288 bytes");

bool moe_supported(int type) {   // moe_gate_up's and moe_down's instantiations
    return type == 8 || type == 10 || type == 11 || type == 12 || type == 13 || type == 14 || type == 16 || type == 17 ||
           type == 18 || type == 19 || type == 21 || type == 22 || type == 23 || type == 29 || type == kTypeIQ3S_EXP4;
}

int launch_errors() { return g_launch_errors.load(std::memory_order_relaxed) + exl3::launch_errors(); }

size_t row_bytes(int type, int64_t n_in) {
    switch (type) {
        case kTypeF32: return (size_t) n_in * 4;
        case kTypeBF16: return (size_t) n_in * 2;
        case 12: return (size_t) (n_in / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n_in / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n_in / 256) * sizeof(block_q6_K);
        case 8: return (size_t) (n_in / 32) * sizeof(block_q8_0);
        case 16: return (size_t) (n_in / 256) * sizeof(block_iq2_xxs);
        case 18: return (size_t) (n_in / 256) * sizeof(block_iq3_xxs);
        case 19: return (size_t) (n_in / 256) * sizeof(block_iq1_s);
        case 23: return (size_t) (n_in / 256) * sizeof(block_iq4_xs);
        case 10: return (size_t) (n_in / 256) * sizeof(block_q2_K);
        case 11: return (size_t) (n_in / 256) * sizeof(block_q3_K);
        case 17: return (size_t) (n_in / 256) * sizeof(block_iq2_xs);
        case 22: return (size_t) (n_in / 256) * sizeof(block_iq2_s);
        case 21: return (size_t) (n_in / 256) * sizeof(block_iq3_s);
        case kTypeIQ3S_EXP4: return (size_t) (n_in / 256) * sizeof(block_iq3s_exp4);
        case kTypeQ6_U8: return (size_t) (n_in / 256) * sizeof(block_q6_u8_288);
        case 29: return (size_t) (n_in / 256) * sizeof(block_iq1_m);
        default: return ext_row_bytes(type, n_in);   // glm-dsa B10.7
    }
}

// ---------------------------------------------------------------- MAYA_GLM_R63_STAGE: the stage -> type -> bytes ledger
// R62 measured which (type, columns) the decode's GEMV jobs are, but mv() takes no stage name, so "which stage reads
// which type" was never answered - and R50 answered it wrongly (it put type 14's bytes on type 8's account).  This
// ledger closes that: every mv() / moe_gate_up() / moe_down() / moe_experts_multi() call records (type, columns,
// weight bytes) into the calling thread's open buffer, and stage_ledger_flush() - which the stage profiler's mark()
// calls with the name it is closing - moves that buffer under that stage name.  The stage names are therefore, by
// construction, the prof table's own names; no call site had to be renamed.
namespace {
struct LedgerKey {
    int type = 0, ncol = 0;
    bool operator<(const LedgerKey& o) const { return type != o.type ? type < o.type : ncol < o.ncol; }
};
struct LedgerVal {
    uint64_t jobs = 0;
    double bytes = 0;
    uint64_t passes = 0;           // the speculative passes this stage's launches appeared in
    int64_t n_in = 0, n_out = 0;   // the last job's shape (the arithmetic's check: row_bytes(type, n_in) * n_out)
};
using LedgerMap = std::map<LedgerKey, LedgerVal>;
// one thread's open buffer (the launches since the last mark) and the current token's per-stage sums, per DEVICE
thread_local std::map<int, LedgerMap> t_cur;
thread_local std::map<int, std::map<std::string, LedgerMap>> t_tok;
// each device's event chain (the prof's mechanism: the interval ending at a flush belongs to the stage it names)
struct LedgerEvents {
    std::vector<cudaEvent_t> ev;
    std::vector<const char*> ev_name;   // the stage each recorded event closes
    size_t n = 0;
};
thread_local std::map<int, LedgerEvents> t_ev;
thread_local std::map<int, std::map<std::string, double>> t_time;   // stage -> ms of this token
struct LedgerTotal {
    std::map<std::string, LedgerMap> stage;          // stage -> (type, ncol) -> jobs, bytes
    std::map<std::string, double> ms;                // stage -> this device's ms over the counted tokens
    uint64_t tokens = 0;
};
std::mutex g_led_mu;
std::map<int, LedgerTotal> g_led;   // device -> totals
// MAYA_GLM_R63_STAGE, the WINDOW path's own account (R78): decode's verify window enqueues its layers on the crew
// threads (glm_window.cu's win_pipe_part), and a thread's t_tok is only ever committed by that thread's own
// collect() - which the pipelined decode never calls (it runs win_pipe_begin/push/pick/settle, not window()'s
// collect()).  So every window stage's bytes were recorded and then dropped, and the device table above only ever
// described the token path's single-column passes.  This second ledger is per DEVICE and takes a part-thread's
// closed stages as they are enqueued: bytes need no stream sync, so the pipeline is untouched (the ms of these
// stages is read by the DFLASH profiler's own phases instead, never paired with these bytes here).
struct WindowLedger {
    std::map<std::string, LedgerMap> stage;   // stage -> (type, ncol) -> jobs, bytes
    uint64_t tokens = 0;                      // window tokens this device enqueued
};
std::map<int, WindowLedger> g_wled;           // device -> totals (guarded by g_led_mu)
// MAYA_GLM_R63_STAGE, the type side (R51): a stage's ms is ONE interval covering every type it read, so the stage
// table says how many bytes of a format went by but not how fast that format is.  This ledger times each GEMV
// LAUNCH instead: a device event right after the launch on the caller's stream, and one with no type at the start of
// every mv()/moe call, so the interval ending at an event is that one launch's own time and its bytes are the same
// launch's rows.  A launch that serves two types at once (the MoE gate/up's fused shared-expert down on the dispatch
// that fuses it, a dense batch of BF16 beside Q6_K) is one time for two formats: counted as "mixed", never divided.
// The ring, not a per-token sum: decode's current enqueue path never reaches the profiler's collect(), so nothing is
// committed per token - the oldest event's interval is read when its slot comes round again (a few tokens later, by
// which time the stream has certainly passed it) and the rest at the report.
constexpr size_t kTypeRing = 4096;
struct LedgerLaunch {
    int type = 0;      // 0: a start marker (the interval ending here is no launch's); else a type (mixed: the 1st)
    int mixed = 0;     // 1: two types at once (type/bytes and type2/bytes2); 2: several, bytes only
    int type2 = 0;
    double bytes = 0, bytes2 = 0;
};
struct TypeTotal {
    double ms = 0, bytes = 0;   // this type's own launches
    double fused = 0;           // its bytes inside a launch that also served another type (no time of their own)
    uint64_t launches = 0;
};
struct TypeRing {
    cudaEvent_t ev[kTypeRing] = {};
    LedgerLaunch what[kTypeRing];
    size_t head = 0;                       // events recorded since the decode started
    std::map<int, TypeTotal> ty;
    TypeTotal mix;
};
std::mutex g_tr_mu;
std::map<int, TypeRing> g_tr;              // device -> its ring and totals (guarded by g_tr_mu)
}  // namespace

bool stage_ledger_on() {
    static const bool on = getenv("MAYA_GLM_R63_STAGE") != nullptr;
    return on;
}

namespace {
// credit the interval [ev[a], ev[b]] to the launch recorded at b
void ledger_read(TypeRing& R, size_t a, size_t b) {
    const LedgerLaunch& w = R.what[b];
    if (w.type == 0 && w.mixed == 0) return;   // a start marker: what ran before it is no launch's
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, R.ev[a], R.ev[b]) != cudaSuccess) {
        cudaGetLastError();   // (the event is not complete yet: one interval lost, not the run)
        return;
    }
    if (w.mixed != 0) {
        R.mix.ms += (double) ms;
        R.mix.bytes += w.bytes + w.bytes2;
        ++R.mix.launches;
        if (w.type > 0) R.ty[w.type].fused += w.bytes;
        if (w.type2 > 0) R.ty[w.type2].fused += w.bytes2;
    } else {
        TypeTotal& v = R.ty[w.type];
        v.ms += (double) ms;
        v.bytes += w.bytes;
        ++v.launches;
    }
}

void ledger_ev(int dev, cudaStream_t s, const LedgerLaunch& w) {
    std::lock_guard<std::mutex> lk(g_tr_mu);
    TypeRing& R = g_tr[dev];
    const size_t i = R.head % kTypeRing;
    // this slot is about to be overwritten: the interval that started in it ended at the next slot's event (kTypeRing
    // events back, tens of milliseconds of stream work - it has long completed)
    if (R.head >= kTypeRing) ledger_read(R, i, (i + 1) % kTypeRing);
    if (R.ev[i] == nullptr) cudaEventCreate(&R.ev[i]);
    cudaEventRecord(R.ev[i], s);
    R.what[i] = w;
    ++R.head;
}
}  // namespace

void stage_ledger_tbegin(cudaStream_t s) {
    if (!stage_ledger_on()) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    ledger_ev(dev, s, LedgerLaunch{});
}

void stage_ledger_tev(cudaStream_t s, int type, double bytes) {
    if (!stage_ledger_on() || type == 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    LedgerLaunch w;
    w.type = type;
    w.bytes = bytes;
    ledger_ev(dev, s, w);
}

// one launch, two types (t2 > 0: both named and counted; t2 == 0: several types, bytes only)
void stage_ledger_tevm(cudaStream_t s, int t1, double b1, int t2, double b2) {
    if (!stage_ledger_on()) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    LedgerLaunch w;
    w.type = t1 > 0 ? t1 : 0;
    w.mixed = t2 > 0 ? 1 : 2;
    w.type2 = t2;
    w.bytes = b1;
    w.bytes2 = b2;
    ledger_ev(dev, s, w);
}

// a set of MvJob's launched in one go (skip: the ones already counted): one type -> its own time, more -> mixed
void stage_ledger_tjobs(cudaStream_t s, const MvJob* jobs, int n, const bool* skip) {
    if (!stage_ledger_on()) return;
    int t1 = 0, t2 = 0, nth = 0;
    double b1 = 0.0, b2 = 0.0, all = 0.0;
    for (int i = 0; i < n; ++i) {
        if (skip != nullptr && skip[i]) continue;
        const double by = (double) row_bytes(jobs[i].type, jobs[i].n_in) * (double) jobs[i].n_out;
        if (by == 0.0) continue;
        all += by;
        if (t1 == 0) {
            t1 = jobs[i].type;
            b1 = by;
        } else if (jobs[i].type == t1) {
            b1 += by;
        } else {
            t2 = jobs[i].type;
            b2 += by;
            ++nth;
        }
    }
    if (all == 0.0) return;
    if (t2 != 0 && nth == 1) stage_ledger_tevm(s, t1, b1, t2, b2);
    else if (t2 != 0) stage_ledger_tevm(s, 0, all, 0, 0.0);
    else stage_ledger_tev(s, t1, all);
}

void stage_ledger_treset_all() {
    if (!stage_ledger_on()) return;
    std::lock_guard<std::mutex> lk(g_tr_mu);
    for (auto& kv : g_tr) {
        kv.second.head = 0;
        kv.second.ty.clear();
        kv.second.mix = TypeTotal{};
    }
}

void stage_ledger_tget(int device,
                       void (*cb)(void* ctx, int type, double ms, double bytes, double fused, uint64_t launches),
                       void* ctx) {
    if (!stage_ledger_on()) return;
    std::lock_guard<std::mutex> lk(g_tr_mu);
    auto it = g_tr.find(device);
    if (it == g_tr.end()) return;
    TypeRing& R = it->second;
    // the intervals the ring has not come round to yet: read now, after the run's last stream sync
    const size_t first = R.head >= kTypeRing ? R.head - kTypeRing : 0;
    for (size_t k = first; k + 1 < R.head; ++k) ledger_read(R, k % kTypeRing, (k + 1) % kTypeRing);
    for (const auto& kv : R.ty) cb(ctx, kv.first, kv.second.ms, kv.second.bytes, kv.second.fused, kv.second.launches);
    if (R.mix.launches > 0) cb(ctx, -1, R.mix.ms, R.mix.bytes, 0.0, R.mix.launches);
}

void stage_ledger_note(int type, int ncol, int64_t n_in, int64_t n_out, uint64_t jobs) {
    if (!stage_ledger_on() || jobs == 0 || n_out <= 0) return;
    const size_t rb = row_bytes(type, n_in);
    if (rb == 0) return;
    int dev = 0;   // the device the caller set: a split's parts are enqueued from one thread, one device at a time
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    LedgerVal& v = t_cur[dev][LedgerKey{type, ncol}];
    v.jobs += jobs;
    // the weight rows: n_out rows of them, `jobs` times over (an mv() call is one job; a MoE launch is one a routed
    // expert), each row read once whatever the column count
    v.bytes += (double) rb * (double) n_out * (double) jobs;
    v.n_in = n_in;
    v.n_out = n_out;
}

void stage_ledger_flush(int device, cudaStream_t s, const char* name) {
    if (!stage_ledger_on()) return;
    // mark this stage's end: the event is recorded now, its interval summed in commit() after the stream's sync
    {
        LedgerEvents& E = t_ev[device];
        if (E.n >= E.ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            E.ev.push_back(e);
            E.ev_name.push_back(nullptr);
        }
        cudaEventRecord(E.ev[E.n], s);
        E.ev_name[E.n] = name;
        ++E.n;
    }
    auto it = t_cur.find(device);
    if (it == t_cur.end() || it->second.empty()) return;
    LedgerMap& dst = t_tok[device][name != nullptr ? name : "unattributed"];
    for (const auto& kv : it->second) {
        LedgerVal& d = dst[kv.first];
        d.jobs += kv.second.jobs;
        d.bytes += kv.second.bytes;
        d.passes += 1;   // this stage had launches in one more pass
        d.n_in = kv.second.n_in;
        d.n_out = kv.second.n_out;
    }
    t_cur.erase(it);
}

void stage_ledger_discard() {
    t_cur.clear();
    // ... and the sums the skipped token's marks already flushed: without this they stay in t_tok and are committed
    // with the first counted token, so N skipped tokens' bytes land over 1 token's divisor (and the GB/s that comes
    // out of it is not a bandwidth - it is the divisor)
    for (auto& kv : t_tok) kv.second.clear();
    t_tok.clear();
    for (auto& kv : t_ev) kv.second.n = 0;   // no interval is attributed across a skipped token
    for (auto& kv : t_time) kv.second.clear();
}

void stage_ledger_commit(int device, cudaStream_t s, bool keep) {
    if (!stage_ledger_on()) return;
    // the last stage's mark() has already flushed (t_cur is empty here): only launches after it would be left, and
    // those are given their own interval so nothing is silently dropped from either the bytes or the time
    if (t_cur.count(device) && !t_cur[device].empty()) stage_ledger_flush(device, s, "unattributed");
    auto it = t_tok.find(device);
    std::lock_guard<std::mutex> lk(g_led_mu);
    LedgerTotal& T = g_led[device];
    if (keep && it != t_tok.end()) {
        for (const auto& kv : it->second) {
            LedgerMap& d = T.stage[kv.first];
            for (const auto& e : kv.second) {
                LedgerVal& v = d[e.first];
                v.jobs += e.second.jobs;
                v.bytes += e.second.bytes;
                v.passes += e.second.passes;
                v.n_in = e.second.n_in;
                v.n_out = e.second.n_out;
            }
        }
        ++T.tokens;
    }
    // the same arithmetic the prof table does: interval i-1 -> i belongs to the stage event i closes.  Read HERE,
    // after collect()'s stream sync, so the events have completed and the times are real.
    auto& ev = t_ev[device];
    auto& tms = t_time[device];
    if (keep) {
        for (size_t i = 1; i < ev.n; ++i) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, ev.ev[i - 1], ev.ev[i]) == cudaSuccess)
                tms[ev.ev_name[i] != nullptr ? ev.ev_name[i] : "unattributed"] += (double) ms;
        }
        for (const auto& kv : tms) T.ms[kv.first] += kv.second;
    }
    tms.clear();
    // the next token starts a fresh chain: its first stage has no previous event to measure from (the interval that
    // would span the token boundary carries the boundary's own work - the hop copies, the sampler - not a GEMV stage)
    ev.n = 0;
    if (it != t_tok.end()) t_tok.erase(it);
}

void stage_ledger_get(int device,
                      void (*cb)(void* ctx, const char* stage, int type, int ncol, uint64_t jobs, double bytes,
                                 uint64_t passes, int64_t n_in, int64_t n_out, double ms),
                      void* ctx, uint64_t* tokens) {
    if (!stage_ledger_on()) return;
    std::lock_guard<std::mutex> lk(g_led_mu);
    auto it = g_led.find(device);
    if (it == g_led.end()) {
        if (tokens != nullptr) *tokens = 0;
        return;
    }
    if (tokens != nullptr) *tokens = it->second.tokens;
    for (const auto& st : it->second.stage)
        for (const auto& e : st.second)
            cb(ctx, st.first.c_str(), e.first.type, e.first.ncol, e.second.jobs, e.second.bytes, e.second.passes,
               e.second.n_in, e.second.n_out, it->second.ms.count(st.first) ? it->second.ms.at(st.first) : 0.0);
}

void stage_ledger_wcommit(int device, int ntokens) {
    if (!stage_ledger_on()) return;
    std::lock_guard<std::mutex> lk(g_led_mu);
    WindowLedger& W = g_wled[device];
    auto it = t_tok.find(device);
    if (it != t_tok.end()) {
        for (const auto& kv : it->second)
            for (const auto& e : kv.second) {
                LedgerVal& v = W.stage[kv.first][e.first];
                v.jobs += e.second.jobs;
                v.bytes += e.second.bytes;
                v.passes += e.second.passes;
                v.n_in = e.second.n_in;
                v.n_out = e.second.n_out;
            }
        t_tok.erase(it);
    }
    if (t_cur.count(device) && !t_cur[device].empty()) {
        // the launches after the last mark of this token: given their own row, nothing is silently dropped
        auto& cur = t_cur[device];
        LedgerMap& dst = W.stage["win:unmarked"];
        for (const auto& kv : cur) {
            LedgerVal& d = dst[kv.first];
            d.jobs += kv.second.jobs;
            d.bytes += kv.second.bytes;
            d.passes += 1;
            d.n_in = kv.second.n_in;
            d.n_out = kv.second.n_out;
        }
        t_cur.erase(device);
    }
    t_ev[device].n = 0;   // (no interval of a window stage is paired with these bytes: see the note above)
    t_time[device].clear();
    W.tokens += (uint64_t) std::max(1, ntokens);
}

void stage_ledger_wget(int device,
                       void (*cb)(void* ctx, const char* stage, int type, int ncol, uint64_t jobs, double bytes,
                                  uint64_t passes, int64_t n_in, int64_t n_out),
                       void* ctx, uint64_t* tokens) {
    if (!stage_ledger_on()) return;
    std::lock_guard<std::mutex> lk(g_led_mu);
    auto it = g_wled.find(device);
    if (it == g_wled.end()) {
        if (tokens != nullptr) *tokens = 0;
        return;
    }
    if (tokens != nullptr) *tokens = it->second.tokens;
    for (const auto& st : it->second.stage)
        for (const auto& e : st.second)
            cb(ctx, st.first.c_str(), e.first.type, e.first.ncol, e.second.jobs, e.second.bytes, e.second.passes,
               e.second.n_in, e.second.n_out);
}

namespace {
// the ledger's note for one mv()'s jobs (each reads its weight rows once, whatever its column count)
inline void note_jobs(const MvJob* jobs, int n) {
    if (!stage_ledger_on()) return;
    for (int i = 0; i < n; ++i) stage_ledger_note(jobs[i].type, jobs[i].ncol, jobs[i].n_in, jobs[i].n_out, 1);
}
}  // namespace

#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
namespace {
// The RDNA3 GEMV's shape: R rows per wave, U super-blocks in flight, WPB waves per block, the Q6_K activations in LDS
// or not.  The bench sets it (hip_expert_bench::mv_config); r == 0 is the original kernels, r < 0 the default: one row
// per wave, two super-blocks in flight, 8 waves - the one shape never slower than the originals at any decode shape
// on a Radeon 8065S (glm_mv_bench --sweep: -4..-17% per batch, the head even).  More rows per wave (the activation
// shared) or U = 4 ran slower: the extra VGPRs cost occupancy, and the latency is hidden by waves, not by registers.
// LDS (lds < 0: auto) only where it measured a win: one row (mv) with K <= 4096 - the small batches (the DSA
// projections 52.5 -> 46.1 us, the router + shared expert 82.2 -> 77.7); K = 12288 / 16384 ran slower with it (the
// 24-48 KB of LDS per block cost occupancy).
std::atomic<int> g_mv_r{-1}, g_mv_u{2}, g_mv_wpb{8}, g_mv_lds{-1};
// the most activations the RDNA kernels take at once (mv_rdna_launch<1..8>); more go to the other kernels
constexpr int kMaxRdnaNt = 8;
// The device the launch runs on: by default the RDNA 3.5 APUs (gfx115x - measured on a Radeon 8065S), whose LPDDR5X
// latency the in-flight loads hide; MAYA_GLM_MV_RDNA=1 on any gfx11 (an RX 7900's GDDR6: not measured yet),
// MAYA_GLM_MV_RDNA=0 keeps mv_kernel_t and the generic kernel (A/B)
// Which dense GEMV kernels a device's decode runs, once per device: the engine's own record that MAYA_GLM_MV_RDNA reached
// the dispatch - or did not
void note_mv(int device, bool on) {
    static std::atomic<unsigned> seen{0};
    if (device < 0 || device >= 32) return;
    const unsigned bit = 1u << device;
    if (seen.fetch_or(bit) & bit) return;
    std::fprintf(stderr, "glm mv: CUDA%d dense GEMVs on the %s\n", device, on ? "RDNA3 kernel" : "original kernels");
}
bool mv_rdna_device() {
    static const int mode = [] {   // -1: default (gfx115x + gfx120x), 0: off, 1: every gfx11/gfx12
        const char* v = std::getenv("MAYA_GLM_MV_RDNA");
        return v == nullptr ? -1 : v[0] == '0' ? 0 : 1;
    }();
    if (mode == 0 || g_mv_r.load(std::memory_order_relaxed) == 0) return false;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local bool on = false;
    if (cached_device != device) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) return false;
#if defined(STRATA_USE_MUSA)
        // MUSA: there is no gfx architecture string to match (the compat layer maps gcnArchName onto the card's
        // name), so the ARC that used to say "these kernels fit this card" cannot answer here.  These kernels are
        // the in-flight-load ones: many independent 16 B weight reads per lane, which is what a bandwidth-bound
        // single-token decode on this part needs.  MAYA_GLM_MV_RDNA decides (unset/1: on - measured below).
        on = mode >= 0;
        if (mode < 0) {
            const char* d = std::getenv("MAYA_GLM_MV_MUSA");
            on = d == nullptr || d[0] != '0';   // (default on; MAYA_GLM_MV_MUSA=0 keeps the original kernels)
        }
#else
        on = std::strncmp(prop.gcnArchName, mode > 0 ? "gfx11" : "gfx115", mode > 0 ? 5 : 6) == 0 ||
             std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
#endif
        cached_device = device;
        note_mv(device, on);
    }
    return on;
}

#ifdef STRATA_USE_MUSA
__global__ void q6k_to_u8_288_kernel(const block_q6_K* __restrict__ src, block_q6_u8_288* __restrict__ dst,
                                     int64_t nblocks) {
    const int64_t bi = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (bi >= nblocks) return;
    const int l = threadIdx.x & 31;
    const block_q6_K* s = src + bi;
    block_q6_u8_288* o = dst + bi;
    if (l == 0) o->d = s->d;
    if (l < 16) o->scales[l] = s->scales[l];
#pragma unroll
    for (int half_i = 0; half_i < 2; ++half_i) {
        const uint8_t* ql = s->ql + 64 * half_i;
        const uint8_t* qh = s->qh + 32 * half_i;
        uint8_t* out = o->qs + 128 * half_i;
        const uint8_t ql0 = ql[l], ql1 = ql[l + 32], qhv = qh[l];
        out[l +  0] = (ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4);
        out[l + 32] = (ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4);
        out[l + 64] = (ql0 >> 4)    | (((qhv >> 4) & 3u) << 4);
        out[l + 96] = (ql1 >> 4)    | (((qhv >> 6) & 3u) << 4);
    }
}

template<int WPB>
__global__ void __launch_bounds__(WPB * 32) mv_q6u8_kernel(const STRATA_GRID_CONSTANT MvBatch b, int nt,
                                                           const uint8_t* __restrict__ gbase) {
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int row = (bid - blk0) * WPB + wave;
    if (J.type == kTypeQ6_U8) {
        extern __shared__ uint8_t q6u8_smem[];
        const int nq8 = J.n_in >> 5;
        const int ng = J.n_in >> 4;
        const int nb = J.n_in >> 8;
        unsigned* s_wu = (unsigned*) q6u8_smem;
        int* s_sw16 = (int*) (s_wu + ng * 4);
        float* s_xd = (float*) (s_sw16 + ng);
        const block_q6_u8_288* __restrict__ wrow =
            (const block_q6_u8_288*) (gbase + (size_t) J.w) + (size_t) row * nb;
        const float bias = (row < J.n_out && J.bias) ? J.bias[row] : 0.0f;
        for (int t = 0; t < nt; ++t) {
            const block_q8_1* xq = (const block_q8_1*) J.xq + (size_t) t * nq8;
            for (int i = tid; i < nq8; i += WPB * 32) {
                const block_q8_1* xb = xq + i;
                const int* q = (const int*) xb->qs;
                unsigned sw0 = 0u, sw1 = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned w0 = (unsigned) q[j] ^ 0x80808080u;
                    unsigned w1 = (unsigned) q[j + 4] ^ 0x80808080u;
                    s_wu[(2 * i + 0) * 4 + j] = w0;
                    s_wu[(2 * i + 1) * 4 + j] = w1;
                    sw0 = __dp4a(w0, 0x01010101u, sw0);
                    sw1 = __dp4a(w1, 0x01010101u, sw1);
                }
                s_sw16[2 * i + 0] = 32 * (int) sw0 - 65536;
                s_sw16[2 * i + 1] = 32 * (int) sw1 - 65536;
                s_xd[i] = __low2float(xb->ds);
            }
            __syncthreads();
            if (row < J.n_out) {
                float acc = 0.0f;
                for (int gg = lane; gg < ng; gg += 32) {
                    const int bi = gg >> 4, g = gg & 15;
                    const block_q6_u8_288* blk = wrow + bi;
                    const uint4 qw = *(const uint4*) (blk->qs + 16 * g);
                    const unsigned* wu = s_wu + gg * 4;
                    unsigned dot = __dp4a(qw.x, wu[0], 0u);
                    dot = __dp4a(qw.y, wu[1], dot);
                    dot = __dp4a(qw.z, wu[2], dot);
                    dot = __dp4a(qw.w, wu[3], dot);
                    const unsigned sq = __dp4a(qw.x + qw.y + qw.z + qw.w, 0x01010101u, 0u);
                    const int sumi = ((int) dot - ((int) sq << 7) - s_sw16[gg]) * (int) blk->scales[g];
                    acc += __half2float(blk->d) * s_xd[gg >> 1] * sumi;
                }
                float sv = warp_sum(acc);
                if (lane == 0) J.y[(size_t) t * J.n_out + row] = mv_out(J.alpha, sv, bias);
            }
            if (nt > 1) __syncthreads();
        }
    } else {   // kTypeBF16
        if (row >= J.n_out) return;
        const uint16_t* __restrict__ wrow = (const uint16_t*) (gbase + (size_t) J.w) + (size_t) row * J.n_in;
        const float bias = J.bias ? J.bias[row] : 0.0f;
        for (int t = 0; t < nt; ++t) {
            float s1[1];
            bf16_rows_rdna<1, 4>(wrow, J.xf + (size_t) t * J.n_in, J.n_in, lane, s1);
            if (lane == 0) J.y[(size_t) t * J.n_out + row] = mv_out(J.alpha, s1[0], bias);
        }
    }
}
#endif

template<int R, int NT, int U, int WPB, bool XL>
void mv_rdna_launch_x(const MvBatch& b, int blocks, int lds, bool q6m, cudaStream_t s) {
    if (q6m) mv_rdna_kernel<R, NT, U, WPB, XL, true><<<blocks, WPB * 32, lds, s>>>(b);
    else mv_rdna_kernel<R, NT, U, WPB, XL, false><<<blocks, WPB * 32, lds, s>>>(b);
}
template<int NT, int R, int U>
void mv_rdna_launch_w(const MvBatch& b, int blocks, int wpb, int lds, bool q6m, cudaStream_t s) {
    if (lds > 0) {
        if (wpb == 4) mv_rdna_launch_x<R, NT, U, 4, true>(b, blocks, lds, q6m, s);
        else mv_rdna_launch_x<R, NT, U, 8, true>(b, blocks, lds, q6m, s);
    } else {
        if (wpb == 4) mv_rdna_launch_x<R, NT, U, 4, false>(b, blocks, 0, q6m, s);
        else mv_rdna_launch_x<R, NT, U, 8, false>(b, blocks, 0, q6m, s);
    }
}
template<int NT>
void mv_rdna_launch(const MvBatch& b, int blocks, int r, int u, int wpb, int lds, bool q6m, cudaStream_t s) {
    if constexpr (NT == 1) {
        switch (r * 10 + u) {
            case 11: mv_rdna_launch_w<NT, 1, 1>(b, blocks, wpb, lds, q6m, s); break;
            case 12: mv_rdna_launch_w<NT, 1, 2>(b, blocks, wpb, lds, q6m, s); break;
            case 14: mv_rdna_launch_w<NT, 1, 4>(b, blocks, wpb, lds, q6m, s); break;
            case 21: mv_rdna_launch_w<NT, 2, 1>(b, blocks, wpb, lds, q6m, s); break;
            case 22: mv_rdna_launch_w<NT, 2, 2>(b, blocks, wpb, lds, q6m, s); break;
            case 24: mv_rdna_launch_w<NT, 2, 4>(b, blocks, wpb, lds, q6m, s); break;
            case 41: mv_rdna_launch_w<NT, 4, 1>(b, blocks, wpb, lds, q6m, s); break;
            case 42: mv_rdna_launch_w<NT, 4, 2>(b, blocks, wpb, lds, q6m, s); break;
            default: mv_rdna_launch_w<NT, 4, 4>(b, blocks, wpb, lds, q6m, s); break;
        }
    } else {
        switch (r * 10 + u) {
            case 11: mv_rdna_launch_w<NT, 1, 1>(b, blocks, wpb, lds, q6m, s); break;
            case 12: mv_rdna_launch_w<NT, 1, 2>(b, blocks, wpb, lds, q6m, s); break;
            case 21: mv_rdna_launch_w<NT, 2, 1>(b, blocks, wpb, lds, q6m, s); break;
            default: mv_rdna_launch_w<NT, 1, 4>(b, blocks, wpb, lds, q6m, s); break;
        }
    }
}
// The batch's Q6_K and BF16 jobs in one launch (BF16 first); marks them done.  False: not this device, or more than
// kMaxRdnaNt activations (its kernels take 8 at most - the rest go to the other kernels).
bool mv_rdna(const MvJob* jobs, int n, int nt, bool* done, cudaStream_t s) {
    if (nt > kMaxRdnaNt || !mv_rdna_device()) return false;
    // MAYA_GLM_MV_SHAPE=r,u,wpb,lds: this device's dense-GEMV shape, mv_config by environment (the default shape was
    // measured on a Radeon 8065S APU - LPDDR5X, where in-flight loads hide the latency; on this part the same
    // in-flight depth measured monotonically worse for the expert kernels, research/r18/u19)
    static const int env_shape = [] {
        const char* v = std::getenv("MAYA_GLM_MV_SHAPE");
        if (v == nullptr) return 0;
        int a[4] = {0, 0, 0, 0};
        const int got = std::sscanf(v, "%d,%d,%d,%d", &a[0], &a[1], &a[2], &a[3]);
        if (got >= 1) g_mv_r.store(a[0]);
        if (got >= 2) g_mv_u.store(a[1]);
        if (got >= 3) g_mv_wpb.store(a[2]);
        if (got >= 4) g_mv_lds.store(a[3]);
        return got;
    }();
    (void) env_shape;
    int r = g_mv_r.load(std::memory_order_relaxed), u = g_mv_u.load(std::memory_order_relaxed);
    const int wpb = g_mv_wpb.load(std::memory_order_relaxed) == 4 ? 4 : 8;
    // (r < 0: the measured shape below.  The APU's was R=1 row a wave with U=2 super-blocks in flight; on this part
    // U=1 with R=2 measured 1.053x end to end - decode 18.38 -> 19.35 tok/s, three paired runs, and it is the
    // direction research/r18/u19 found for the expert kernels (in-flight depth monotonically worse).  The family it
    // moves: kda_proj_mv 1.147x, kda_out_mv 1.179x, dsa_out_mv 1.154x, router_shexp_mv 1.062x.)
    if (r < 0) { r = 2; u = 1; }
    if (nt > 1 && r > 2) r = 2;
#ifdef STRATA_USE_MUSA
    {
        bool has_q6u8 = false;
        for (int i = 0; i < n; ++i)
            if (jobs[i].type == kTypeQ6_U8) has_q6u8 = true;
        if (has_q6u8) {
            constexpr int U8_WPB = 16;
            MvBatch bu{};
            int uacc = 0, um = 0, umax_in = 0;
            for (const int T : {kTypeBF16, kTypeQ6_U8})
                for (int i = 0; i < n; ++i)
                    if (!done[i] && jobs[i].type == T) {
                        bu.j[um] = jobs[i];
                        uacc += (jobs[i].n_out + U8_WPB - 1) / U8_WPB;
                        bu.blk_end[um++] = uacc;
                        done[i] = true;
                        if (T == kTypeQ6_U8) umax_in = std::max(umax_in, jobs[i].n_in);
                    }
            if (um > 0) {
                bu.n = um;
                const int smem = (umax_in / 16) * 20 + (umax_in / 32) * 4;
                mv_q6u8_kernel<U8_WPB><<<uacc, U8_WPB * 32, smem, s>>>(bu, nt, nullptr);
                launch_check("mv_q6u8");
            }
        }
    }
#endif
    MvBatch b{};
    int acc = 0, m = 0, max_in = 0;
    for (const int T : {kTypeBF16, 14})
        for (int i = 0; i < n; ++i)
            if (!done[i] && jobs[i].type == T) {
                b.j[m] = jobs[i];
                acc += (jobs[i].n_out + (T == 14 ? wpb * r : wpb) - 1) / (T == 14 ? wpb * r : wpb);
                b.blk_end[m++] = acc;
                done[i] = true;
                if (T == 14) max_in = std::max(max_in, jobs[i].n_in);
            }
    if (m == 0) return true;
    b.n = m;
    const int lds_mode = g_mv_lds.load(std::memory_order_relaxed);
    // (R61) nt > 1 included: the verify window's Q6_K jobs stage their activations too.  S6 of R61's shape
    // sweep measured the staging worth 3.5% at nt = 1 (LDS off: 45.80 ms/21.83 against 44.22/22.61), and the
    // window is the serial chain (R56), yet it was the one path still served from global memory.
    const bool use_lds = lds_mode > 0 || (lds_mode < 0 && max_in <= 4096);
    int lds = use_lds ? nt * (max_in / 32) * (int) sizeof(block_q8_1) : 0;
    if (lds > 48 * 1024) lds = 0;
    // MAYA_GLM_Q6_MERGED=1: q6_wload reads each Q6_K field as one 32-bit word (R3's get_int_b2_merged, the helper
    // dw<21> already uses for IQ3_S) instead of get_int_b2's two 16-bit loads.  Same integer by construction on a
    // little-endian machine, so the outputs are bit identical; the isolated Q6_K GEMV read +5 to +9%
    // (R_STEP1_REPORT.md 5).  Off by default: the get_int_b2 path runs, statement for statement.
    static const bool q6_merged = [] {
        const char* v = std::getenv("MAYA_GLM_Q6_MERGED");
        return v != nullptr && v[0] != 0 && std::atoi(v) != 0;
    }();
    if (q6_merged) {
        static const bool said = [] {
            std::fprintf(stderr, "glm mv: Q6_K one 32-bit word a field (MAYA_GLM_Q6_MERGED) - said once\n");
            return true;
        }();
        (void) said;
    }
    switch (nt) {
        case 1: mv_rdna_launch<1>(b, acc, r, u, wpb, lds, q6_merged, s); break;
        case 2: mv_rdna_launch<2>(b, acc, r, u, wpb, lds, q6_merged, s); break;
        case 3: mv_rdna_launch<3>(b, acc, r, u, wpb, lds, q6_merged, s); break;
        case 4: mv_rdna_launch<4>(b, acc, r, u, wpb, lds, q6_merged, s); break;
        case 5: mv_rdna_launch<5>(b, acc, r, u, wpb, lds, q6_merged, s); break;
        case 6: mv_rdna_launch<6>(b, acc, r, u, wpb, lds, q6_merged, s); break;
        case 7: mv_rdna_launch<7>(b, acc, r, u, wpb, lds, q6_merged, s); break;
        default: mv_rdna_launch<8>(b, acc, r, u, wpb, lds, q6_merged, s); break;
    }
    return true;
}
}  // namespace
namespace hip_expert_bench {
void mv_config(int r, int u, int wpb, int lds) {
    g_mv_r.store(r);
    g_mv_u.store(u);
    g_mv_wpb.store(wpb);
    g_mv_lds.store(lds);
}
}  // namespace hip_expert_bench
#endif

// A batch's EXL3 jobs (w: an exl3::Mat) through exl3::mv, marked done, in launches of up to exl3::kMaxMvJobs - nt > 0:
// nt activations one after another (mv_nt's layout), else each job's ncol at its strides; a job's activations (a
// verify window's tokens) stay one EXL3 job of up to exl3::kMaxMvCols, its weights decoded once for several of them
static bool exl3_jobs(const MvJob* jobs, int n, int nt, bool* done, cudaStream_t s) {
    exl3::MvJob xj[exl3::kMaxMvJobs];
    int nx = 0;
    for (int i = 0; i < n; ++i) {
        const MvJob& j = jobs[i];
        if (j.type != exl3::kTypeEXL3) continue;
        const int ncol = nt > 0 ? nt : j.ncol;
        const int64_t xq_cs = nt > 0 ? (int64_t) (j.n_in / 32) * (int64_t) sizeof(block_q8_1) : j.xq_cstride;
        const int64_t xf_cs = nt > 0 ? j.n_in : j.xf_cstride;
        const int64_t y_cs = nt > 0 ? j.n_out : j.y_cstride;
        for (int c = 0; c < ncol; c += exl3::kMaxMvCols) {
            exl3::MvJob& x = xj[nx++];
            x.m = (const exl3::Mat*) j.w;
            x.xf = j.xf != nullptr ? j.xf + c * xf_cs : nullptr;
            x.xq = j.xq != nullptr ? (const void*) ((const uint8_t*) j.xq + c * xq_cs) : nullptr;
            x.y = j.y + c * y_cs;
            x.bias = j.bias;
            x.alpha = j.alpha;
            x.ncol = std::min(exl3::kMaxMvCols, ncol - c);
            x.xf_cs = (size_t) xf_cs;
            x.xq_cs = (size_t) xq_cs;
            x.y_cs = (size_t) y_cs;
            if (nx == exl3::kMaxMvJobs) {
                if (!exl3::mv(xj, nx, s)) return false;
                nx = 0;
            }
        }
        done[i] = true;
    }
    return nx == 0 || exl3::mv(xj, nx, s);
}

// A job without the activations its weight type reads - F32 / BF16 the floats (xf), the quantized types the q8_1
// (xq), EXL3 either - is refused: its kernel would read from address 0 (issue #173: a BF16 DFlash2 drafter's GEMVs
// carried no xf, and its first draft faulted the device for good)
static bool mv_inputs_ok(const MvJob* jobs, int n, const char* who) {
    for (int i = 0; i < n; ++i) {
        const MvJob& j = jobs[i];
        const bool fl = j.type == kTypeF32 || j.type == kTypeBF16;
        if (j.type == exl3::kTypeEXL3 ? j.xf != nullptr || j.xq != nullptr : fl ? j.xf != nullptr : j.xq != nullptr)
            continue;
        std::fprintf(stderr, "glm_fast %s: a type %d job without its %s activations\n", who, j.type,
                     fl ? "float" : "q8_1");
        return false;
    }
    return true;
}

bool mv(const MvJob* jobs, int n, cudaStream_t s) {
    if (n <= 0 || n > kMaxMvJobs) return false;
    note_jobs(jobs, n);
    stage_ledger_tbegin(s);
    for (int i = 0; i < n; ++i)
        if (jobs[i].ncol < 1 || jobs[i].ncol > kMaxMvCols) {
            std::fprintf(stderr, "glm_fast mv: %d columns (1..%d)\n", jobs[i].ncol, kMaxMvCols);
            return false;
        }
    for (int i = 0; i < n; ++i)
        if (!mv_type_ok(jobs[i].type)) {
            std::fprintf(stderr, "glm_fast mv: type %d unsupported\n", jobs[i].type);
            return false;
        }
    if (!mv_inputs_ok(jobs, n, "mv")) return false;
    if (!ext_mv_shape_ok(jobs, n, 1)) return false;   // glm-dsa B10.7: the new types take one column only
    // the jobs of the common dense types go to a kernel compiled for their type (one launch per type present), the
    // rest to the generic one; the jobs are independent, so their order does not matter
    static const bool typed = getenv("MAYA_GLM_MV_GENERIC") == nullptr;
    constexpr int kTyped[] = {14, 8, 12, 13};
    bool done[kMaxMvJobs] = {};
    bool led_done[kMaxMvJobs] = {};   // R51: the jobs a launch event already covers
    ext_mv(jobs, n, done, s);   // glm-dsa B10.6/B10.7: the jobs glmd_mv_ext.cuh serves
    // EXL3 weights (w: an exl3::Mat): their own kernels, F32 input when the job has it, else the q8_1 - a job of
    // several columns (a verify window's tokens) as one EXL3 job a column
    if (!exl3_jobs(jobs, n, 0, done, s)) return false;
    {
        bool all = true;
        for (int i = 0; i < n; ++i) all = all && done[i];
        if (all) {
            stage_ledger_tjobs(s, jobs, n, nullptr);   // (the ext's own launches: one event over them)
            return true;
        }
    }
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    // (one-column batches only: a verify window's several-column jobs go to the tiled kernels below)
    bool one_col = true;
    for (int i = 0; i < n; ++i) one_col = one_col && jobs[i].ncol == 1;
    if (typed && one_col) {
        mv_rdna(jobs, n, 1, done, s);
        {   // R51: mv_rdna's own launch - BF16 and Q6_K go out in it together
            MvBatch lb{};
            int lm = 0;
            for (int i = 0; i < n; ++i)
                if (done[i] && !led_done[i] && (jobs[i].type == kTypeBF16 || jobs[i].type == 14 || jobs[i].type == kTypeQ6_U8)) {
                    lb.j[lm++] = jobs[i];
                    led_done[i] = true;
                }
            if (lm > 0) {
                lb.n = lm;
                stage_ledger_tjobs(s, lb.j, lb.n, nullptr);
            }
        }
    } else if (typed && mv_rdna_device()) {
        // a verify window's several-column jobs whose columns sit one after another (mv_nt's layout): the RDNA3 kernel
        // takes them as NT activations, each column bit for bit its one-column result - the token path's on the APUs
        // (the MTP decode's window on the Strix / Gorgon Halo).  The rest go to the tiled kernels below.
        MvJob sub[kMaxMvJobs];
        int idx[kMaxMvJobs], m = 0, nc = 0;
        for (int i = 0; i < n; ++i) {
            const MvJob& J = jobs[i];
            const bool packed = J.ncol >= 2 && J.ncol <= kMaxRdnaNt && (J.type == kTypeBF16 || J.type == 14 || J.type == kTypeQ6_U8) &&
                                (J.xq == nullptr || J.xq_cstride == (int64_t) (J.n_in / 32) * (int64_t) sizeof(block_q8_1)) &&
                                (J.xf == nullptr || J.xf_cstride == J.n_in) && J.y_cstride == J.n_out;
            if (!done[i] && packed && (nc == 0 || J.ncol == nc)) {
                nc = J.ncol;
                sub[m] = J;
                sub[m].ncol = 1;
                idx[m++] = i;
            }
        }
        if (m > 0) {
            bool sub_done[kMaxMvJobs] = {};
            mv_rdna(sub, m, nc, sub_done, s);
            for (int k = 0; k < m; ++k)
                if (sub_done[k]) done[idx[k]] = true;
        }
    }
#endif
    // several columns: the tiled kernels (MAYA_GLM_MV_TILED=0: the column loops)
    static const bool tiled = [] {
        const char* v = getenv("MAYA_GLM_MV_TILED");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // five or more columns of Q4_K / Q8_0 that may differ in float rounding (a drafter's): the tensor cores.  Below five
    // the dp4a kernel is as fast or faster (Q4_K, 216 MB from DRAM, us at 2 / 4 / 8 columns - RTX 3090, 4096 in: dp4a
    // 321 / 527 / 674, mma 295 / 352 / 366; 12288 in: 335 / 524 / 1045 against 471 / 498 / 516; RTX 5060 Ti: 546 / 552 /
    // 926 against 609 / 634 / 574).  Q8_0 at 8 columns: 3090 2312 against 1133, but 5060 Ti 1625 against 1725 (dp4a at
    // the memory's speed there) - a caller that may run on either times both (GlmDflash's head)
    if (tiled && mma_arch()) {
        for (const int T : {12, 8}) {
            MvBatch b{};
            b.skip = g_skip;
            int acc = 0, m = 0;
            for (int i = 0; i < n; ++i)
                if (!done[i] && jobs[i].approx && jobs[i].type == T && jobs[i].ncol >= 5 &&
                    jobs[i].n_in % (T == 12 ? 256 : 32) == 0) {
                    b.j[m] = jobs[i];
                    acc += (jobs[i].n_out + 15) / 16;
                    b.blk_end[m++] = acc;
                    done[i] = true;
                }
            if (m == 0) continue;
            b.n = m;
            if (T == 12)
                mvc_mma_q4_K<<<acc, MMA_W * 32, 0, s>>>(b);
            else
                mvc_mma_q8_0<<<acc, MMA_W * 32, 0, s>>>(b);
        }
    }
    if (tiled) {
        // Q8_0 on the tensor cores only when asked (MAYA_GLM_MV_MMA=1; it is not bit for bit the single column's)
        const bool mma = mma_ok();
        // Q5_K (13) too: DecW<13> (glmd_mv_ext.cuh, included above) is dot_q5_K split in two, bit for bit, so each
        // (row, column) sum stays the column kernel's - GLM-5.3's attn_output / q_a / shared gate+up / dense gate+up
        for (const int T : {8, 12, 13, 14, (int) kTypeBF16}) {
            MvBatch b{};
            b.skip = g_skip;
            int acc = 0, m = 0, nc = 1;
            const bool use_mma = T == 8 && mma;
            for (int i = 0; i < n; ++i)
                if (!done[i] && jobs[i].type == T && jobs[i].ncol > 1) nc = std::max(nc, jobs[i].ncol);
            const int nc_t = nc <= 2 ? 2 : nc <= 4 ? 4 : nc <= 8 ? 8 : 16;   // mvc_launch's instantiation
            const int per = T == kTypeBF16 ? MV_ROWS : use_mma ? 16 : MV_ROWS * mvc_rows(T, nc_t);   // rows a block
            for (int i = 0; i < n; ++i)
                if (!done[i] && jobs[i].type == T && jobs[i].ncol > 1) {
                    b.j[m] = jobs[i];
                    acc += (jobs[i].n_out + per - 1) / per;
                    b.blk_end[m++] = acc;
                    done[i] = true;
                }
            if (m == 0) continue;
            b.n = m;
            if (use_mma)
                mvc_mma_q8_0<<<acc, MMA_W * 32, 0, s>>>(b);
            else if (T == 8)
                mvc_launch<8>(b, acc, nc, s);
            else if (T == 12)
                mvc_launch<12>(b, acc, nc, s);
            else if (T == 13)
                mvc_launch<13>(b, acc, nc, s);
            else if (T == 14)
                mvc_launch<14>(b, acc, nc, s);
            else
                mvc_kernel_bf16<<<acc, 256, (size_t) nc * MVC_FTILE * sizeof(float), s>>>(b);
        }
    }
    // several columns the tiled kernels left (another type, or MAYA_GLM_MV_TILED=0): the column kernels
    for (const int T : kTyped) {
        if (!typed) break;
        MvBatch b{};
        b.skip = g_skip;
        int acc = 0, m = 0;
        for (int i = 0; i < n; ++i)
            if (!done[i] && jobs[i].ncol > 1 && jobs[i].type == T) {
                b.j[m] = jobs[i];
                acc += (jobs[i].n_out + MV_ROWS - 1) / MV_ROWS;
                b.blk_end[m++] = acc;
                done[i] = true;
            }
        if (m == 0) continue;
        b.n = m;
        switch (T) {
            case 14: mv_kernel_t_cols<14><<<acc, 256, 0, s>>>(b); break;
            case 8: mv_kernel_t_cols<8><<<acc, 256, 0, s>>>(b); break;
            case 12: mv_kernel_t_cols<12><<<acc, 256, 0, s>>>(b); break;
            case 13: mv_kernel_t_cols<13><<<acc, 256, 0, s>>>(b); break;
        }
    }
    {
        MvBatch b{};
        b.skip = g_skip;
        int acc = 0, m = 0;
        for (int i = 0; i < n; ++i)
            if (!done[i] && jobs[i].ncol > 1) {
                b.j[m] = jobs[i];
                acc += (jobs[i].n_out + MV_ROWS - 1) / MV_ROWS;
                b.blk_end[m++] = acc;
                done[i] = true;
            }
        if (m > 0) {
            b.n = m;
            mv_kernel_cols<<<acc, 256, 0, s>>>(b);
        }
    }
    // one column
    if (typed) {
        for (const int T : kTyped) {
            MvBatch b{};
            b.skip = g_skip;
            int acc = 0, m = 0;
            // cc 6.0: Q6_K through mv_q6_p100_kernel - R = 2 rows a warp below 4096 rows in the launch, else 4 (a
            // launch of fewer than 1024 rows, and an activation over 48 KB, keep mv_kernel_t)
            int pr = 0;
            size_t xs_bytes = 0;
#if !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
            if (T == 14) {
                if (const int mode = p100_mv_mode(); mode > 0) {
                    int rows = 0, max_in = 0;
                    for (int i = 0; i < n; ++i)
                        if (!done[i] && jobs[i].type == T) {
                            rows += jobs[i].n_out;
                            max_in = std::max(max_in, jobs[i].n_in);
                        }
                    xs_bytes = (size_t) (max_in / 32) * sizeof(block_q8_1);
                    if (rows >= 1024 && xs_bytes <= 48 * 1024) pr = mode > 1 ? mode : rows < 4096 ? 2 : 4;
                }
            }
#endif
            const int per = MV_ROWS * (pr > 0 ? pr : 1);
            for (int i = 0; i < n; ++i)
                if (!done[i] && jobs[i].type == T) {
                    b.j[m] = jobs[i];
                    acc += (jobs[i].n_out + per - 1) / per;
                    b.blk_end[m++] = acc;
                    done[i] = true;
                    led_done[i] = true;   // R51: this launch, this type
                }
            if (m == 0) continue;
            b.n = m;
#if !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
            if (pr > 0) {
                if (pr == 2) mv_q6_p100_kernel<2><<<acc, 256, xs_bytes, s>>>(b);
                else mv_q6_p100_kernel<4><<<acc, 256, xs_bytes, s>>>(b);
                continue;
            }
#endif
            switch (T) {
                case 14: mv_kernel_t<14><<<acc, 256, 0, s>>>(b); break;
                case 8: mv_kernel_t<8><<<acc, 256, 0, s>>>(b); break;
                case 12: mv_kernel_t<12><<<acc, 256, 0, s>>>(b); break;
                case 13: mv_kernel_t<13><<<acc, 256, 0, s>>>(b); break;
            }
            stage_ledger_tjobs(s, b.j, b.n, nullptr);   // R51: this launch's own interval
        }
    }
    MvBatch b{};
    b.skip = g_skip;
    int acc = 0, m = 0;
    for (int i = 0; i < n; ++i) {
        if (done[i]) continue;
        b.j[m] = jobs[i];
        acc += (jobs[i].n_out + MV_ROWS - 1) / MV_ROWS;
        b.blk_end[m++] = acc;
    }
    if (m > 0) {
        b.n = m;
        mv_kernel<<<acc, 256, 0, s>>>(b);
    }
    stage_ledger_tjobs(s, jobs, n, led_done);   // whatever those launches did not carry
    launch_check("mv");
    return true;
}

namespace {
template<int NT>
void mv_nt_launch(const MvJob* jobs, int n, bool typed, bool* done, cudaStream_t s) {
    constexpr int kTyped[] = {14, 8, 12, 13};
    if (typed) {
        for (const int T : kTyped) {
            MvBatch b{};
            int acc = 0, m = 0;
            for (int i = 0; i < n; ++i)
                if (!done[i] && jobs[i].type == T) {
                    b.j[m] = jobs[i];
                    acc += (jobs[i].n_out + MV_ROWS - 1) / MV_ROWS;
                    b.blk_end[m++] = acc;
                    done[i] = true;
                }
            if (m == 0) continue;
            b.n = m;
            switch (T) {
                case 14: mv_kernel_t_nt<14, NT><<<acc, 256, 0, s>>>(b); break;
                case 8: mv_kernel_t_nt<8, NT><<<acc, 256, 0, s>>>(b); break;
                case 12: mv_kernel_t_nt<12, NT><<<acc, 256, 0, s>>>(b); break;
                case 13: mv_kernel_t_nt<13, NT><<<acc, 256, 0, s>>>(b); break;
            }
        }
    }
    MvBatch b{};
    int acc = 0, m = 0;
    for (int i = 0; i < n; ++i) {
        if (done[i]) continue;
        b.j[m] = jobs[i];
        acc += (jobs[i].n_out + MV_ROWS - 1) / MV_ROWS;
        b.blk_end[m++] = acc;
    }
    if (m > 0) {
        b.n = m;
        mv_kernel_nt<NT><<<acc, 256, 0, s>>>(b);
    }
}
}  // namespace

bool mv_nt(const MvJob* jobs, int n, int nt, cudaStream_t s) {
    if (nt <= 1) return mv(jobs, n, s);
    note_jobs(jobs, n);
    if (n <= 0 || n > kMaxMvJobs || nt > kMaxMvNt) return false;
    for (int i = 0; i < n; ++i)
        if (!mv_type_ok(jobs[i].type) || jobs[i].ncol != 1) {
            std::fprintf(stderr, "glm_fast mv_nt: type %d / %d columns unsupported\n", jobs[i].type, jobs[i].ncol);
            return false;
        }
    if (!mv_inputs_ok(jobs, n, "mv_nt")) return false;
    if (!ext_mv_shape_ok(jobs, n, nt)) return false;   // glm-dsa B10.7: the new types take one activation only
    static const bool typed = getenv("MAYA_GLM_MV_GENERIC") == nullptr;
    bool done[kMaxMvJobs] = {};
    if (!exl3_jobs(jobs, n, nt, done, s)) return false;   // (EXL3: one EXL3 job an activation)
    stage_ledger_tbegin(s);
    if (nt > 8) {
        // more activations than the kernels take (a verify window's rows, MAYA_GLM_MULTI_MTP): the rest in groups of
        // 8 - each activation's output is mv()'s for it alone either way (the EXL3 jobs above took all nt at once)
        for (int base = 0; base < nt; base += 8) {
            const int w = std::min(8, nt - base);
            MvJob part[kMaxMvJobs];
            bool pd[kMaxMvJobs] = {};
            int m = 0;
            for (int i = 0; i < n; ++i) {
                part[i] = jobs[i];
                pd[i] = done[i];
                if (done[i]) continue;
                ++m;
                if (part[i].xq != nullptr)
                    part[i].xq = (const uint8_t*) jobs[i].xq + (size_t) base * (jobs[i].n_in / 32) * sizeof(block_q8_1);
                if (part[i].xf != nullptr) part[i].xf = jobs[i].xf + (size_t) base * jobs[i].n_in;
                part[i].y = jobs[i].y + (size_t) base * jobs[i].n_out;
            }
            if (m == 0) break;
            if (w == 1) {
                MvJob one[kMaxMvJobs];
                int k = 0;
                for (int i = 0; i < n; ++i)
                    if (!pd[i]) one[k++] = part[i];
                if (!mv(one, k, s)) return false;
                continue;
            }
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
            if (typed) mv_rdna(part, n, w, pd, s);
#endif
            switch (w) {
                case 2: mv_nt_launch<2>(part, n, typed, pd, s); break;
                case 3: mv_nt_launch<3>(part, n, typed, pd, s); break;
                case 4: mv_nt_launch<4>(part, n, typed, pd, s); break;
                case 5: mv_nt_launch<5>(part, n, typed, pd, s); break;
                case 6: mv_nt_launch<6>(part, n, typed, pd, s); break;
                case 7: mv_nt_launch<7>(part, n, typed, pd, s); break;
                default: mv_nt_launch<8>(part, n, typed, pd, s); break;
            }
        }
        stage_ledger_tjobs(s, jobs, n, nullptr);
        launch_check("mv_nt");
        return true;
    }
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    if (typed) mv_rdna(jobs, n, nt, done, s);   // (RDNA3: its Q6_K and BF16 kernels take NT activations already)
#endif
    switch (nt) {
        case 2: mv_nt_launch<2>(jobs, n, typed, done, s); break;
        case 3: mv_nt_launch<3>(jobs, n, typed, done, s); break;
        case 4: mv_nt_launch<4>(jobs, n, typed, done, s); break;
        case 5: mv_nt_launch<5>(jobs, n, typed, done, s); break;
        case 6: mv_nt_launch<6>(jobs, n, typed, done, s); break;
        case 7: mv_nt_launch<7>(jobs, n, typed, done, s); break;
        default: mv_nt_launch<8>(jobs, n, typed, done, s); break;
    }
    stage_ledger_tjobs(s, jobs, n, nullptr);
    launch_check("mv_nt");
    return true;
}

void quantize_q8_1(const float* x, void* xq, int n, cudaStream_t s) {
    quantize_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, (block_q8_1*) xq, n);
    launch_check("quantize");
}

// hc's kernel: the grid-barrier kernel needs every block resident at once; checked once per process (and per device
// count of SMs), the single-tail kernel otherwise.  MAYA_GLM_HC1=1 forces the old one (A/B).  cap_rows: how many
// hc3_rows_kernel blocks the CURRENT device can hold resident at once - its own occupancy, not hc3_kernel's (a different
// parameter block, so its registers can differ), since hc_rows' rows must all be resident for their grid barriers;
// kept per device (a split's GPUs can differ)
constexpr int kHcDevs = 64;
// MAYA_GLM_HC_SPLIT=1: hc3 as two kernels, the kernel boundary in place of the grid barrier (see hc3_phase1_kernel).
// Off by default: the default path is hc3_kernel, statement for statement.
static bool hc_split() {
    static const bool on = getenv("MAYA_GLM_HC_SPLIT") != nullptr;
    if (!on) return false;
    static const bool said = [] {
        std::fprintf(stderr, "glm hc: phase 1 and the tail as two kernels (MAYA_GLM_HC_SPLIT) - said once\n");
        return true;
    }();
    (void) said;
    return true;
}

static int hc_mode(const HcArgs& a, int* cap_rows = nullptr) {
    static int mode = -1;
    static std::atomic<int> caps[kHcDevs];   // per device: its cap + 1 (0: not asked yet)
    int dev = 0;
    if (mode < 0 || cap_rows != nullptr) cudaGetDevice(&dev);
    if (mode < 0) {
        int sms = 0, per = 0, per3 = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, hc2_kernel, HC_THREADS, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per3, hc3_kernel, HC_THREADS, 0);
        mode = (getenv("MAYA_GLM_HC1") == nullptr && per * sms >= a.n_embd / HC2_EB) ? 2 : 1;
        if (mode == 2 && getenv("MAYA_GLM_HC2") == nullptr && a.n_embd == 4096 && per3 * sms >= a.n_embd / HC2_EB)
            mode = 3;
    }
    if (cap_rows != nullptr) {
        int c1 = dev >= 0 && dev < kHcDevs ? caps[dev].load(std::memory_order_relaxed) : 1;   // (past 64: one a row)
        if (c1 == 0) {
            int sms = 0, per3r = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per3r, hc3_rows_kernel, HC_THREADS, 0) != cudaSuccess) {
                cudaGetLastError();
                per3r = 0;   // (unknown: one launch a row)
            }
            c1 = per3r * sms + 1;
            caps[dev].store(c1, std::memory_order_relaxed);
        }
        *cap_rows = c1 - 1;
    }
    return mode;
}

void hc_rows(const HcArgs* a, int n, cudaStream_t s) {
    if (n <= 0) return;
    int cap = 0;
    const int mode = hc_mode(a[0], &cap);
#ifdef STRATA_USE_MUSA
    if (hc_split() && n > 1 && n <= kMaxMvNt && mode == 3 && a[0].n_embd == 4096) {
        HcBatch b;
        for (int i = 0; i < n; ++i) b.a[i] = a[i];
        hc3_phase1_rows_kernel<<<dim3(a[0].n_embd / HC2_EB, n), HC_THREADS, 0, s>>>(b);
        hc3_tail_rows_kernel<<<dim3(a[0].n_embd / HC2_EB, n), HC_THREADS, 0, s>>>(b);
        launch_check("hc3_split_rows");
        return;
    }
#endif
    const bool one = n > 1 && n <= kMaxMvNt && mode == 3 && a[0].n_embd == 4096 && cap >= n * (a[0].n_embd / HC2_EB);
    static std::atomic<bool> said[2] = {false, false};   // (each way said once: which one a run takes)
    if (n > 1 && !said[one ? 1 : 0].exchange(true))
        std::fprintf(stderr, "glm rows: hc of %d rows %s (hc mode %d, %d blocks resident at most, %d needed) - said once\n",
                     n, one ? "in one launch" : "one launch a row", mode, cap, n * (a[0].n_embd / HC2_EB));
    if (one) {
        HcBatch b;
        for (int i = 0; i < n; ++i) b.a[i] = a[i];
        hc3_rows_kernel<<<dim3(a[0].n_embd / HC2_EB, n), HC_THREADS, 0, s>>>(b);
        launch_check("hc3_rows");
        return;
    }
    for (int i = 0; i < n; ++i) hc(a[i], s);
}

void hc(const HcArgs& a, cudaStream_t s) {
    const int mode = hc_mode(a);
    if (mode == 3) {
        if (hc_split()) {   // MAYA_GLM_HC_SPLIT: phase 1 and the tail as two kernels, the boundary for the barrier
            hc3_phase1_kernel<<<a.n_embd / HC2_EB, HC_THREADS, 0, s>>>(a);
            hc3_tail_kernel<<<a.n_embd / HC2_EB, HC_THREADS, 0, s>>>(a);
            launch_check("hc3_split");
            return;
        }
        hc3_kernel<<<a.n_embd / HC2_EB, HC_THREADS, 0, s>>>(a);
        launch_check("hc3");
        return;
    }
    if (mode == 2 && a.n_embd % HC2_EB == 0) {
        hc2_kernel<<<a.n_embd / HC2_EB, HC_THREADS, 0, s>>>(a);
        launch_check("hc2");
        return;
    }
    if (a.n_embd > 4096) {   // hc_kernel's s_mixed[4096] (mHC only: glm-dsa has no hyper-connections)
        shape_refused("hc", a.n_embd);
        return;
    }
    const int blocks = 4 * a.n_embd / HC_CHUNK;
    hc_kernel<<<blocks, HC_THREADS, 0, s>>>(a);
    launch_check("hc");
}

void hc_post(const float* block_out, const float* R_old, const float* post, const float* comb, int n_embd,
             float* R_new, cudaStream_t s) {
    hc_post_kernel<<<(4 * n_embd + 255) / 256, 256, 0, s>>>(block_out, R_old, post, comb, n_embd, R_new);
    launch_check("hc_post");
}

void head_prep(const float* R, const float* norm_w, float eps, int n_embd, float* x, void* xq, cudaStream_t s) {
    if (n_embd <= 0 || n_embd > 4096 || n_embd % 32 != 0) {   // sm[4096]: the mHC head only (glm5-next)
        shape_refused("head_prep", n_embd);
        return;
    }
    head_prep_kernel<<<1, 1024, 0, s>>>(R, norm_w, eps, n_embd, x, (block_q8_1*) xq);
    launch_check("head_prep");
}

void embed_streams(const float* emb, float* R, int n_embd, cudaStream_t s) {
    embed_streams_kernel<<<(4 * n_embd + 255) / 256, 256, 0, s>>>(emb, R, n_embd);
    launch_check("embed_streams");
}

// MAYA_GLM_R67_DEAD=<bitmask> (measurement, one run): 1 kda_prep, 2 kda_rec, 4 moe_route - the launcher returns
// before launching anything, so the stage profiler's interval holds whatever is left with the kernel's work gone.
// The numbers it produces are wrong; only the intervals mean anything.
static int r67_dead() {
    static const int v = [] {
        const char* e = getenv("MAYA_GLM_R67_DEAD");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    return v;
}

// MAYA_GLM_KDA_PREP_FAST=1: the gate quarters' BF16 rows are fetched 16 bytes at a time into shared memory instead
// of two bytes at a time from global.  Only the fetch changes (same per-lane j sequence, same FMAs), so the output is
// bit identical; off by default, where the scalar loop runs statement for statement.
static bool kda_prep_wide_on() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_KDA_PREP_FAST");
        return v != nullptr && v[0] != 0 && std::atoi(v) != 0;
    }();
    if (on) {
        static const bool said = [] {
            std::fprintf(stderr, "glm fast: kda_prep gate rows by 16-byte loads (MAYA_GLM_KDA_PREP_FAST) - said once\n");
            return true;
        }();
        (void) said;
    }
    return on;
}

void kda_prep(const KdaPrepArgs& a, cudaStream_t s) {
    if (r67_dead() & 1) { launch_check("kda_prep"); return; }
    if (kda_prep_wide_on()) kda_prep_kernel<true><<<dim3(a.n_head, 11), 128, 0, s>>>(a);
    else kda_prep_kernel<false><<<dim3(a.n_head, 11), 128, 0, s>>>(a);   // 3 conv roles + 2 x 4 gate quarters
    launch_check("kda_prep");
}

void kda_rec(const float* q, const float* k, const float* v, const float* g1, const float* beta_raw, float* state,
             const float* g2, const float* norm_w, float eps, int n_head, int head_dim, void* out_q8_1,
             cudaStream_t s) {
    if (head_dim != 128) {
        std::fprintf(stderr, "glm_fast kda_rec: head_dim %d (the kernel is built for 128)\n", head_dim);
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (r67_dead() & 2) { launch_check("kda_rec"); return; }
    kda_rec_kernel<<<n_head, 256, 0, s>>>(q, k, v, g1, beta_raw, state, g2, norm_w, eps, n_head,
                                          (block_q8_1*) out_q8_1);
    launch_check("kda_rec");
}

void kda_rec_2tok(const float* q0, const float* k0, const float* v0, const float* g1_0, const float* beta0,
                  const float* g2_0, void* out0, const float* q1, const float* k1, const float* v1,
                  const float* g1_1, const float* beta1, const float* g2_1, void* out1,
                  float* state, const float* norm_w, float eps, int n_head, int head_dim, cudaStream_t s) {
#ifdef STRATA_USE_MUSA
    if (head_dim == 128) {
        kda_rec_2tok_kernel<1024><<<n_head, 1024, 0, s>>>(
            q0, k0, v0, g1_0, beta0, g2_0, (block_q8_1*) out0,
            q1, k1, v1, g1_1, beta1, g2_1, (block_q8_1*) out1, state, norm_w, eps);
        launch_check("kda_rec_2tok");
        return;
    }
#endif
    kda_rec(q0, k0, v0, g1_0, beta0, state, g2_0, norm_w, eps, n_head, head_dim, out0, s);
    kda_rec(q1, k1, v1, g1_1, beta1, state, g2_1, norm_w, eps, n_head, head_dim, out1, s);
}

void kda_layers(const KdaPrepArgs* prep, const KdaRecArgs* rec, int n, float eps, cudaStream_t s) {
    if (n <= 0) return;
    if (n > kKdaLayers || prep[0].head_dim != 128) {
        std::fprintf(stderr, "glm_fast kda_layers: %d layers, head_dim %d (at most %d, 128)\n", n, prep[0].head_dim,
                     kKdaLayers);
        return;
    }
    KdaPrepBatch pb;
    KdaRecBatch rb;
    for (int i = 0; i < n; ++i) {
        pb.a[i] = prep[i];
        rb.a[i] = rec[i];
    }
    rb.eps = eps;
    if (kda_prep_wide_on()) kda_prep_layers_kernel<true><<<dim3(prep[0].n_head, 11, n), 128, 0, s>>>(pb);
    else kda_prep_layers_kernel<false><<<dim3(prep[0].n_head, 11, n), 128, 0, s>>>(pb);
    kda_rec_layers_kernel<<<dim3(prep[0].n_head, n), 256, 0, s>>>(rb);
    launch_check("kda_layers");
}

__global__ void __launch_bounds__(256) kda_gather_kernel(const STRATA_GRID_CONSTANT KdaGatherArgs a) {
    const int i = blockIdx.x;
    float* d = a.dst[i];
    if (d == nullptr) return;
    const size_t T = (size_t) a.tmax, t = (size_t) a.t[i], DI = (size_t) a.di, HD = (size_t) a.hd;
    // (the layout of glm_window.cu's kda_in)
    float* to[6] = {d + t * DI, d + (T + t) * DI, d + (2 * T + t) * DI, d + 3 * T * DI + t * HD,
                    d + 3 * T * DI + (T + t) * HD, d + 3 * T * DI + 2 * T * HD + t * (size_t) a.nh};
    const int w[6] = {a.di, a.di, a.di, a.hd, a.hd, a.nh};
#pragma unroll
    for (int p = 0; p < 6; ++p) {
        const float* from = a.src[p] + (size_t) i * (size_t) w[p];
        for (int e = threadIdx.x; e < w[p]; e += blockDim.x) to[p][e] = from[e];
    }
}

void kda_gather(const KdaGatherArgs& a, cudaStream_t s) {
    if (a.n_rows <= 0) return;
    if (a.n_rows > kMaxMvNt) {
        std::fprintf(stderr, "glm_fast kda_gather: %d rows (at most %d)\n", a.n_rows, kMaxMvNt);
        return;
    }
    kda_gather_kernel<<<a.n_rows, 256, 0, s>>>(a);
    launch_check("kda_gather");
}

void dsa_prep(const DsaPrepArgs& a, cudaStream_t s) {
    dsa_prep_kernel<<<3, 512, 0, s>>>(a);
    launch_check("dsa_prep");
}

namespace {
// The take-two kernels' shapes, by label (glm_attn_bench prints the same labels):
//   dsa_score2  [r|s][l|x][1|2]b<2|4|8|16> the query in registers or LDS, the butterfly across the lanes or through the
//                                          shuffles, pools a warp at a time, blocks a multiprocessor (rl2b4, sx1b8, ...)
//   mla_split2  h<16|32|64>[l|x][v|e][c|o] heads a block, lanes or shuffles, 16-byte or element staging, the one-pass
//                                          merge or the original one (h64lvc, h16xeo, ...)
// The engine takes them from MAYA_GLM_DSA_SCORE2 / MAYA_GLM_MLA_ATTN2 (unset or 0: the original kernels, which stay
// the default; a value that is no label stops the process - a typo must never run the originals under a variant's
// name); the bench sets them through hip_expert_bench.  The labels are exactly the ones glm_attn_bench --sweep checks.
struct DsaScore2 {
    bool on = false, qr = false, lanes = false;
    int p = 1, bpc = 4;
};
struct MlaAttn2 {
    bool on = false, lanes = false, vec = false, comb = false;
    int hpb = 16;
};
bool parse_dsa2(const char* v, DsaScore2& t) {
    t = DsaScore2{};
    if (v == nullptr || v[0] == 0 || (v[0] == '0' && v[1] == 0) || std::string(v) == "original") return true;
    const std::string l(v);
    if (l.size() < 5 || (l[0] != 'r' && l[0] != 's') || (l[1] != 'l' && l[1] != 'x') || (l[2] != '1' && l[2] != '2') ||
        l[3] != 'b')
        return false;
    int n = 0;
    for (size_t i = 4; i < l.size(); ++i) {
        if (l[i] < '0' || l[i] > '9' || n > 1000) return false;
        n = n * 10 + (l[i] - '0');
    }
    if (n != 2 && n != 4 && n != 8 && n != 16) return false;
    t.on = true;
    t.qr = l[0] == 'r';
    t.lanes = l[1] == 'l';
    t.p = l[2] - '0';
    t.bpc = n;
    return true;
}
bool parse_mla2(const char* v, MlaAttn2& t) {
    t = MlaAttn2{};
    if (v == nullptr || v[0] == 0 || (v[0] == '0' && v[1] == 0) || std::string(v) == "original") return true;
    const std::string l(v);
    if (l.size() != 6 || l[0] != 'h') return false;
    const std::string h = l.substr(1, 2);
    if (h != "16" && h != "32" && h != "64") return false;
    if ((l[3] != 'l' && l[3] != 'x') || (l[4] != 'v' && l[4] != 'e') || (l[5] != 'c' && l[5] != 'o')) return false;
    t.on = true;
    t.hpb = std::atoi(h.c_str());
    t.lanes = l[3] == 'l';
    t.vec = l[4] == 'v';
    t.comb = l[5] == 'c';
    return true;
}
std::string dsa2_label(const DsaScore2& t) {
    return t.on ? std::string(1, t.qr ? 'r' : 's') + (t.lanes ? 'l' : 'x') + std::to_string(t.p) + "b" + std::to_string(t.bpc)
                : "original";
}
std::string mla2_label(const MlaAttn2& t) {
    return t.on ? "h" + std::to_string(t.hpb) + (t.lanes ? "l" : "x") + (t.vec ? "v" : "e") + (t.comb ? "c" : "o") : "original";
}
template<class T, bool (*Parse)(const char*, T&)>
T env_shape(const char* name) {
    T t;
    const char* v = std::getenv(name);
    if (!Parse(v, t)) {
        std::fprintf(stderr, "glm_fast: %s=%s is not a take-two label - stopping (unset or 0: the original kernels)\n", name, v);
        std::exit(2);
    }
    return t;
}
// the bench's override (written before the flag, read after it; the bench is one thread)
std::atomic<int> g_dsa2_set{0}, g_mla2_set{0};
DsaScore2 g_dsa2_bench;
MlaAttn2 g_mla2_bench;
DsaScore2 dsa2_shape() {
    static const DsaScore2 env = env_shape<DsaScore2, parse_dsa2>("MAYA_GLM_DSA_SCORE2");   // (not MAYA_GLM_DSA_SCORE: the prompt's numeric switch, glm_batch.cu)
    return g_dsa2_set.load(std::memory_order_acquire) ? g_dsa2_bench : env;
}
MlaAttn2 mla2_shape() {
    static const MlaAttn2 env = env_shape<MlaAttn2, parse_mla2>("MAYA_GLM_MLA_ATTN2");
    return g_mla2_set.load(std::memory_order_acquire) ? g_mla2_bench : env;
}

// The decode token path's defaults (R51): the take-two shapes measured bit-exact against the originals at the engine's
// own geometry (glm_attn_bench --sweep, n_sel 2051): dsa_score sx1b2 2.33x at 128K, mla_split h16xvc 1.40x.  An explicit
// MAYA_GLM_DSA_SCORE2 / MAYA_GLM_MLA_ATTN2 (or the bench's override) still wins, so "0"/"original" restores the
// originals and a sweep can still pick any shape.  The prompt path never reaches these (its callers pass token=false).
DsaScore2 dsa2_env_default(const DsaScore2& t) {
    if (t.on || getenv("MAYA_GLM_DSA_SCORE2") != nullptr || g_dsa2_set.load(std::memory_order_acquire)) return t;
    DsaScore2 d;
    if (parse_dsa2("sx1b2", d)) return d;
    return t;
}
MlaAttn2 mla2_env_default(const MlaAttn2& t) {
    if (t.on || getenv("MAYA_GLM_MLA_ATTN2") != nullptr || g_mla2_set.load(std::memory_order_acquire)) return t;
    MlaAttn2 d;
    if (parse_mla2("h16xvc", d)) return d;
    return t;
}
// the engine's own record of the kernels each device's attention runs, once per device (the dispatch proof)
void note_kernel(std::atomic<unsigned>& seen, int device, const char* what, const std::string& label) {
    if (device < 0 || device >= 32) return;
    const unsigned bit = 1u << device;
    if (seen.fetch_or(bit) & bit) return;
    if (label == "original") std::fprintf(stderr, "glm %s: CUDA%d on the original kernels\n", what, device);
    else std::fprintf(stderr, "glm %s: CUDA%d on the take-two kernels %s\n", what, device, label.c_str());
}
std::atomic<unsigned> g_dsa2_seen{0}, g_mla2_seen{0};
int multiprocessors(int dev) {
    static int n[16] = {};
    if (dev < 0 || dev >= 16) return 48;
    if (n[dev] == 0) {
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v < 1) {
            cudaGetLastError();
            v = 48;
        }
        n[dev] = v;
    }
    return n[dev];
}
template<bool QR, bool L>
void dsa_score2_launch(int p, int blocks, const float* iq, const float* pooled, const float* iw, int n_pools, float* score,
                       cudaStream_t s) {
    if (p == 2) dsa_score2_kernel<QR, L, 2><<<blocks, 256, 0, s>>>(iq, pooled, iw, n_pools, score);
    else dsa_score2_kernel<QR, L, 1><<<blocks, 256, 0, s>>>(iq, pooled, iw, n_pools, score);
}
}  // namespace

void dsa_score(const float* iq, const float* pooled, const float* iw, int key_dim, int idx_heads, int n_pools,
               float* score, cudaStream_t s, bool token) {
    if (n_pools <= 0) return;
    // the take-two kernel on the decode's token path only (and under the bench's override); the record is the token
    // path's - a prompt's windows, which keep the original, never write it
    const bool path = token || g_dsa2_set.load(std::memory_order_acquire);
    const DsaScore2 t = path ? dsa2_env_default(dsa2_shape()) : DsaScore2{};
    const bool two = t.on && idx_heads == kDsaH && key_dim == kDsaK;
    int dev = 0;
    cudaGetDevice(&dev);
    if (path) note_kernel(g_dsa2_seen, dev, "dsa scores", two ? dsa2_label(t) : std::string("original"));
    if (two) {
        const int blocks = std::max(1, std::min(t.bpc * multiprocessors(dev), (n_pools + 8 * t.p - 1) / (8 * t.p)));
        if (t.qr) {
            if (t.lanes) dsa_score2_launch<true, true>(t.p, blocks, iq, pooled, iw, n_pools, score, s);
            else dsa_score2_launch<true, false>(t.p, blocks, iq, pooled, iw, n_pools, score, s);
        } else {
            if (t.lanes) dsa_score2_launch<false, true>(t.p, blocks, iq, pooled, iw, n_pools, score, s);
            else dsa_score2_launch<false, false>(t.p, blocks, iq, pooled, iw, n_pools, score, s);
        }
        launch_check("dsa_score2");
        return;
    }
    const size_t smem = ((size_t) idx_heads * key_dim + idx_heads) * sizeof(float);
    dsa_score_kernel<<<(n_pools + 7) / 8, 256, smem, s>>>(iq, pooled, iw, key_dim, idx_heads, n_pools, score);
    launch_check("dsa_score");
}

void dsa_score_rows(const DsaScoreRows& a, int n, int key_dim, int idx_heads, cudaStream_t s) {
    int most = 0;
    for (int r = 0; r < n; ++r) most = std::max(most, a.n_pools[r]);
    if (n < 1 || most < 1) return;
    const size_t smem = ((size_t) idx_heads * key_dim + idx_heads) * sizeof(float);
    dsa_score_rows_kernel<<<dim3((unsigned) ((most + 7) / 8), (unsigned) n), 256, smem, s>>>(a, key_dim, idx_heads);
    launch_check("dsa_score_rows");
}

void dsa_select(const float* score, int n_vis, int kpool, int top_pools, int n_sel, int pos, int* cells,
                cudaStream_t s) {
    dsa_select_kernel<<<1, 1024, 0, s>>>(score, n_vis, kpool, top_pools, n_sel, pos, cells);
    launch_check("dsa_select");
}

// every pool's cells in pool order, then the tail (dsa_select's when it takes all n_vis pools - the same cells, in
// position order instead of the scores')
__global__ void dsa_select_all_kernel(int n_vis, int kpool, int n_sel, int pos, int* __restrict__ cells) {
    const int full = n_vis * kpool;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_sel; i += gridDim.x * blockDim.x)
        cells[i] = i < full || (i - full < kpool - 1 && i <= pos) ? i : -1;
}

bool dsa_select_all_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_DSA_ALL");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

void dsa_select_rows(const DsaSelectRows& a, int n, int kpool, cudaStream_t s) {
    if (n < 1) return;
    dsa_select_rows_kernel<<<n, 1024, 0, s>>>(a, kpool);
    launch_check("dsa_select_rows");
}

void dsa_select_all(int n_vis, int kpool, int n_sel, int pos, int* cells, cudaStream_t s) {
    dsa_select_all_kernel<<<(n_sel + 255) / 256, 256, 0, s>>>(n_vis, kpool, n_sel, pos, cells);
    launch_check("dsa_select_all");
}

// the split attention of one token: q_abs (n_head x kv_lora) over its selected cells -> ctx; false when the split
// kernels are not available on this device (mla() then runs its one-kernel form)
static bool mla_split_attend(const float* q_abs, const uint16_t* lat, const int* cells, int n_sel, int n_head,
                             int qk_nope, int kv_lora, float* ctx, cudaStream_t s, bool lat_q8, bool token = false);

#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
namespace {
__global__ void lanes_kind_kernel(int* out) { *out = kLaneSum ? 1 : 0; }
__global__ void warp_reduce_check_kernel(const float* __restrict__ in, float* sum_shfl, float* sum_lanes, float* max_shfl,
                                         float* max_lanes, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < n ? in[i] : 0.0f;
    const float a = warp_sum_shfl(v), b = warp_sum_lanes(v), c = warp_max_shfl(v), d = warp_max_lanes(v);
    if (i < n) {
        sum_shfl[i] = a;
        sum_lanes[i] = b;
        max_shfl[i] = c;
        max_lanes[i] = d;
    }
}
}  // namespace
namespace hip_expert_bench {
bool dsa_score_config(const char* label) {
    if (label == nullptr) {
        g_dsa2_set.store(0, std::memory_order_release);
        return true;
    }
    DsaScore2 t;
    if (!parse_dsa2(label, t)) return false;
    g_dsa2_bench = t;
    g_dsa2_set.store(1, std::memory_order_release);
    return true;
}
bool mla_attn_config(const char* label) {
    if (label == nullptr) {
        g_mla2_set.store(0, std::memory_order_release);
        return true;
    }
    MlaAttn2 t;
    if (!parse_mla2(label, t)) return false;
    g_mla2_bench = t;
    g_mla2_set.store(1, std::memory_order_release);
    return true;
}
int lanes_kind(cudaStream_t s) {
    int* d = nullptr;
    int h = -1;
    if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) return -1;
    lanes_kind_kernel<<<1, 1, 0, s>>>(d);
    if (cudaMemcpyAsync(&h, d, sizeof(int), cudaMemcpyDeviceToHost, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) h = -1;
    cudaFree(d);
    return h;
}
void warp_reduce_check(const float* in, float* sum_shfl, float* sum_lanes, float* max_shfl, float* max_lanes, int n_warps,
                       cudaStream_t s) {
    const int n = n_warps * 32;
    warp_reduce_check_kernel<<<(n + 255) / 256, 256, 0, s>>>(in, sum_shfl, sum_lanes, max_shfl, max_lanes, n);
    launch_check("warp_reduce_check");
}
}  // namespace hip_expert_bench
#endif

void mla_q_abs(const float* q, int64_t q_stride, const uint16_t* wk_b, int n_head, int qk_nope, int kv_lora, int ncol,
               float* q_abs, int64_t qa_stride, cudaStream_t s) {
    headwise_gemv_cols_kernel<<<n_head * kv_lora / 32, 256, 0, s>>>(wk_b, q, q_stride, kv_lora, qk_nope, ncol, q_abs,
                                                                    qa_stride, nullptr, 0);
    launch_check("mla_q_abs");
}

bool mla_attend(const float* q_abs, const uint16_t* lat, const int* cells, int n_sel, int n_head, int qk_nope,
                int kv_lora, float* ctx, cudaStream_t s, bool lat_q8) {
    if (kv_lora % 32 != 0 || getenv("MAYA_GLM_MLA1") != nullptr) return false;
    return mla_split_attend(q_abs, lat, cells, n_sel, n_head, qk_nope, kv_lora, ctx, s, lat_q8);
}

void mla_out(const float* ctx, int64_t ctx_stride, const uint16_t* wv_b, int n_head, int kv_lora, int v_head, int ncol,
             void* out_q8_1, int64_t out_stride_bytes, cudaStream_t s) {
    headwise_gemv_cols_kernel<<<n_head * v_head / 32, 256, 0, s>>>(wv_b, ctx, ctx_stride, v_head, kv_lora, ncol, nullptr,
                                                                   0, (block_q8_1*) out_q8_1,
                                                                   out_stride_bytes / (int64_t) sizeof(block_q8_1));
    launch_check("mla_out");
}

// the split attention's partials buffer of this device, at least `chunks` (chunk, n_head) slots; nullptr: not allocated
static float* mla_part(int dev, int n_head, int kv_lora, int chunks, int* cap) {
    static float* part[16] = {};
    static int part_chunks[16] = {};
    if (part_chunks[dev] < chunks) {
        if (part[dev]) cudaFree(part[dev]);
        const int want = std::max(chunks, 80);
        if (cudaMalloc(&part[dev], (size_t) want * n_head * (kv_lora + 2) * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            part[dev] = nullptr;
            part_chunks[dev] = 0;
        } else {
            part_chunks[dev] = want;
        }
    }
    *cap = part_chunks[dev];
    return part[dev];
}

// whether this device takes the tensor-core attention (NVIDIA sm_80+); MAYA_GLM_MLA_MMA=0: the F32 chunks (A/B)
static bool mla_mma_on(int dev) {
    static int on_[16] = {};
    if (on_[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        const char* v = getenv("MAYA_GLM_MLA_MMA");
        bool on = major >= 8 && (v == nullptr || std::atoi(v) != 0) && getenv("MAYA_GLM_MLA_ATTN1") == nullptr;
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
        on = false;
#endif
        if (on && cudaFuncSetAttribute(mla_split_mma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       (int) MLA_MMA_SMEM) != cudaSuccess) {
            cudaGetLastError();
            on = false;
        }
        on_[dev] = on ? 1 : 2;
    }
    return on_[dev] == 1;
}

bool mla_attend_batch(const float* q_abs, int64_t q_stride, const uint16_t* lat, const int* cells, int64_t c_stride,
                      const int* n_sel, int T, int n_head, int qk_nope, int kv_lora, float* ctx, int64_t ctx_stride,
                      cudaStream_t s, bool lat_q8) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 16 || kv_lora != MLA_KV || T < 1 || getenv("MAYA_GLM_MLA1") != nullptr ||
        !mla_mma_on(dev))
        return false;
    int cap = 0;
    float* part = mla_part(dev, n_head, kv_lora, MLA_NC, &cap);
    if (part == nullptr) return false;
    // tokens a launch: their partials in the buffer at once
    const int G = std::max(1, std::min({T, cap / MLA_NC, kMlaTokMax}));
    for (int t0 = 0; t0 < T; t0 += G) {
        const int nt = std::min(G, T - t0);
        MlaToks tk{};
        for (int i = 0; i < nt; ++i) tk.n_sel[i] = n_sel[t0 + i];
        mla_split_mma_kernel<<<dim3(MLA_NC, (n_head + 15) / 16, nt), 128, MLA_MMA_SMEM, s>>>(
            q_abs + t0 * q_stride, q_stride, lat, cells + t0 * c_stride, c_stride, tk, n_head, qk_nope, part, lat_q8);
        mla_combine_wide_kernel<<<dim3(n_head, (kv_lora + 127) / 128, nt), 128, 0, s>>>(part, tk, n_head, kv_lora,
                                                                                         ctx + t0 * ctx_stride, ctx_stride);
    }
    launch_check("mla_attend_batch");
    return true;
}

size_t mla_rows_part_floats(int n_head, int kv_lora) { return (size_t) MLA_NC * n_head * (kv_lora + 2); }

bool mla_rows_ok(int kv_lora) {
    int dev = 0;
    cudaGetDevice(&dev);
    return dev < 16 && kv_lora == MLA_KV && getenv("MAYA_GLM_MLA1") == nullptr && mla_mma_on(dev);
}

bool mla_attend_rows(const float* q_abs, int64_t q_stride, const uint16_t* const* lat, const int* const* cells,
                     const int* n_sel, int T, int n_head, int qk_nope, int kv_lora, float* ctx, int64_t ctx_stride,
                     float* part, int part_tokens, cudaStream_t s, bool lat_q8) {
    if (T < 1 || part == nullptr || part_tokens < 1 || !mla_rows_ok(kv_lora)) return false;
    const int G = std::min(part_tokens, kMlaTokMax);
    for (int t0 = 0; t0 < T; t0 += G) {
        const int nt = std::min(G, T - t0);
        MlaToks tk{};
        for (int i = 0; i < nt; ++i) {
            tk.n_sel[i] = n_sel[t0 + i];
            tk.lat[i] = lat[t0 + i];
            tk.cells[i] = cells[t0 + i];
        }
        mla_split_mma_kernel<<<dim3(MLA_NC, (n_head + 15) / 16, nt), 128, MLA_MMA_SMEM, s>>>(
            q_abs + t0 * q_stride, q_stride, lat[t0], cells[t0], 0, tk, n_head, qk_nope, part, lat_q8);
        mla_combine_wide_kernel<<<dim3(n_head, (kv_lora + 127) / 128, nt), 128, 0, s>>>(part, tk, n_head, kv_lora,
                                                                                         ctx + t0 * ctx_stride, ctx_stride);
    }
    launch_check("mla_attend_rows");
    return true;
}

static bool mla_split_attend(const float* q_abs, const uint16_t* lat, const int* cells, int n_sel, int n_head,
                             int qk_nope, int kv_lora, float* ctx, cudaStream_t s, bool lat_q8, bool token) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 16) return false;
    if (mla_attend_batch(q_abs, 0, lat, cells, 0, &n_sel, 1, n_head, qk_nope, kv_lora, ctx, 0, s, lat_q8)) return true;
    // Volta: the prompt's one-pass tensor-core kernel in cell splits (MAYA_GLM_MLA_V70=0: the F32 chunks below)
    if (kv_lora == 512 && getenv("MAYA_GLM_MLA_ATTN1") == nullptr) {
        int vcap = 0;
        float* vpart = mla_part(dev, n_head, kv_lora, 64, &vcap);
        if (vpart != nullptr && strata::kernels::glmb::mla_decode_v70(q_abs, lat, cells, n_sel, n_head, kv_lora,
                                                                      1.0f / std::sqrt((float) qk_nope), ctx, vpart, vcap, s, lat_q8))
            return true;
    }
    const int n_chunks = (n_sel + MLA_CHUNK - 1) / MLA_CHUNK;
    const size_t smem = (size_t) MLA_CHUNK * kv_lora * sizeof(uint16_t) + (size_t) MLA_HPB * MLA_CHUNK * sizeof(float);
    static int attr_smem[16] = {};
    static bool split_ok[16] = {true, true, true, true, true, true, true, true,
                                true, true, true, true, true, true, true, true};
    if (split_ok[dev] && attr_smem[dev] < (int) smem) {
        if (cudaFuncSetAttribute(mla_split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) == cudaSuccess) {
            attr_smem[dev] = (int) smem;
        } else {
            cudaGetLastError();
            split_ok[dev] = false;
            std::fprintf(stderr, "glm_fast mla: the split kernel cannot get %zu bytes of shared memory - the one-pass "
                                 "attention instead\n", smem);
        }
    }
    int cap = 0;
    float* part = split_ok[dev] && kv_lora <= 512 && n_head <= 128 && getenv("MAYA_GLM_MLA_ATTN1") == nullptr
                      ? mla_part(dev, n_head, kv_lora, n_chunks, &cap)
                      : nullptr;
    // the take-two kernels on the decode's token path only (and under the bench's override), as dsa_score
    const bool path = token || g_mla2_set.load(std::memory_order_acquire);
    const MlaAttn2 t2 = path ? mla2_env_default(mla2_shape()) : MlaAttn2{};
    if (path && part != nullptr && cap >= n_chunks) note_kernel(g_mla2_seen, dev, "mla split attention", mla2_label(t2));
    if (part != nullptr && cap >= n_chunks && t2.on) {
        const size_t smem2 = (size_t) MLA_CHUNK * kv_lora * sizeof(uint16_t) + (size_t) t2.hpb * MLA_CHUNK * sizeof(float);
        const dim3 grid(n_chunks, (n_head + t2.hpb - 1) / t2.hpb);
        const bool xv = kv_lora == 512 && !lat_q8;
        // R16: the transposed read needs the score loop's 16 j steps to span the row exactly, so only kv_lora == 512
        // takes it (and not lat_q8, whose rows are dequantised on the fly).  XV is a TEMPLATE argument chosen on the
        // host: a runtime branch on the address form inside the kernel would make the compiler take one generic path
        // and cost 15% (R6).
#define MLA2_XV(H, L, V, X) mla_split2_kernel<H, L, V, X><<<grid, MLA2_THREADS, smem2, s>>>(q_abs, lat, cells, n_sel, n_head, qk_nope, kv_lora, part, lat_q8)
#define MLA2_SHAPE(H, L, V) do { if (xv) MLA2_XV(H, L, V, true); else MLA2_XV(H, L, V, false); } while (0)
#define MLA2_HPB(H) do { if (t2.lanes) { if (t2.vec) MLA2_SHAPE(H, true, true); else MLA2_SHAPE(H, true, false); } \
                         else { if (t2.vec) MLA2_SHAPE(H, false, true); else MLA2_SHAPE(H, false, false); } } while (0)
        if (t2.hpb == 64) MLA2_HPB(64);
        else if (t2.hpb == 32) MLA2_HPB(32);
        else MLA2_HPB(16);
#undef MLA2_HPB
#undef MLA2_SHAPE
#undef MLA2_XV
        if (t2.comb && n_chunks <= kMlaCombine2Max)
            mla_combine2_kernel<<<dim3(n_head, (kv_lora + 127) / 128), 128, 0, s>>>(part, n_chunks, n_head, kv_lora, ctx);
        else
            mla_combine_kernel<<<n_head, 256, 0, s>>>(part, n_chunks, n_head, kv_lora, ctx);
    } else if (part != nullptr && cap >= n_chunks) {
        mla_split_kernel<<<dim3(n_chunks, (n_head + MLA_HPB - 1) / MLA_HPB), 256, smem, s>>>(
            q_abs, lat, cells, n_sel, n_head, qk_nope, kv_lora, part, lat_q8);
        mla_combine_kernel<<<n_head, 256, 0, s>>>(part, n_chunks, n_head, kv_lora, ctx);
    } else {
        mla_attn_kernel<<<n_head, 256, ((size_t) kv_lora + n_sel) * sizeof(float), s>>>(q_abs, lat, cells, n_sel,
                                                                                        qk_nope, kv_lora, ctx, lat_q8);
    }
    launch_check("mla_attend");
    return true;
}

void mla(const float* q, const uint16_t* wk_b, const uint16_t* wv_b, const uint16_t* lat, const int* cells, int n_sel,
         int n_head, int qk_nope, int kv_lora, int v_head, void* out_q8_1, cudaStream_t s, bool lat_q8,
         const MlaMarks* marks, bool token) {
    const auto mark = [marks](const char* nm) {
        if (marks) marks->fn(marks->ctx, nm);
    };
    // scratch for q_abs and ctx (n_head * kv_lora each), per device
    static float* scratch[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (getenv("MAYA_GLM_MLA1") != nullptr || dev >= 16 || kv_lora % 32 || v_head % 32) {
        const size_t smem = ((size_t) qk_nope + 2 * kv_lora + v_head + n_sel) * sizeof(float);
        mla_kernel<<<n_head, 256, smem, s>>>(q, wk_b, wv_b, lat, cells, n_sel, qk_nope, kv_lora, v_head,
                                             (block_q8_1*) out_q8_1, lat_q8);
        launch_check("mla");
        mark("mla");
        return;
    }
    if (scratch[dev] == nullptr && cudaMalloc(&scratch[dev], (size_t) 2 * n_head * kv_lora * sizeof(float)) != cudaSuccess) {
        scratch[dev] = nullptr;
        cudaGetLastError();
        const size_t smem = ((size_t) qk_nope + 2 * kv_lora + v_head + n_sel) * sizeof(float);
        mla_kernel<<<n_head, 256, smem, s>>>(q, wk_b, wv_b, lat, cells, n_sel, qk_nope, kv_lora, v_head,
                                             (block_q8_1*) out_q8_1, lat_q8);
        launch_check("mla");
        mark("mla");
        return;
    }
    float* q_abs = scratch[dev];
    float* ctx = q_abs + (size_t) n_head * kv_lora;
    headwise_gemv_kernel<<<n_head * kv_lora / 32, 256, 0, s>>>(wk_b, q, kv_lora, qk_nope, q_abs, nullptr);
    mark("mla_q_abs");
    // the split attention: chunks of MLA_CHUNK cells, partials per (chunk, head), then the merge (mla_split_attend)
    mla_split_attend(q_abs, lat, cells, n_sel, n_head, qk_nope, kv_lora, ctx, s, lat_q8, token);
    mark("mla_attend");
    headwise_gemv_kernel<<<n_head * v_head / 32, 256, 0, s>>>(wv_b, ctx, v_head, kv_lora, nullptr,
                                                              (block_q8_1*) out_q8_1);
    launch_check("mla2");
    mark("mla_out");
}

void swiglu_q8(const float* gate, const float* up, float limit, int n, void* hq, cudaStream_t s) {
    swiglu_q8_kernel<<<(n + 255) / 256, 256, 0, s>>>(gate, up, limit, n, (block_q8_1*) hq);
    launch_check("swiglu_q8");
}

void moe_route(const float* logits, const float* bias, int n_expert, int k, float w_scale, bool norm_w, int layer,
               const float* x, int n_embd, const MoeDev& d, const float* sh_gate, const float* sh_up, float sh_limit,
               int n_ff_sh, void* sh_hq, cudaStream_t s, const float* pred_logits, const float* pred_bias,
               int max_prefetch, const float* ahead_logits, const float* const* ahead_bias, int n_ahead,
               int skip_from, unsigned long long cpu_plan, int promote_min, int pf_rank, int near_n, int win,
               unsigned int* scr_used, int win_n, int disk_skip_from, float disk_skip_w, float miss_skip_w,
               int win_rows, bool resident_ok, int norm_mode) {
    if (const char* why = moe_limits_error(n_embd, k, n_expert)) {   // glm-dsa: fail closed, never past x[kMaxEmbd]
        std::fprintf(stderr, "glm_fast moe_route: n_embd %d, k %d, n_expert %d refused: %s\n", n_embd, k, n_expert, why);
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (d.ring_stride != 0u && ring_stride_for(n_embd) > d.ring_stride) {   // a sized ring: never past its entry
        std::fprintf(stderr, "glm_fast moe_route: n_embd %d refused: wider than the routing ring's entries (%u B)\n",
                     n_embd, d.ring_stride);
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    RouteArgs a{logits, bias, n_expert, k, w_scale, norm_w ? 1 : 0, layer, x, n_embd, d,
                sh_gate, sh_up, sh_limit, n_ff_sh, (block_q8_1*) sh_hq, pred_logits, pred_bias, max_prefetch,
                ahead_logits, {}, 0, skip_from, d.cpu_seq != nullptr ? cpu_plan : 0ull, promote_min,
                pf_rank > 0 ? pf_rank : k, std::max(0, std::min(near_n, std::min(16, n_expert - k))), win, scr_used,
                g_skip, win_n, disk_skip_from, disk_skip_w, miss_skip_w, win_rows};
    static const float affinity = [] {
        const char* v = getenv("MAYA_GLM_ROUTE_AFFINITY");
        return v ? std::max(0.0f, (float) std::atof(v)) : 0.0f;
    }();
    a.affinity = affinity;
    a.norm_mode = norm_mode;   // glm-dsa B5.1
    a.rand_seed = glmd::random_routing_seed();   // glm-dsa B15.7 (0 unless MAYA_GLM_RANDOM_ROUTING=1)
    // MAYA_GLM_RESIDENT_SKIP_W / MAYA_GLM_RESIDENT_TOPK (changes the answers; Turbo): read once; 0 = off
    static const float res_w = [] {
        const char* v = getenv("MAYA_GLM_RESIDENT_SKIP_W");
        return v ? std::max(0.0f, std::min(0.9f, (float) std::atof(v))) : 0.0f;
    }();
    static const int res_k = [] {
        const char* v = getenv("MAYA_GLM_RESIDENT_TOPK");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    a.res_w = resident_ok ? res_w : 0.0f;
    a.res_k = resident_ok ? res_k : 0;
    // MAYA_GLM_ROUTE_RANK=0: the selections by topk_warp's serial rounds again (A/B); topk_rank needs whole warps of
    // experts that one block's threads cover and at most 8 picks
    static const bool rank_on = [] {
        const char* v = getenv("MAYA_GLM_ROUTE_RANK");
        return v == nullptr || std::atoi(v) != 0;
    }();
    a.rank_sel = rank_on && n_expert % 32 == 0 && n_expert <= ROUTE_THREADS && k <= 8 ? 1 : 0;
    // MAYA_GLM_ROUTE_FAST=0: the route kernel's old order of reads and writes (A/B; the same plan and request)
    static const int route_fast = [] {
        const char* v = getenv("MAYA_GLM_ROUTE_FAST");
        return v == nullptr || std::atoi(v) != 0 ? 1 : 0;
    }();
    // MAYA_GLM_ROUTE_SELFX=0: the normalisation's fmax back as it was (A/B).  fmax on DOUBLES measured 110 ticks
    // of a route here (R68: 237 -> 127 for the whole divide region); a compare-select takes the same double, so
    // 1.0/x is the same bit for bit - this is a cheaper way to write the same value, not a different value.
    static const bool selfx = [] {
        const char* v = getenv("MAYA_GLM_ROUTE_SELFX");
        return v == nullptr || std::atoi(v) != 0;
    }();
    a.fast = route_fast && k <= 8 ? 1 : 0;
    a.selfx = selfx ? 1 : 0;
    {   // R69: the x write, only where the host can read it back (=1 restores the old unconditional write)
        const char* xw = getenv("MAYA_GLM_ROUTE_XW");
        a.xw = xw != nullptr ? std::atoi(xw) : 2;
        a.host_may_answer = (cpu_plan != 0ull || d.helper_owned != nullptr) ? 1 : 0;
    }
    // MAYA_GLM_ROUTE_PROF=1 (measurement): the route kernel's phases in cycles, averaged and printed at exit
    static unsigned long long* prof_h = [] {
        unsigned long long* p = nullptr;
        if (getenv("MAYA_GLM_ROUTE_PROF") == nullptr) return p;
        if (cudaHostAlloc((void**) &p, 16 * sizeof(unsigned long long), cudaHostAllocMapped) != cudaSuccess) {
            cudaGetLastError();
            return (unsigned long long*) nullptr;
        }
        for (int i = 0; i < 16; ++i) p[i] = 0ull;
        std::atexit([] {
            const char* names[] = {"sigmoid", "top k", "near/pred/table", "counts", "plan (thread 0)", "plan out + x",
                                   "request head", "head to host", "seq published"};
            const unsigned long long n = prof_h[15] > 0 ? prof_h[15] : 1;
            std::fprintf(stderr, "glm route prof: %llu routes, cycles from the kernel's start (block 0):", prof_h[15]);
            for (int i = 0; i < 9; ++i) std::fprintf(stderr, " | %s %.0f", names[i], (double) prof_h[i] / (double) n);
            const char* sub[] = {"sum", "lane picks", "entries", "prefetch + seq"};
            std::fprintf(stderr, "\nglm route prof: thread 0's plan, cycles a phase:");
            for (int i = 0; i < 4; ++i) std::fprintf(stderr, " | %s %.0f", sub[i], (double) prof_h[9 + i] / (double) n);
            std::fprintf(stderr, "\n");
            // R68_PROF: the same window split by who did it - warp 0, thread 0, then the barrier and the
            // profiler's own host-mapped atomics (which are inside the window and are not kernel work)
            const double w0 = (double) prof_h[13] / (double) n;   // (prof_h[14] is stamped too; the difference is the line above)
            const double t0plan = (double) (prof_h[9] + prof_h[10] + prof_h[11] + prof_h[12]) / (double) n;
            const double planwin = (double) prof_h[4] / (double) n - (double) prof_h[3] / (double) n;
            std::fprintf(stderr, "glm route prof: the plan window split (counts -> plan): warp0sum %.0f | "
                                 "thread0 plan %.0f | barrier + marks %.0f | window %.0f\n",
                         w0 - (double) prof_h[3] / (double) n, t0plan, planwin - (w0 - (double) prof_h[3] / (double) n) - t0plan,
                         planwin);
        });
        return p;
    }();
    if (prof_h != nullptr) {
        unsigned long long* d = nullptr;
        if (cudaHostGetDevicePointer((void**) &d, (void*) prof_h, 0) == cudaSuccess) a.prof = d;
        else cudaGetLastError();
    }
    if (ahead_logits != nullptr && ahead_bias != nullptr && n_expert <= 512) {
        a.n_ahead = std::min(n_ahead, kAhead);
        for (int i = 0; i < a.n_ahead; ++i) a.ahead_bias[i] = ahead_bias[i];
    }
    const int blocks = 1 + (n_ff_sh + ROUTE_THREADS - 1) / ROUTE_THREADS;
    // the glm-dsa instance only for what needs it (the HF normalisation, a bench seed); Maya's route: v1.1.56's kernel
    if (r67_dead() & 4) { launch_check("moe_route"); return; }
    if (a.norm_mode != kRouteNormClamp || a.rand_seed != 0ull) moe_route_kernel<true><<<blocks, ROUTE_THREADS, 0, s>>>(a);
    else moe_route_kernel<false><<<blocks, ROUTE_THREADS, 0, s>>>(a);
    launch_check("moe_route");
}

void moe_wait(const MoeDev& d, int n_embd, cudaStream_t s) {
    if (n_embd <= 0 || n_embd > kMaxEmbd) {
        shape_refused("moe_wait", n_embd);
        return;
    }
    moe_wait_kernel<<<1, 256, 0, s>>>(d, n_embd);
    launch_check("moe_wait");
}

void moe_cpu_wait_streams(const MoeDev& d, int n_embd, const float* post, float* R, int hc, cudaStream_t s) {
    if (d.cpu_seq == nullptr) return;
    moe_cpu_wait_streams_kernel<<<1, 1024, 0, s>>>(d, n_embd, post, R, hc);
    launch_check("moe_cpu_wait_streams");
}

void moe_cpu_wait(const MoeDev& d, int n_embd, float* out, cudaStream_t s) {
    if (d.cpu_seq == nullptr) return;
    if (n_embd <= 0 || n_embd > kMaxEmbd) {
        shape_refused("moe_cpu_wait", n_embd);
        return;
    }
    moe_cpu_wait_kernel<<<1, 256, 0, s>>>(d, n_embd, out);
    launch_check("moe_cpu_wait");
}

void moe_prefetch(const MoeDev& d, size_t blob_bytes, cudaStream_t s) {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 80;
    }
    // half the SMs: it runs beside the main stream's kernels.  MAYA_GLM_PREFETCH_BLOCKS=<n>: n blocks instead - a
    // PCIe pull needs few SMs to keep the link busy, and every SM it holds is one the main stream's kernels wait for
    static const int blocks_start = [] {   // glm-dsa request knobs: the start value
        const char* v = getenv("MAYA_GLM_PREFETCH_BLOCKS");
        return v != nullptr ? std::max(1, std::atoi(v)) : 0;
    }();
    const int blocks_env = strata::core::glmknob::get(strata::core::glmknob::PrefetchBlocks,
                                                      blocks_start);   // glm-dsa request knobs: GEN prefetch_blocks=
    moe_prefetch_kernel<<<blocks_env > 0 ? blocks_env : std::max(1, sms / 2), 256, 0, s>>>(d, (blob_bytes + 15) / 16);
    launch_check("moe_prefetch");
}

__global__ void moe_pf_need_kernel(const int* pf_n, const unsigned int* seq, unsigned int* need) {
    *need = *pf_n > 0 ? *seq : 0u;
}

__global__ void moe_pf_wait_kernel(const unsigned int* need, const unsigned int* flag) {
    const unsigned int n = *(volatile const unsigned int*) need;
    if (n == 0u) return;
    for (long long i = 0; i < (1ll << 27); ++i) {
        if ((int) (*(volatile const unsigned int*) flag - n) >= 0) return;
#if !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA)) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700   // (Pascal: no __nanosleep, a plain spin)
        __nanosleep(200);
#endif
    }
}

void moe_pf_need(const MoeDev& d, unsigned int* need, cudaStream_t s) {
    moe_pf_need_kernel<<<1, 1, 0, s>>>(d.pf_n, d.seq, need);
    launch_check("moe_pf_need");
}

void moe_pf_wait(const unsigned int* need, const unsigned int* flag, cudaStream_t s) {
    moe_pf_wait_kernel<<<1, 1, 0, s>>>(need, flag);
    launch_check("moe_pf_wait");
}

void moe_fetch(const MoeDev& d, int k, size_t blob_bytes, cudaStream_t s) {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 80;
    }
    moe_fetch_kernel<<<sms, 256, 0, s>>>(d, k, (blob_bytes + 15) / 16);
    launch_check("moe_fetch");
}

void moe_wait_fetch(const MoeDev& d, int n_embd, int k, size_t blob_bytes, cudaStream_t s) {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 80;
    }
    moe_wait_fetch_kernel<<<sms, 256, 0, s>>>(d, n_embd, k, (blob_bytes + 15) / 16);
    launch_check("moe_wait_fetch");
}

void moe_cpu_wait_rows(const CpuWaitRows& w, int n, int n_embd, cudaStream_t s) {
    if (n < 1 || n > kMaxMvNt) return;
    moe_cpu_wait_rows_kernel<<<n, 256, 0, s>>>(w, n_embd);
    launch_check("moe_cpu_wait_rows");
}

#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
namespace {
// Limit automatic dispatch to the measured decode geometry and RDNA3/3.5
// targets (plus opt-in gfx906 when allow_gfx906 is set via MAYA_GLM_GU22_TUNED=1).
// RDNA4 and all other shapes retain the original expert kernels.
bool rdna3_expert_device(bool allow_gfx1151 = true, bool allow_gfx906 = false) {
    static const bool legacy = [] {
        const char* v = std::getenv("MAYA_HIP_EXPERTS_LEGACY");
        return v && v[0] == '1';
    }();
    if (legacy) return false;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local bool gfx1100 = false;
    static thread_local bool gfx1151 = false;
    static thread_local bool gfx120x = false;
    static thread_local bool gfx906 = false;
    if (cached_device != device) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) return false;
#if defined(STRATA_USE_MUSA)
        // MUSA has no gfx arch string - the compat layer maps gcnArchName onto the card's name, so every one of the
        // four tests below is false and the tuned expert kernels (LUT codebook in shared memory, DIRECT signs, 16
        // rows a block) never ran: the MoE was 43% of a decode token on the slow path.  The tuned kernels are the
        // 32-lane in-flight-load ones these cards want, so the gate answers yes unless MAYA_GLM_MUSA_EXPERTS=0.
        const char* off = std::getenv("MAYA_GLM_MUSA_EXPERTS");
        const bool on = off == nullptr || off[0] != '0';
        gfx1100 = on;
        gfx1151 = false;
        gfx120x = false;
        gfx906 = false;
#else
        gfx1100 = std::strncmp(prop.gcnArchName, "gfx1100", 7) == 0;
        gfx1151 = std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0;
        gfx120x = std::strncmp(prop.gcnArchName, "gfx120", 6) == 0;
        gfx906 = std::strncmp(prop.gcnArchName, "gfx906", 6) == 0;
#endif
        cached_device = device;
    }
    return gfx1100 || gfx120x || (allow_gfx1151 && gfx1151) || (allow_gfx906 && gfx906);
}
// IQ2_S gate/up (Maya-M's) on IQ2_XXS's tuned path above - opt-in (MAYA_GLM_GU22_TUNED=1) until it is measured end
// to end: the expert bench's sweep (--exact, gu22/down18) found it bit-identical to the original kernel on gfx1100 and
// gfx1151 and 1.34-1.43x (gfx1100, device memory) / 1.12x (gfx1151, pinned host memory) faster at 4-8 experts a call
bool gu22_tuned() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_GU22_TUNED");
        return v && v[0] == '1';
    }();
    return on;
}
// R1: the routed experts' DOWN launch for the K-quant / IQ4_XS expert types.  On the shipped path only type 16
// (IQ2_XXS) and 22 (IQ2_S) reach the tuned kernel; every other type - which is every expert of Maya-L (34 of 42
// layers are IQ4_XS down, 8 are Q5_K) - falls through to moe_down_kernel with DOWN_ROWS = 4: four output rows a
// block, one activation load per call for all four, and 1024 blocks.  The bytes are the same; the block count is
// what differs, and on this part the narrow grid is what leaves the memory pipe idle (the ledger reads 20.3 GB/s
// for moe_down type 23 against 215 GB/s for a dense Q6_K GEMV on the same card).  MAYA_GLM_DN_ROWS sets the rows a
// block (1, 2, 4; unset = 1, the measured best; 4 = the path this shipped with).  Each row's dot is the same dw<T>
// calls in the same order with the same activation blocks, so the sums are bit-identical whatever the row count.
int dn_rows() {
    static const int r = [] {
        const char* v = std::getenv("MAYA_GLM_DN_ROWS");
        const int n = v != nullptr ? std::atoi(v) : 1;   // R1: 1 row a block measured fastest (was 4)
        return (n == 1 || n == 2 || n == 4) ? n : 1;
    }();
    return r;
}
// R74: the half of R73's C2 lever that lives in the gate/up dispatch - the packed sign expansion fetched from the
// 128-entry shared-memory table the kernel already knows how to fill (load_signs<TG>, the LUT && !DIRECT branch)
// instead of recomputed by direct_signs per k0.  R73 measured 1.183x at the engine's own geometry, 0/16384
// elementwise difference; this switch is what lets that be re-measured on the real engine, because the production
// launch's 6th template argument is DIRECT=true and flipping it also turns on the LUT-side branch's LDS fill.
// MAYA_GLM_GU_SIGNS: 0 = DIRECT=true for both types (the shipped path, A/B); unset or 1 = the LDS table for IQ2_XXS
// (T=16) only, which is the arm R74 measured end to end; 2 = the LDS table for IQ2_S (T=22) too, which is compiled
// but was NOT measured this round - that type only reaches the tuned path under MAYA_GLM_GU22_TUNED=1, so it keeps
// the shipped DIRECT setting by default rather than shipping an unmeasured kernel.
int gu_signs_lds(int type) {
    static const int mode = [] {
        const char* v = std::getenv("MAYA_GLM_GU_SIGNS");
        return v != nullptr ? std::atoi(v) : 1;
    }();
    if (mode == 0) return 0;
    if (mode >= 2) return 1;
    return type == 16 ? 1 : 0;
}
// Which kernel IQ2_S gate/up ran, once per device and call path (0 the token path, 1 the window's multi-token launch):
// the engine's own record that MAYA_GLM_GU22_TUNED reached the dispatch - or did not
void note_gu22(bool tuned, int path) {
    static std::atomic<unsigned> seen{0};
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return;
    const unsigned bit = 1u << (dev * 2 + path);
    if (seen.fetch_or(bit) & bit) return;
    std::fprintf(stderr, "glm experts: CUDA%d IQ2_S gate/up on the %s kernel (%s)\n", dev, tuned ? "tuned RDNA" : "original",
                 path ? "multi-token launch" : "token path");
}
// R3: IQ3_S's gate/up sign expansion through a 256-entry shared table instead of hip_fast_signs' four multiplies.
// Measured 99.6 -> 110.0 GB/s on the isolated kernel at the engine's geometry (/tmp/gusign.mu).  MAYA_GLM_GU_SIGNS=0
// is the A/B against the shipped direct form.
bool gu_sign_tab() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_GU_SIGNS");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}
// R6: stage gate/up's activation in shared memory on MUSA.  A block at NW=32 is 1024 threads and all 32 of its
// warps re-read the same 4.6 KB of q8_1 from global (144 KB a block against the 1760 KB of weights it is there to
// read).  The engine's GLMF_SM60 path does this already; GLMF_SM60 is 0 on MUSA.
// Measured on a replica of this kernel's own XV carrier: shipped 0.588 -> staged 0.568 ms (+3.4%), bit-identical
// on all 65536 pre-quantisation sums - but ONLY when the stage is a compile-time constant.  The same change behind
// a run-time `if` is 0.678 ms (-15%): the branch leaves xg's address space unknown and the loads go generic.
// So the switch is a template parameter here, not a kernel argument.  MAYA_GLM_GU_STAGE=0 is the A/B.
bool musa_gu_stage() {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_GU_STAGE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
#else
    return false;
#endif
}
// R3: the routed gate/up launch's block width for IQ3_S (type 21).  NW=32 (the shipped value) is 1024 threads a
// block, which on this part is one block a SM (regsPerBlock 131072); NW=16 is 512, two a SM.  The block's rows all
// wait on one 8-byte device read (d.plan_ptr[ei]) before any address exists, so the second resident block is what
// hides it.  Same 32 rows a block, same dot order - the sums are bit-identical either way.
bool gu_nw16() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_GU_NW");
        return v != nullptr && std::atoi(v) == 16;
    }();
    return on;
}
// R45: the gate/up block shape and k unroll under test, 0 (unset) is the shipped dispatch.
//   1 = NW=32 (1024 threads, 32+32 rows, 112.6 KB a block; the shipped shape), 2 groups in flight
//   2 = NW=16 (512 threads, the same 32+32 rows, RPW=2), sign table, 2 groups in flight
//   3 = NW=16, sign table, shipped k loop (separates the 512-thread shape from the unroll)
//   4 = NW=16 with the shipped direct sign expansion, shipped k loop (what MAYA_GLM_GU_NW=16 runs)
//   5 = NW=16, direct signs, 2 groups in flight
// The 118.2 GB/s probe shape (16+16 rows = 55 KB) is not reachable from here: GU_ROWS is one q8_1 activation block
// and q8_1_store_warp needs all 32 of its values in one warp, so a 16-row block would have to hand its rows to a
// second quantising pass.  Modes 1-5 are the same two knobs at the engine's own 32-row block.
int gu_r45_mode() {
    static const int mode = [] {
        const char* v = std::getenv("MAYA_GLM_R45_GU");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return mode;
}
bool gu_r45_stab16() { const int m = gu_r45_mode(); return m == 2 || m == 3; }
// Splitting shared down removes its dynamic type switch from routed gate/up's
// register budget. The routed grid keeps exactly the original dot/reduction order.
#ifdef STRATA_USE_MUSA
__global__ void __launch_bounds__(32 * 32)
moe_gate_up_iq3s_musa_kernel(MoeDev d, int k, int n_embd, int n_ff, float limit,
                             const block_q8_1* __restrict__ xq, block_q8_1* __restrict__ hq,
                             const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
    const int ei = blockIdx.y, chunk = blockIdx.x;
    if (ei >= k) return;
    const unsigned long long ptr = d.plan_ptr[ei];
    if (ptr == 0ull) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ uint32_t s_tab[512];
    __shared__ uint2 s_stab2[256];
    __shared__ unsigned s_wu[128 * 8];
    __shared__ float s_xd[128];
    __shared__ int s_sw[128];
    __shared__ float sg[GU_ROWS], su[GU_ROWS];

    load_tab<21>(s_tab);
    if (tid < 256) {
        const uint4 sf = hip_fast_signs((unsigned) tid, false);
        s_stab2[tid] = make_uint2((sf.x & 0x1F1F1F1Fu) ^ 0x10101010u,
                                  (sf.z & 0x1F1F1F1Fu) ^ 0x10101010u);
    }
    if (tid < 128) {
        const block_q8_1* xb = xq + tid;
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
    const size_t rb = (size_t) (n_embd / 256) * sizeof(block_iq3_s);
    const int r = chunk * GU_ROWS + warp;
    const uint8_t* __restrict__ rg = blob + (size_t) r * rb;
    const uint8_t* __restrict__ ru = blob + (size_t) (n_ff + r) * rb;

    auto dot_row = [&](const uint8_t* __restrict__ row) -> float {
        float acc = 0.0f;
        for (int kk = lane; kk < 128; kk += 32) {
            const int kbx = kk >> 3, iqs = 2 * (kk & 7);
            const block_iq3_s* bq3 = (const block_iq3_s*) row + kbx;
            const uint32_t q0 = (uint32_t) get_int_b2_merged(bq3->qs, iqs);
            const uint32_t q1 = (uint32_t) get_int_b2_merged(bq3->qs, iqs + 1);
            const uint32_t qh = bq3->qh[iqs >> 1];
            const uint32_t sp = (uint32_t) get_int_b2_merged(bq3->signs, iqs >> 1);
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
        return warp_sum(acc);
    };

    const float s0 = dot_row(rg);
    const float s1 = dot_row(ru);
    if (lane == 0) { sg[warp] = s0; su[warp] = s1; }
    __syncthreads();
    if (warp == 0) {
        const float g = fminf(sg[lane], limit);
        const float u = fminf(fmaxf(su[lane], -limit), limit);
        q8_1_store_warp((g / (1.0f + expf(-g))) * u, hq + (size_t) ei * (n_ff / 32) + chunk, lane);
    }
}

__global__ void __launch_bounds__(256) iq3_expand_136_kernel(const block_iq3_s* __restrict__ src,
                                                             block_iq3s_exp4* __restrict__ dst, int nb) {
    __shared__ uint32_t s_grid[512];
    load_tab<21>(s_grid);
    __syncthreads();
    const int sb = (int) blockIdx.x * 8 + (int) (threadIdx.x >> 5);
    if (sb >= nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const block_iq3_s& x = src[sb];
    block_iq3s_exp4& y = dst[sb];
    if (lane == 0) {
        y.d = x.d;
        y.pad = 0;
        *(uint32_t*) y.scales = *(const uint32_t*) x.scales;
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
    ((uint32_t*) (y.qs + 16 * g))[p] = word;
}

__global__ void __launch_bounds__(1024)
moe_gate_up_exp4_u32_kernel(MoeDev d, int k, int n_embd, int n_ff, float limit,
                            const block_q8_1* __restrict__ xq, block_q8_1* __restrict__ hq,
                            const uint8_t* __restrict__ gbase = nullptr) {
    if (d.skip != nullptr && *d.skip) return;
    const int ei = (int) blockIdx.y, chunk = (int) blockIdx.x;
    if (ei >= k) return;
    const unsigned long long ptr = d.plan_ptr[ei];
    if (ptr == 0ull) return;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ unsigned s_wu[128 * 8];
    __shared__ float s_xd[128];
    __shared__ int s_sw[128];
    __shared__ float sg[GU_ROWS], su[GU_ROWS];

    if (tid < 128) {
        const block_q8_1* xb = xq + tid;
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
    const size_t rb = (size_t) (n_embd / 256) * sizeof(block_iq3s_exp4);
    const int r = chunk * GU_ROWS + warp;
    const uint8_t* __restrict__ rg = blob + (size_t) r * rb;
    const uint8_t* __restrict__ ru = blob + (size_t) (n_ff + r) * rb;

    auto dot_row = [&](const uint8_t* __restrict__ row) -> float {
        float acc = 0.0f;
        for (int kk = lane; kk < 128; kk += 32) {
            const int kbx = kk >> 3, g = kk & 7;
            const block_iq3s_exp4* blk = (const block_iq3s_exp4*) row + kbx;
            const uint4 q4 = *(const uint4*) (blk->qs + 16 * g);
            const unsigned* wu = s_wu + kk * 8;
            unsigned snw = 0u, sn4 = 0u;
            unsigned n0 = q4.x & 0x0F0F0F0Fu, n1 = (q4.x >> 4) & 0x0F0F0F0Fu;
            snw = __dp4a(n0, wu[0], snw); snw = __dp4a(n1, wu[1], snw); sn4 += n0 + n1;
            n0 = q4.y & 0x0F0F0F0Fu; n1 = (q4.y >> 4) & 0x0F0F0F0Fu;
            snw = __dp4a(n0, wu[2], snw); snw = __dp4a(n1, wu[3], snw); sn4 += n0 + n1;
            n0 = q4.z & 0x0F0F0F0Fu; n1 = (q4.z >> 4) & 0x0F0F0F0Fu;
            snw = __dp4a(n0, wu[4], snw); snw = __dp4a(n1, wu[5], snw); sn4 += n0 + n1;
            n0 = q4.w & 0x0F0F0F0Fu; n1 = (q4.w >> 4) & 0x0F0F0F0Fu;
            snw = __dp4a(n0, wu[6], snw); snw = __dp4a(n1, wu[7], snw); sn4 += n0 + n1;
            const unsigned sn = __dp4a(sn4, 0x01010101u, 0u);
            int sumi = 2 * (int) snw - 256 * (int) sn - 15 * s_sw[kk] + 61440;
            sumi *= 1 + 2 * ((blk->scales[g >> 1] >> ((g & 1) * 4)) & 0x0F);
            acc += __half2float(blk->d) * s_xd[kk] * sumi;
        }
        return warp_sum(acc);
    };

    const float s0 = dot_row(rg);
    const float s1 = dot_row(ru);
    if (lane == 0) { sg[warp] = s0; su[warp] = s1; }
    __syncthreads();
    if (warp == 0) {
        const float g = fminf(sg[lane], limit);
        const float u = fminf(fmaxf(su[lane], -limit), limit);
        q8_1_store_warp((g / (1.0f + expf(-g))) * u, hq + (size_t) ei * (n_ff / 32) + chunk, lane);
    }
}
#endif
__global__ void __launch_bounds__(256) rdna_shared_down_kernel(const uint8_t* weights, int type,
                                                         const block_q8_1* h, int n_in,
                                                         int n_out, float* out) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + wave;
    if (row < n_out) {
        const float v = any_row_dot(type, weights, row, h, nullptr, n_in, lane);
        if (lane == 0) out[row] = v;
    }
}
template<int T, int NW, bool GLOBAL = false, bool LUT = true, bool SPLIT = false,
         bool DIRECT = false, bool WIDE = false, int MINWAVES = 0, int KU = 1>
void launch_expert_gu(const MoeDev& d, int k, int n_embd, int n_ff, float limit, const void* xq, void* hq,
               const void* sh_down, int sh_type, const void* sh_hq, int n_ff_sh, float* sh_out, cudaStream_t s) {
    const bool shared = sh_down && sh_out;
    const dim3 grid(n_ff / GU_ROWS, k + (shared && !SPLIT ? 1 : 0));
    // R6: IQ3_S at NW=32 (the decode path) can stage the activation; every other instantiation is the shipped
    // program, byte for byte.  The SPLIT tail below runs for BOTH arms - the first cut of this patch returned
    // early and silently skipped the shared expert's down projection (acceptance 241 -> 60 drafts).
    // R45: the NW=16 arm used to fall back to the direct sign expansion (hip_fast_signs' four multiplies) while
    // NW=32 read the shared table; the table is the same function of the same sign byte (R3), so mode 2/3 turns it on
    // for NW=16 as well - that is the only way to compare the two shapes on the same sign expansion.
    const int stab = (T == 21 && (NW == 32 || gu_r45_stab16())) ? (int) gu_sign_tab() : 0;
    const bool stg = (T == 21 && NW == 32) && musa_gu_stage();
    if constexpr (T == 21 && NW == 32) {
        const bool use_exp = d.exp_ptr != nullptr;
#ifdef STRATA_USE_MUSA
        if constexpr (SPLIT) {
            if (stab && !use_exp && n_embd == 4096) {
                moe_gate_up_iq3s_musa_kernel<<<grid, NW * 32, 0, s>>>(
                    d, k, n_embd, n_ff, limit, (const block_q8_1*) xq, (block_q8_1*) hq);
                goto gu_after_launch;
            }
        }
#endif
        if (stg) {
            if (use_exp)
                moe_gate_up_kernel<T, NW, LUT, GLOBAL, SPLIT, DIRECT, WIDE, MINWAVES, false, true, KU, true><<<grid, NW * 32, 0, s>>>(
                    d, shared ? k : k + 1, n_embd, n_ff, limit, (const block_q8_1*) xq, (block_q8_1*) hq,
                    (const uint8_t*) sh_down, sh_type, (const block_q8_1*) sh_hq, n_ff_sh, sh_out, stab);
            else
                moe_gate_up_kernel<T, NW, LUT, GLOBAL, SPLIT, DIRECT, WIDE, MINWAVES, false, true, KU, false><<<grid, NW * 32, 0, s>>>(
                    d, shared ? k : k + 1, n_embd, n_ff, limit, (const block_q8_1*) xq, (block_q8_1*) hq,
                    (const uint8_t*) sh_down, sh_type, (const block_q8_1*) sh_hq, n_ff_sh, sh_out, stab);
        } else {
            if (use_exp)
                moe_gate_up_kernel<T, NW, LUT, GLOBAL, SPLIT, DIRECT, WIDE, MINWAVES, false, false, KU, true><<<grid, NW * 32, 0, s>>>(
                    d, shared ? k : k + 1, n_embd, n_ff, limit, (const block_q8_1*) xq, (block_q8_1*) hq,
                    (const uint8_t*) sh_down, sh_type, (const block_q8_1*) sh_hq, n_ff_sh, sh_out, stab);
            else
                moe_gate_up_kernel<T, NW, LUT, GLOBAL, SPLIT, DIRECT, WIDE, MINWAVES, false, false, KU, false><<<grid, NW * 32, 0, s>>>(
                    d, shared ? k : k + 1, n_embd, n_ff, limit, (const block_q8_1*) xq, (block_q8_1*) hq,
                    (const uint8_t*) sh_down, sh_type, (const block_q8_1*) sh_hq, n_ff_sh, sh_out, stab);
        }
    } else {
        moe_gate_up_kernel<T, NW, LUT, GLOBAL, SPLIT, DIRECT, WIDE, MINWAVES, false, false, KU><<<grid, NW * 32, 0, s>>>(
            d, shared ? k : k + 1, n_embd, n_ff, limit, (const block_q8_1*) xq, (block_q8_1*) hq,
            (const uint8_t*) sh_down, sh_type, (const block_q8_1*) sh_hq, n_ff_sh, sh_out, stab);
    }
#ifdef STRATA_USE_MUSA
gu_after_launch:
#endif
    {   // R51: this template's own launches - the gate/up grid, then the shared expert's down in its own tail
        const double gu_b = (double) row_bytes(T, n_embd) * 2.0 * (double) n_ff * (double) std::max(0, k);
        if constexpr (SPLIT) {
            stage_ledger_tev(s, T, gu_b);
        } else if (shared) {
            stage_ledger_tevm(s, T, gu_b, sh_type, (double) row_bytes(sh_type, n_ff_sh) * (double) n_embd);
        } else {
            stage_ledger_tev(s, T, gu_b);
        }
    }
    if constexpr (SPLIT) {
        if (shared) {
            rdna_shared_down_kernel<<<(n_embd + 7) / 8, 256, 0, s>>>(
                (const uint8_t*) sh_down, sh_type, (const block_q8_1*) sh_hq, n_ff_sh, n_embd, sh_out);
            stage_ledger_tev(s, sh_type, (double) row_bytes(sh_type, n_ff_sh) * (double) n_embd);
        }
    }
}
template<int T, int NR, bool GLOBAL = false, bool LUT = true, bool DIRECT = false, bool WIDE = false>
void launch_expert_down(const MoeDev& d, int k, int n_embd, int n_ff, size_t off, const void* hq,
               const float* sh, float* out, cudaStream_t s) {
    moe_down_kernel<T, NR, LUT, GLOBAL, DIRECT, WIDE><<<n_embd / NR, 256, 0, s>>>(d, k, n_embd, n_ff, off,
        (const block_q8_1*) hq, sh, out);
}
} // namespace
#endif

namespace {
// one counter a reason, so an "on" run that fell back everywhere cannot be read as a test of the dense path
std::atomic<uint64_t> q6stats[9]{};
}   // 0 requested, 1 taken, 2 format, 3 shape, 4 scratch, 5 plan, 6 shared, 7 unsafe, 8 shared type

bool q6_dense_gu_enabled() {
    const char* v=std::getenv("MAYA_GLM_Q6_DENSE_GU");return v && std::atoi(v)==1;
}
Q6DenseStats q6_dense_stats() {
    Q6DenseStats v;
    v.requested=q6stats[0].load();v.taken=q6stats[1].load();v.format=q6stats[2].load();v.shape=q6stats[3].load();
    v.scratch=q6stats[4].load();v.plan=q6stats[5].load();v.shared=q6stats[6].load();v.unsafe=q6stats[7].load();
    v.shared_type=q6stats[8].load();return v;
}
bool iq3_expand(const void* src, void* dst, size_t n_blocks, cudaStream_t s) {
    const int nb = (int) n_blocks;
    if (nb <= 0) return true;
    iq3_expand_kernel<<<(nb + 255) / 256, 256, 0, s>>>((const uint8_t*) src, (uint8_t*) dst, nb);
    return cudaGetLastError() == cudaSuccess;
}
bool iq3_expand_136(const void* src, void* dst, size_t n_blocks, cudaStream_t s) {
#ifdef STRATA_USE_MUSA
    const int nb = (int) n_blocks;
    if (nb <= 0) return true;
    iq3_expand_136_kernel<<<(nb + 7) / 8, 256, 0, s>>>((const block_iq3_s*) src, (block_iq3s_exp4*) dst, nb);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) src; (void) dst; (void) n_blocks; (void) s;
    return false;
#endif
}
bool q6k_to_u8_288(const void* src, void* dst, size_t n_blocks, cudaStream_t s) {
#ifdef STRATA_USE_MUSA
    if (n_blocks == 0) return true;
    const size_t thr = n_blocks * 32u;
    q6k_to_u8_288_kernel<<<(unsigned) ((thr + 255u) / 256u), 256, 0, s>>>(
        (const block_q6_K*) src, (block_q6_u8_288*) dst, (int64_t) n_blocks);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) src; (void) dst; (void) n_blocks; (void) s;
    return false;
#endif
}

void moe_gate_up(int gu_type, const MoeDev& d_in, int k, int n_embd, int n_ff, float limit, const void* xq, void* hq,
                 const void* sh_down, int sh_type, const void* sh_hq, int n_ff_sh, float* sh_out, cudaStream_t s) {
    MoeDev d = d_in;
    d.skip = g_skip;
#if defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA)
    int q6reason=-1;
    if (q6_dense_gu_enabled()) {
        ++q6stats[0];
        q6reason=1;
        if (gu_type!=14) q6reason=2;   // the dense entry is a Q6_K one
        else if (n_embd!=4096 || n_ff!=2048 || k<1 || k>8) q6reason=3;
        else if (d.q6_unsafe) q6reason=7;
        else if (!d.q6_gu) q6reason=4;
        else if (!d.plan_ptr) q6reason=5;
        else if (sh_down || sh_out) {
            // the entry now computes the shared expert's down itself, with the same inputs the fused tail takes;
            // its rows must be whole 256-value blocks.  Q8_0 alone: that is the shared experts' type in these
            // models, and no other shared type has a measured case to be compared against.
            if (!sh_down || !sh_out || !sh_hq || n_ff_sh<=0 || n_ff_sh%256!=0) q6reason=6;
            else if (sh_type!=8) q6reason=8;
        }
        ++q6stats[q6reason];
    }
    if (q6reason==1) {
        if (sh_down && sh_out) {
            MvBatch b{};b.n=1;b.skip=d.skip;
            b.j[0].w=sh_down;b.j[0].xq=sh_hq;b.j[0].y=sh_out;b.j[0].type=sh_type;
            b.j[0].n_in=n_ff_sh;b.j[0].n_out=n_embd;
            b.blk_end[0]=(n_embd+MV_ROWS-1)/MV_ROWS;
            mv_kernel_t<8><<<b.blk_end[0],256,0,s>>>(b);
        }
        stage_ledger_note(14, 1, n_embd, 2 * n_ff, (uint64_t) k);
        stage_ledger_tbegin(s);
        q6_plan_dense_kernel<<<dim3(256,k),256,0,s>>>(d,(const block_q8_1*)xq);
        q6_plan_post_kernel<<<dim3(8,k),256,0,s>>>(d,limit,(block_q8_1*)hq);
        launch_check("q6_plan_dense_gu");
        return;
    }
#endif
    // the ledger: the routed experts' gate and up rows (the shared down, when fused here, its own)
    stage_ledger_note(gu_type, 1, n_embd, 2 * n_ff, (uint64_t) std::max(0, k));
    if (sh_down != nullptr && sh_out != nullptr) stage_ledger_note(sh_type, 1, n_ff_sh, n_embd, 1);
    stage_ledger_tbegin(s);
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    // R1: types 21 (IQ3_S) and 23 (IQ4_XS) join the tuned dispatch.  Every piece the tuned kernel needs is already
    // there for 21 - TabWords<21> (the iq3s_grid codebook in shared memory, 512 words), dw_rdna<21> (which is dw<21>,
    // the same dot), sign_count<21> = 128 (the sign-byte table) - and for 23 as well (no codebook, no sign table:
    // its 4-bit codes go through kvalues_iq4nl by __byte_perm).  The gate admitted only the two IQ2 types, so on
    // Maya-L's IQ3_S experts the 32-lane in-flight-load geometry never ran: the ledger reads 59.8 GB/s on
    // moe_gate_up type 21 against 215 GB/s for a dense Q6_K GEMV on the same card.  MAYA_HIP_EXPERTS_LEGACY=1 still
    // takes the old dispatch (rdna3_expert_device reads it) for an A/B.
#ifdef STRATA_USE_MUSA
    if (gu_type == kTypeIQ3S_EXP4 && n_embd == 4096 && n_ff % GU_ROWS == 0) {
        const bool shared = sh_down && sh_out;
        const dim3 grid(n_ff / GU_ROWS, k);
        moe_gate_up_exp4_u32_kernel<<<grid, 32 * 32, 0, s>>>(
            d, k, n_embd, n_ff, limit, (const block_q8_1*) xq, (block_q8_1*) hq);
        stage_ledger_tev(s, kTypeIQ3S_EXP4, (double) row_bytes(kTypeIQ3S_EXP4, n_embd) * 2.0 * (double) n_ff * (double) std::max(0, k));
        if (shared) {
            rdna_shared_down_kernel<<<(n_embd + 7) / 8, 256, 0, s>>>(
                (const uint8_t*) sh_down, sh_type, (const block_q8_1*) sh_hq, n_ff_sh, n_embd, sh_out);
            stage_ledger_tev(s, sh_type, (double) row_bytes(sh_type, n_ff_sh) * (double) n_embd);
        }
        launch_check("moe_gate_up_exp4");
        return;
    }
#endif
    const bool gu_tuned_type = gu_type == 16 || (gu_type == 22 && gu22_tuned()) || gu_type == 21 || gu_type == 23;
    const bool tuned = gu_tuned_type && n_embd == 4096 && n_ff == 2048 && rdna3_expert_device(true, gu_type == 22 && gu22_tuned());
    if (gu_type == 22) note_gu22(tuned, 0);
    if (tuned) {
        // Packed sign expansion, original 16-wave/four-row geometry, grid in LDS; WIDE reads a super-block's
        // qs as one 8-byte word instead of two 16-bit halves, and SPLIT compiles the shared-expert-down branch
        // out of this kernel (it runs as its own launch below, which costs a serial tail of about 1.0 ms a token
        // on this part - see the SPLIT note in RALPH_STATE.md, Round 15).  Together they take the hot kernel from
        // 255 VGPRs to 51: measured 10.275 -> 7.295 ms/token on the decode shape over the 288-expert pool,
        // decode 15.98 -> 17.15 tok/s (research/r17/gap18.mu).  Numerics unchanged: same bytes, same dot order.
        // NW=32 (1024 threads) instead of 16 (512): measured on the real gf:: kernel, 12 layers x 8 experts over
        // the 288-expert pool, 6.842 -> 6.455 ms = 1.06x (research/r18, /tmp/rb_r15).  Rows per warp
        // RPW = GU_ROWS / NW = 1, so each warp still owns one gate and one up row: same bytes, same dot order.
        // (R13/R14 explained this as an occupancy climb out of 25%; that arithmetic used regsPerMultiprocessor
        // 65536 and warpSize 32, but this part reports 131072 and 128 (research/r18/occ.mu), and the production
        // instance is Temp=51, so two 1024-thread blocks already fit a CU.  The 1.06x is real; the occupancy
        // story behind it is not.)
        // R74: the signs arm from an LDS table (gu_signs_lds()), the DIRECT one is the shipped path
        if (gu_type == 16) {
            if (gu_signs_lds(16))
                launch_expert_gu<16, 32, false, true, true, false, true>(d, k, n_embd, n_ff, limit,
                    xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
            else
                launch_expert_gu<16, 32, false, true, true, true, true>(d, k, n_embd, n_ff, limit,
                    xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
        } else if (gu_type == 22) {
            if (gu_signs_lds(22))
                launch_expert_gu<22, 32, false, true, true, false, true>(d, k, n_embd, n_ff, limit,
                    xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
            else
                launch_expert_gu<22, 32, false, true, true, true, true>(d, k, n_embd, n_ff, limit,
                    xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
        } else if (gu_type == 21) {
            // the sign table's LUT arm is the shipped one (DIRECT = false in the 6th slot is LUT = true, DIRECT = true)
            // R3: NW also sets RPW = GU_ROWS / NW.  At NW=32 the block is 1024 threads, and this part allows one
            // block a SM (regsPerBlock 131072), so the block's opening dependency - d.plan_ptr[ei], an 8-byte read
            // that every weight address waits on - has no other block to hide behind.  NW=16 is 512 threads: two
            // blocks a SM, same 32 rows and the same dot order, so the sums are identical (the row split is still
            // chunk * GU_ROWS).  MAYA_GLM_GU_NW=16 for the A/B.
            const int r45 = gu_r45_mode();
            if (r45 == 1) {
                launch_expert_gu<21, 32, false, true, true, true, true, 0, 2>(d, k, n_embd, n_ff, limit,
                    xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
            } else if (r45 == 2) {
                launch_expert_gu<21, 16, false, true, true, true, true, 0, 2>(d, k, n_embd, n_ff, limit,
                    xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
            } else if (r45 == 3) {
                launch_expert_gu<21, 16, false, true, true, true, true, 0, 1>(d, k, n_embd, n_ff, limit,
                    xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
            } else if (r45 == 4) {
                launch_expert_gu<21, 16, false, true, true, true, true>(d, k, n_embd, n_ff, limit,
                    xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
            } else if (r45 == 5) {
                launch_expert_gu<21, 16, false, true, true, true, true, 0, 2>(d, k, n_embd, n_ff, limit,
                    xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
            } else if (gu_nw16()) {
                launch_expert_gu<21, 16, false, true, true, true, true>(d, k, n_embd, n_ff, limit,
                    xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
            } else {
                launch_expert_gu<21, 32, false, true, true, true, true>(d, k, n_embd, n_ff, limit,
                    xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
            }
        } else {
            launch_expert_gu<23, 32, false, true, true, true, true>(d, k, n_embd, n_ff, limit,
                xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
        }
        launch_check("moe_gate_up RDNA3");
        return;
    }
#endif
    const bool sh = sh_down != nullptr && sh_out != nullptr;
    if (sh && !ext_shared_down_ok(sh_type)) return;   // glm-dsa B10.7: a type the fused shared down cannot dot
    const dim3 grid((unsigned) (n_ff / GU_ROWS), (unsigned) (k + (sh ? 1 : 0)));
    const auto* X = (const block_q8_1*) xq;
    auto* H = (block_q8_1*) hq;
    const auto* SD = (const uint8_t*) sh_down;
    const auto* SH = (const block_q8_1*) sh_hq;
    const int kk = sh ? k : k + 1;   // no shared expert: no block has blockIdx.y == kk
    // cc 6.0: the room to stage the layer input in shared memory (moe_gate_up_kernel takes it when given)
    const size_t gx = sm60_gu_stage() && n_embd <= 4 * 4096 ? (size_t) (n_embd / 32) * sizeof(block_q8_1) : 0;
    switch (gu_type) {
#define GLMF_GU(T) \
        case T: moe_gate_up_kernel<T><<<grid, GU_WARPS * 32, gx, s>>>(d, kk, n_embd, n_ff, limit, X, H, SD, sh_type, SH, \
                                                                      n_ff_sh, sh_out, 0); break;
        GLMF_GU(16) GLMF_GU(18) GLMF_GU(19) GLMF_GU(23) GLMF_GU(10) GLMF_GU(11) GLMF_GU(17) GLMF_GU(22) GLMF_GU(21) GLMF_GU(29)
        GLMF_GU(12) GLMF_GU(13) GLMF_GU(14) GLMF_GU(8)
#undef GLMF_GU
        default:
            std::fprintf(stderr, "glm_fast moe_gate_up: type %d unsupported\n", gu_type);
            g_launch_errors.fetch_add(1, std::memory_order_relaxed);
            return;
    }
    {   // R51: the legacy dispatch fuses the shared expert's down into this one launch (grid.y = k + 1)
        const double gu_b = (double) row_bytes(gu_type, n_embd) * 2.0 * (double) n_ff * (double) std::max(0, k);
        if (sh) stage_ledger_tevm(s, gu_type, gu_b, sh_type, (double) row_bytes(sh_type, n_ff_sh) * (double) n_embd);
        else stage_ledger_tev(s, gu_type, gu_b);
    }
    launch_check("moe_gate_up");
}

#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
namespace hip_expert_bench {

void gate_up(Variant v, int type, const MoeDev& d, int k, int n_embd, int n_ff, float limit,
             const void* xq, void* hq, const void* sh_down, int sh_type, const void* sh_hq,
             int n_ff_sh, float* sh_out, cudaStream_t s) {
    if (v == Variant::production) return moe_gate_up(type, d, k, n_embd, n_ff, limit, xq, hq,
                                                   sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
#define BENCH_GU(T) case T: \
    if (v == Variant::baseline) launch_expert_gu<T,16,false,false>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::direct_lds) launch_expert_gu<T,16,false,true,false,true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::direct_signs) launch_expert_gu<T,16,true,true,false,true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::vector_load) launch_expert_gu<T,16,true,true,false,false,true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::occupancy8) launch_expert_gu<T,16,true,true,true,false,false,8>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::signs) launch_expert_gu<T,16,false,true,true,false,true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::rows8) launch_expert_gu<T,8,false,true,true,true,true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::global_rows8) launch_expert_gu<T,32,false,true,true,true,true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::rows2) launch_expert_gu<T,2,false,true,true,true,true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::fused_shared32) launch_expert_gu<T,32,false,true,false,true,true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::split_shared) launch_expert_gu<T, 16, true, true, true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::global_plain) launch_expert_gu<T, 16, true, false>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::global_waves8) launch_expert_gu<T, 8, true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::waves8) launch_expert_gu<T, 8>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::global_grid) launch_expert_gu<T, 16, true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else launch_expert_gu<T, 16>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); break;
    switch (type) { BENCH_GU(16) BENCH_GU(17) BENCH_GU(18) BENCH_GU(21) BENCH_GU(22)
        default: std::fprintf(stderr, "expert bench: unsupported type %d\n", type); std::abort(); }
#undef BENCH_GU
    launch_check("expert bench gate/up");
}

void down(Variant v, int type, const MoeDev& d, int k, int n_embd, int n_ff, size_t off,
          const void* hq, const float* sh, float* out, cudaStream_t s) {
    if (v == Variant::production) return moe_down(type,d,k,n_embd,n_ff,off,hq,sh,out,s);
#define BENCH_DN(T) case T: \
    if (v == Variant::baseline) launch_expert_down<T,4,false,false>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::direct_lds) launch_expert_down<T,2,false,true,true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::direct_rows4) launch_expert_down<T,4,true,true,true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::direct_lds_rows4) launch_expert_down<T,4,false,true,true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::direct_signs) launch_expert_down<T,2,true,true,true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::vector_load) launch_expert_down<T,2,true,true,false,true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::global_plain) launch_expert_down<T, 4, true, false>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::global_rows2) launch_expert_down<T, 2, true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::global_rows8) launch_expert_down<T, 8, true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::rows2) launch_expert_down<T, 2>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::rows8) launch_expert_down<T, 8>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::global_grid) launch_expert_down<T, 4, true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else launch_expert_down<T, 4>(d,k,n_embd,n_ff,off,hq,sh,out,s); break;
    switch (type) { BENCH_DN(16) BENCH_DN(17) BENCH_DN(18) BENCH_DN(21) BENCH_DN(22)
        default: std::fprintf(stderr, "expert bench: unsupported type %d\n", type); std::abort(); }
#undef BENCH_DN
    launch_check("expert bench down");
}
} // namespace hip_expert_bench
#endif

bool rows_experts(int gu_type, int d_type, const uint8_t* base, size_t stride, size_t down_off, const int* light, int n,
                  const int* row_tok, const float* x, int n_tok, int n_embd, int n_ff, float limit, int rlo, int rhi,
                  void* xq_scratch, void* hq_scratch, float* out, int ld, cudaStream_t s) {
    const auto ok = [](int t) { return t == 16 || t == 18 || t == 19; };
    if (!ok(gu_type) || !ok(d_type) || n_embd % 256 || n_ff % (GU_ROWS) || n_embd % (GU_WARPS * 2)) return false;
    if (n <= 0 || rhi <= rlo) return true;
    auto* xq = (block_q8_1*) xq_scratch;
    auto* hq = (block_q8_1*) hq_scratch;
    rows_q8_kernel<<<(unsigned) (((int64_t) n_tok * (n_embd / 32) * 32 + 255) / 256), 256, 0, s>>>(x, n_embd, n_tok,
                                                                                                 n_embd, xq);
    const dim3 ggu((unsigned) (n_ff / GU_ROWS), (unsigned) n), gdn((unsigned) (n_embd / (GU_WARPS * 2)), (unsigned) n);
    switch (gu_type) {
        case 16: rows_gate_up_kernel<16><<<ggu, GU_WARPS * 32, 0, s>>>(base, stride, light, row_tok, xq, n_embd, n_ff, out, ld); break;
        case 18: rows_gate_up_kernel<18><<<ggu, GU_WARPS * 32, 0, s>>>(base, stride, light, row_tok, xq, n_embd, n_ff, out, ld); break;
        default: rows_gate_up_kernel<19><<<ggu, GU_WARPS * 32, 0, s>>>(base, stride, light, row_tok, xq, n_embd, n_ff, out, ld); break;
    }
    rows_swiglu_q8_kernel<<<(unsigned) (((int64_t) (rhi - rlo) * (n_ff / 32) * 32 + 255) / 256), 256, 0, s>>>(
        out, ld, rlo, rhi, n_ff, limit, hq);
    switch (d_type) {
        case 16: rows_down_kernel<16><<<gdn, GU_WARPS * 32, 0, s>>>(base, stride, down_off, light, hq, rlo, n_ff, n_embd, out, ld); break;
        case 19: rows_down_kernel<19><<<gdn, GU_WARPS * 32, 0, s>>>(base, stride, down_off, light, hq, rlo, n_ff, n_embd, out, ld); break;
        default: rows_down_kernel<18><<<gdn, GU_WARPS * 32, 0, s>>>(base, stride, down_off, light, hq, rlo, n_ff, n_embd, out, ld); break;
    }
    launch_check("rows_experts");
    return true;
}

void moe_down(int d_type, const MoeDev& d_in, int k, int n_embd, int n_ff, size_t down_off, const void* hq,
              const float* sh_out, float* out, cudaStream_t s) {
    MoeDev d = d_in;
    d.skip = g_skip;
    stage_ledger_note(d_type, 1, n_ff, n_embd, (uint64_t) std::max(0, k));   // the routed experts' down rows
    stage_ledger_tbegin(s);
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    // IQ3_XXS down regresses on gfx1151; let it use the original dispatch below.
    if ((d_type == 22 || d_type == 18) && n_embd == 4096 && n_ff == 2048 && rdna3_expert_device(d_type == 22)) {
        // Two rows lower the register budget; IQ2_S prefers global grid reads,
        // while the smaller IQ3_XXS grid is faster in LDS on gfx1100.
        if (d_type == 22) launch_expert_down<22, 2, true, true, true>(d, k, n_embd, n_ff, down_off, hq, sh_out, out, s);
        else launch_expert_down<18, 2, false, true, true>(d, k, n_embd, n_ff, down_off, hq, sh_out, out, s);
        stage_ledger_tev(s, d_type, (double) row_bytes(d_type, n_ff) * (double) n_embd * (double) std::max(0, k));
        launch_check("moe_down RDNA3");
        return;
    }
#endif
#ifdef STRATA_USE_MUSA
    const int rows_env = dn_rows();
    const int rows = rows_env > 0 ? rows_env : (d_type == 23 ? 2 : 0);
#else
    const int rows = dn_rows();
#endif
    if (rows == 1 || rows == 2) {
        // R1: the same kernel at 1 or 2 rows a block - the narrow grid the tuned types 16/22 already use.
        // Each row's sum is the same dw<T> calls over the same activation blocks, so the output is bit-identical.
        const auto* H2 = (const block_q8_1*) hq;
        const int blocks = n_embd / rows;
        bool done = true;
#define GLMF_DN_R(T, R) \
        case T: moe_down_kernel<T, R><<<blocks, 256, 0, s>>>(d, k, n_embd, n_ff, down_off, H2, sh_out, out); break;
        if (rows == 1) {
            switch (d_type) {
                GLMF_DN_R(16, 1) GLMF_DN_R(18, 1) GLMF_DN_R(19, 1) GLMF_DN_R(23, 1) GLMF_DN_R(10, 1)
                GLMF_DN_R(11, 1) GLMF_DN_R(17, 1) GLMF_DN_R(22, 1) GLMF_DN_R(21, 1) GLMF_DN_R(29, 1)
                GLMF_DN_R(12, 1) GLMF_DN_R(13, 1) GLMF_DN_R(14, 1) GLMF_DN_R(8, 1)
                default: done = false; break;
            }
        } else {
            switch (d_type) {
                GLMF_DN_R(16, 2) GLMF_DN_R(18, 2) GLMF_DN_R(19, 2) GLMF_DN_R(23, 2) GLMF_DN_R(10, 2)
                GLMF_DN_R(11, 2) GLMF_DN_R(17, 2) GLMF_DN_R(22, 2) GLMF_DN_R(21, 2) GLMF_DN_R(29, 2)
                GLMF_DN_R(12, 2) GLMF_DN_R(13, 2) GLMF_DN_R(14, 2) GLMF_DN_R(8, 2)
                default: done = false; break;
            }
        }
#undef GLMF_DN_R
        if (done) {
            stage_ledger_tev(s, d_type, (double) row_bytes(d_type, n_ff) * (double) n_embd * (double) std::max(0, k));
            launch_check("moe_down rows");
            return;
        }
    }
    const int blocks = n_embd / DOWN_ROWS;   // n_embd % DOWN_ROWS == 0 (4096)
    const auto* H = (const block_q8_1*) hq;
    switch (d_type) {
#define GLMF_DN(T) \
        case T: moe_down_kernel<T><<<blocks, 256, 0, s>>>(d, k, n_embd, n_ff, down_off, H, sh_out, out); break;
        GLMF_DN(16) GLMF_DN(18) GLMF_DN(19) GLMF_DN(23) GLMF_DN(10) GLMF_DN(11) GLMF_DN(17) GLMF_DN(22) GLMF_DN(21) GLMF_DN(29)
        GLMF_DN(12) GLMF_DN(13) GLMF_DN(14) GLMF_DN(8)
#undef GLMF_DN
        default:
            std::fprintf(stderr, "glm_fast moe_down: type %d unsupported\n", d_type);
            g_launch_errors.fetch_add(1, std::memory_order_relaxed);
            return;
    }
    stage_ledger_tev(s, d_type, (double) row_bytes(d_type, n_ff) * (double) n_embd * (double) std::max(0, k));
    launch_check("moe_down");
}

bool moe_experts_multi(int gu_type, int d_type, const MoeDev& d_in, int k, int n_embd, int n_ff, float limit,
                       size_t down_off, const void* xq, void* hq, const void* sh_down, int sh_type, const void* sh_hq,
                       int n_ff_sh, float* sh_out, float* out, cudaStream_t s) {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    MoeDev d = d_in;
    d.skip = g_skip;
    const int T = d.mt_T;
    if (T < 1 || k > 8 || n_ff % GU_ROWS != 0 || n_embd % DOWN_ROWS != 0) return false;
    const bool sh = sh_down != nullptr && sh_out != nullptr;
    const int kk = sh ? k : k + 1;   // (as moe_gate_up: no shared expert, no block has ei == kk)
    const auto* X = (const block_q8_1*) xq;
    auto* H = (block_q8_1*) hq;
    const auto* SD = (const uint8_t*) sh_down;
    const auto* SH = (const block_q8_1*) sh_hq;
    // gate/up: moe_gate_up's kernel for the type, the (expert, token) blocks of a chunk side by side
    const dim3 ggu((unsigned) ((k + (sh ? 1 : 0)) * T), (unsigned) (n_ff / GU_ROWS));
    const bool tuned = (gu_type == 16 || (gu_type == 22 && gu22_tuned())) && n_embd == 4096 && n_ff == 2048 && rdna3_expert_device(true, gu_type == 22 && gu22_tuned());
    if (gu_type == 22) note_gu22(tuned, 1);
    if (tuned) {
        if (gu_type == 16)
            moe_gate_up_kernel<16, 16, true, false, false, true, false, 0, true><<<ggu, 16 * 32, 0, s>>>(
                d, kk, n_embd, n_ff, limit, X, H, SD, sh_type, SH, n_ff_sh, sh_out, 0);
        else
            moe_gate_up_kernel<22, 16, true, false, false, true, false, 0, true><<<ggu, 16 * 32, 0, s>>>(
                d, kk, n_embd, n_ff, limit, X, H, SD, sh_type, SH, n_ff_sh, sh_out, 0);
    } else {
        switch (gu_type) {
#define GLMF_GUM(TT) \
            case TT: moe_gate_up_kernel<TT, GU_WARPS, false, false, false, false, false, 0, true><<<ggu, GU_WARPS * 32, 0, s>>>( \
                d, kk, n_embd, n_ff, limit, X, H, SD, sh_type, SH, n_ff_sh, sh_out, 0); break;
            GLMF_GUM(16) GLMF_GUM(18) GLMF_GUM(19) GLMF_GUM(23) GLMF_GUM(10) GLMF_GUM(11) GLMF_GUM(17) GLMF_GUM(22)
            GLMF_GUM(21) GLMF_GUM(29) GLMF_GUM(12) GLMF_GUM(13) GLMF_GUM(14)
#undef GLMF_GUM
            default: return false;
        }
    }
    // down: moe_down's kernel for the type, the (row block, token) blocks side by side
    const auto* HC = (const block_q8_1*) hq;
    if ((d_type == 22 || d_type == 18) && n_embd == 4096 && n_ff == 2048 && rdna3_expert_device(d_type == 22)) {
        if (d_type == 22)
            moe_down_kernel<22, 2, true, true, true, false, true><<<(unsigned) (n_embd / 2 * T), 256, 0, s>>>(
                d, k, n_embd, n_ff, down_off, HC, sh_out, out);
        else
            moe_down_kernel<18, 2, true, false, true, false, true><<<(unsigned) (n_embd / 2 * T), 256, 0, s>>>(
                d, k, n_embd, n_ff, down_off, HC, sh_out, out);
    } else {
        const unsigned blocks = (unsigned) (n_embd / DOWN_ROWS * T);
        switch (d_type) {
#define GLMF_DNM(TT) \
            case TT: moe_down_kernel<TT, DOWN_ROWS, false, false, false, false, true><<<blocks, 256, 0, s>>>( \
                d, k, n_embd, n_ff, down_off, HC, sh_out, out); break;
            GLMF_DNM(16) GLMF_DNM(18) GLMF_DNM(19) GLMF_DNM(23) GLMF_DNM(10) GLMF_DNM(11) GLMF_DNM(17) GLMF_DNM(22)
            GLMF_DNM(21) GLMF_DNM(29) GLMF_DNM(12) GLMF_DNM(13) GLMF_DNM(14)
#undef GLMF_DNM
            // (the gate/up launch already went: an unknown down type cannot happen with a known gate/up type -
            // moe_gate_up_kernel's and moe_down_kernel's lists are the same)
            default: return false;
        }
    }
    launch_check("moe_experts_multi");
    // the ledger's rows for this call (R78): the window's experts - each of the T tokens' k routed experts reads its
    // gate/up rows and its down rows, and the shared expert rides the same gate/up launch (as moe_gate_up notes it).
    // Without this the batched window's account read as zero experts, which is a gap, not a measurement.
    if (stage_ledger_on()) {
        stage_ledger_note(gu_type, T, n_embd, 2 * n_ff, (uint64_t) k * T);
        if (sh) {
            stage_ledger_note(sh_type, T, n_embd, 2 * n_ff_sh, T);
            stage_ledger_note(sh_type, T, n_ff_sh, n_embd, T);
        }
        stage_ledger_note(d_type, T, n_ff, n_embd, (uint64_t) k * T);
    }
    return true;
#else
    (void) gu_type, (void) d_type, (void) d_in, (void) k, (void) n_embd, (void) n_ff, (void) limit, (void) down_off;
    (void) xq, (void) hq, (void) sh_down, (void) sh_type, (void) sh_hq, (void) n_ff_sh, (void) sh_out, (void) out;
    (void) s;
    return false;
#endif
}

// ---------------------------------------------------------------- a verify window's experts, each once
namespace {
constexpr int kWinEnt = kMaxWinTokens * 8;

// the entries grouped by expert slot (in order of first appearance), each group's members in entry order (t * 8 + i)
// (the tables in shared memory: as locals they were a 2.6 KB stack a thread, which the driver reserves for every thread
// the device can hold - ~420 MB on a V100 - and a launch failed "out of memory" once the expert pool had the rest)
__global__ void moe_win_group_kernel(const STRATA_GRID_CONSTANT MoeWin w) {
    __shared__ unsigned long long gp[kWinEnt], pp[kWinEnt];
    __shared__ int cnt[kWinEnt], gof[kWinEnt], fill[kWinEnt + 1];
    // the plan read by every thread at once (one thread's loads, one after another, took most of the kernel's time)
    for (int e = threadIdx.x; e < w.T * 8; e += blockDim.x) pp[e] = (e & 7) < w.k ? w.plan_ptr[e] : 0ull;
    __syncthreads();
    if (threadIdx.x != 0) return;
    int ng = 0;
    for (int t = 0; t < w.T; ++t)
        for (int i = 0; i < 8; ++i) {
            const int e = t * 8 + i;
            gof[e] = -1;
            const unsigned long long p = pp[e];
            if (p == 0ull) continue;
            int g = 0;
            while (g < ng && gp[g] != p) ++g;
            if (g == ng) {
                gp[ng] = p;
                cnt[ng++] = 0;
            }
            ++cnt[g];
            gof[e] = g;
        }
    fill[0] = 0;
    for (int g = 0; g < ng; ++g) {
        w.grp_ptr[g] = gp[g];
        w.grp_start[g] = fill[g];
        fill[g + 1] = fill[g] + cnt[g];
    }
    w.grp_start[ng] = fill[ng];
    for (int e = 0; e < w.T * 8; ++e)
        if (gof[e] >= 0) w.grp_ent[fill[gof[e]]++] = e;
    *w.n_groups = ng;
}

// moe_win_group_kernel's grouping with a thread an entry (MAYA_GLM_ROWS_SMALL): the same groups in the same order (by
// each plan's first entry), the same members in entry order - every array it writes, value for value
__global__ void __launch_bounds__(kWinEnt) moe_win_group_par_kernel(const STRATA_GRID_CONSTANT MoeWin w) {
    __shared__ unsigned long long sp[kWinEnt];
    __shared__ int first[kWinEnt];
    const int e = threadIdx.x, ne = w.T * 8;
    unsigned long long p = 0ull;
    if (e < ne && (e & 7) < w.k) p = w.plan_ptr[e];
    sp[e] = p;
    __syncthreads();
    int f = -1;   // the entry's group: its plan's first entry
    if (p != 0ull) {
        f = e;
        for (int j = 0; j < e; ++j)
            if (sp[j] == p) {
                f = j;
                break;
            }
    }
    first[e] = f;
    __syncthreads();
    if (f >= 0) {
        int start = 0, pos = 0;   // the entries of the groups before this one; this one's members before it
        for (int j = 0; j < ne; ++j) start += first[j] >= 0 && first[j] < f;
        for (int j = 0; j < e; ++j) pos += first[j] == f;
        w.grp_ent[start + pos] = e;
        if (f == e) {
            int g = 0;
            for (int j = 0; j < e; ++j) g += first[j] == j;
            w.grp_ptr[g] = p;
            w.grp_start[g] = start;
        }
    }
    if (e == 0) {
        int ng = 0, tot = 0;
        for (int j = 0; j < ne; ++j) {
            ng += first[j] == j;
            tot += first[j] >= 0;
        }
        w.grp_start[ng] = tot;
        *w.n_groups = ng;
    }
}

// grid (n_ff / GU_ROWS, groups): a group's expert's gate / up rows of this chunk against each member's FFN input, the
// clamped swiglu into the member's h (moe_gate_up_kernel's rows, arithmetic and layout per member)
template<int TG>
__global__ void __launch_bounds__(GU_WARPS * 32) moe_win_gu_kernel(const STRATA_GRID_CONSTANT MoeWin w) {
    const int g = blockIdx.y, chunk = blockIdx.x;
    if (g >= *w.n_groups) return;
    constexpr int NW = GU_WARPS;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float sg[GU_ROWS], su[GU_ROWS];
    __shared__ uint32_t s_tab[TabWords<TG>::n > 0 ? TabWords<TG>::n : 1];
    load_tab<TG>(s_tab);
    __syncthreads();
    const size_t rb = rbytes<TG>(w.n_embd);
    const uint8_t* blob = (const uint8_t*) w.grp_ptr[g];
    constexpr int RPW = GU_ROWS / NW;
    const uint8_t* rows[2 * RPW];
#pragma unroll
    for (int j = 0; j < RPW; ++j) {
        const int r = chunk * GU_ROWS + warp * RPW + j;
        rows[j] = blob + (size_t) r * rb;
        rows[RPW + j] = blob + (size_t) w.n_ff * rb + (size_t) r * rb;
    }
    for (int m = w.grp_start[g]; m < w.grp_start[g + 1]; ++m) {
        const int e = w.grp_ent[m], t = e >> 3;
        const block_q8_1* xq = (const block_q8_1*) ((const uint8_t*) w.xq + (size_t) t * w.xq_stride);
        float s[2 * RPW];
        rows_dot<TG, 2 * RPW>(rows, xq, w.n_embd, lane, s_tab, s);
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < RPW; ++j) {
                sg[warp * RPW + j] = s[j];
                su[warp * RPW + j] = s[RPW + j];
            }
        }
        __syncthreads();
        if (warp == 0) {
            const float gv = fminf(sg[lane], w.limit);
            const float u = fminf(fmaxf(su[lane], -w.limit), w.limit);
            q8_1_store_warp((gv / (1.0f + expf(-gv))) * u, (block_q8_1*) w.hq + (size_t) e * (w.n_ff / 32) + chunk, lane);
        }
        __syncthreads();
    }
}

// grid (n_embd / DOWN_ROWS, groups): a group's expert's down rows of this chunk against each member's h (a warp a
// member, moe_down_kernel's rows and arithmetic) into the member's partial rows
template<int TD>
__global__ void __launch_bounds__(256) moe_win_down_kernel(const STRATA_GRID_CONSTANT MoeWin w) {
    const int g = blockIdx.y;
    if (g >= *w.n_groups) return;
    constexpr int NR = DOWN_ROWS;
    __shared__ uint32_t s_tab[TabWords<TD>::n > 0 ? TabWords<TD>::n : 1];
    load_tab<TD>(s_tab);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = blockIdx.x * NR;
    const size_t drb = rbytes<TD>(w.n_ff);
    const uint8_t* blob = (const uint8_t*) w.grp_ptr[g];
    const uint8_t* rows[NR];
#pragma unroll
    for (int j = 0; j < NR; ++j) rows[j] = blob + w.down_off + (size_t) (r0 + j) * drb;
    for (int m = w.grp_start[g] + warp; m < w.grp_start[g + 1]; m += (int) (blockDim.x >> 5)) {
        const int e = w.grp_ent[m];
        float s[NR];
        rows_dot<TD, NR>(rows, (const block_q8_1*) w.hq + (size_t) e * (w.n_ff / 32), w.n_ff, lane, s_tab, s);
        if (lane == 0)
#pragma unroll
            for (int j = 0; j < NR; ++j) w.part[(size_t) e * w.n_embd + r0 + j] = s[j];
    }
}

// each token's output rows: its entries' partials in plan order, the host's disk answer, the shared expert (moe_down's
// combine)
__global__ void moe_win_combine_kernel(const STRATA_GRID_CONSTANT MoeWin w) {
    const int t = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= w.n_embd) return;
    float m = 0.0f;
    for (int i = 0; i < w.k; ++i) {
        const int e = t * 8 + i;
        const float p = w.plan_ptr[e] != 0ull ? w.part[(size_t) e * w.n_embd + r] : 0.0f;
        m += w.plan_w[e] * p;
    }
    if (w.cpu_flag[t]) m += w.cpu_part[(size_t) t * w.n_embd + r];
    w.out[(size_t) t * w.out_stride + r] = m + (w.sh_out != nullptr ? w.sh_out[(size_t) t * w.n_embd + r] : 0.0f);
}

}  // namespace

bool moe_win_experts(int gu_type, int d_type, const MoeWin& w, cudaStream_t s, bool par_group) {
    if (w.T < 1 || w.T > kMaxWinTokens || w.k > 8 || w.n_ff % GU_ROWS != 0 || w.n_embd % DOWN_ROWS != 0) return false;
    if (par_group) moe_win_group_par_kernel<<<1, kWinEnt, 0, s>>>(w);
    else moe_win_group_kernel<<<1, 32, 0, s>>>(w);
    const int G = w.T * w.k;   // groups at most (the blocks past the real count return at once)
    const dim3 ggu((unsigned) (w.n_ff / GU_ROWS), (unsigned) G), gdn((unsigned) (w.n_embd / DOWN_ROWS), (unsigned) G);
    switch (gu_type) {
#define GLMF_WGU(T)         case T: moe_win_gu_kernel<T><<<ggu, GU_WARPS * 32, 0, s>>>(w); break;
        GLMF_WGU(16) GLMF_WGU(18) GLMF_WGU(19) GLMF_WGU(23) GLMF_WGU(10) GLMF_WGU(11) GLMF_WGU(17) GLMF_WGU(22)
        GLMF_WGU(21) GLMF_WGU(29) GLMF_WGU(12) GLMF_WGU(13) GLMF_WGU(14) GLMF_WGU(8)
#undef GLMF_WGU
        default: return false;
    }
    switch (d_type) {
#define GLMF_WDN(T)         case T: moe_win_down_kernel<T><<<gdn, 256, 0, s>>>(w); break;
        GLMF_WDN(16) GLMF_WDN(18) GLMF_WDN(19) GLMF_WDN(23) GLMF_WDN(10) GLMF_WDN(11) GLMF_WDN(17) GLMF_WDN(22)
        GLMF_WDN(21) GLMF_WDN(29) GLMF_WDN(12) GLMF_WDN(13) GLMF_WDN(14) GLMF_WDN(8)
#undef GLMF_WDN
        default: return false;
    }
    moe_win_combine_kernel<<<dim3((unsigned) ((w.n_embd + 255) / 256), (unsigned) w.T), 256, 0, s>>>(w);
    launch_check("moe_win_experts");
    // the ledger's row for this call (R78): the batched window's experts - T tokens' G groups, each a routed expert's
    // gate/up rows and down rows.  Without it the batched window's account read as pure dense zero-expert, which is
    // not a measurement of anything (moe_experts_multi, the token path's, notes these the same way).
    if (stage_ledger_on()) {
        const uint64_t g = (uint64_t) std::min(G, w.T * w.k);
        stage_ledger_note(gu_type, w.T, w.n_embd, 2 * w.n_ff, g);
        stage_ledger_note(d_type, w.T, w.n_ff, w.n_embd, g);
    }
    return true;
}

void moe_win_group(const MoeWin& w, cudaStream_t s, bool par) {
    if (par) moe_win_group_par_kernel<<<1, kWinEnt, 0, s>>>(w);
    else moe_win_group_kernel<<<1, 32, 0, s>>>(w);
    launch_check("moe_win_group");
}

namespace {
__global__ void tab_update_kernel(unsigned long long* tab, const int* keys, const unsigned long long* vals, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) tab[keys[i]] = vals[i];
}
}  // namespace

void tab_update(unsigned long long* tab, const int* keys, const unsigned long long* vals, int n, cudaStream_t s) {
    if (n <= 0) return;
    tab_update_kernel<<<(n + 255) / 256, 256, 0, s>>>(tab, keys, vals, n);
    launch_check("tab_update");
}

void mtp_in(const float* emb, const float* h, const float* enorm, const float* hnorm, float eps, int n, void* cat_q8_1,
            cudaStream_t s) {
    if (n <= 0 || n > kMaxEmbd || n % 32 != 0) {
        shape_refused("mtp_in", n);
        return;
    }
    if (n <= 4096) mtp_in_kernel<4><<<1, 1024, 0, s>>>(emb, h, enorm, hnorm, eps, n, (block_q8_1*) cat_q8_1);
    else mtp_in_kernel<8><<<1, 1024, 0, s>>>(emb, h, enorm, hnorm, eps, n, (block_q8_1*) cat_q8_1);
    launch_check("mtp_in");
}

void rms_q8(float* h, const float* add, const float* w, float eps, int n, float* x, void* xq, cudaStream_t s) {
    if (n <= 0 || n > kMaxEmbd || n % 32 != 0) {
        shape_refused("rms_q8", n);
        return;
    }
    if (n <= 4096) rms_q8_kernel<4><<<1, 1024, 0, s>>>(h, add, w, eps, n, x, (block_q8_1*) xq);
    else rms_q8_kernel<8><<<1, 1024, 0, s>>>(h, add, w, eps, n, x, (block_q8_1*) xq);
    launch_check("rms_q8");
}

void set_skip(const int* flag) {
    g_skip = flag;
    exl3::set_skip(flag);   // (the EXL3 weights' kernels: the same flag)
}

void skip_gate(const volatile int* host_from, int t, int* flag, cudaStream_t s) {
    skip_gate_kernel<<<1, 1, 0, s>>>(host_from, t, flag);
    launch_check("skip_gate");
}

void embed_tok(const void* table, int type, int n_rows, const int* tok, int n_embd, float* out, cudaStream_t s) {
    embed_tok_kernel<<<(n_embd + 255) / 256, 256, 0, s>>>(table, type, n_rows, tok, n_embd, out);
    launch_check("embed_tok");
}

void argmax(const float* x, int n, int* out, cudaStream_t s, const int* map, int map_from) {
    argmax_kernel<<<1, 1024, 0, s>>>(x, n, out, map, map_from);
    launch_check("argmax");
}

unsigned argmax_nonfinite() {
    unsigned n = 0;
    if (cudaMemcpyFromSymbol(&n, g_argmax_nonfinite, sizeof n) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return n;
}

// argmax_kernel's pick with its value: out[0] the index (0x7fffffff: none finite), out[1] the value's bits
__global__ void __launch_bounds__(1024) argmax_pair_kernel(const float* __restrict__ x, int n, int* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float best = -INFINITY;
    int bi = 0x7fffffff;
    const auto take = [&](float v, int i) {
        if (v > best || (v == best && i < bi)) {
            best = v;
            bi = i;
        }
    };
    // (argmax_kernel's loads: float4, four in flight a thread)
    const int B = (int) blockDim.x;
    int tail = 0;
    if ((((uintptr_t) x) & 15u) == 0) {
        const float4* x4 = (const float4*) x;
        const int n4 = n >> 2;
        int i = threadIdx.x;
        for (; i + 3 * B < n4; i += 4 * B) {
            float4 a[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) a[u] = x4[i + u * B];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int b = 4 * (i + u * B);
                take(a[u].x, b);
                take(a[u].y, b + 1);
                take(a[u].z, b + 2);
                take(a[u].w, b + 3);
            }
        }
        for (; i < n4; i += B) {
            const float4 a = x4[i];
            take(a.x, 4 * i);
            take(a.y, 4 * i + 1);
            take(a.z, 4 * i + 2);
            take(a.w, 4 * i + 3);
        }
        tail = 4 * n4;
    }
    for (int i = tail + threadIdx.x; i < n; i += B) take(x[i], i);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) { sv[w] = best; si[w] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i)
            if (sv[i] > best || (sv[i] == best && si[i] < bi)) { best = sv[i]; bi = si[i]; }
        out[0] = bi;
        out[1] = __float_as_int(best);
    }
}

// the pick over two halves' argmax_pair results (b's indices from c0 on): b only when strictly greater - the whole
// row's argmax, ties to the lower index
__global__ void argmax_join_kernel(const int* __restrict__ a, const int* __restrict__ b, int c0, int* __restrict__ out) {
    const bool bv = b[0] != 0x7fffffff, av = a[0] != 0x7fffffff;
    *out = bv && (!av || __int_as_float(b[1]) > __int_as_float(a[1])) ? c0 + b[0] : a[0];
}

void argmax_pair(const float* x, int n, int* out, cudaStream_t s) {
    argmax_pair_kernel<<<1, 1024, 0, s>>>(x, n, out);
    launch_check("argmax_pair");
}

void argmax_join(const int* a, const int* b, int c0, int* out, cudaStream_t s) {
    argmax_join_kernel<<<1, 1, 0, s>>>(a, b, c0, out);
    launch_check("argmax_join");
}

}  // namespace strata::kernels::glmf
