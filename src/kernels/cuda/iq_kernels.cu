// src/kernels/cuda/iq_kernels.cu - see include/strata/kernels/iq_kernels.hpp.
//
// The dot products (vec_dot_*_q8_1), the dequantizers and the q8_1 quantizer are transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu at the commit in third_party/ggml/VERSION.txt;
// MIT license, third_party/ggml/LICENSE).  The block structs and codebook grids come from its ggml-common.h,
// included unchanged.
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/kernels/dp4a.hpp"   // sm_60: __dp4a -> the vmad fallback

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

// ---------------------------------------------------------------- llama.cpp helpers (vecdotq.cuh)
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }
__device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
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
#define ggml_cuda_dp4a(a, b, c) __dp4a((a), (b), (c))

// MUSA mp_22: the toolkit's `__dp4a` is a source-level scalar loop (mp_ext_61_intrinsics.hpp, the
// `__MUSA_ARCH__ > 310` branch), measured at 3.56 lane-dots/cycle/SM; the native `__musa_dot8_u32(a,b,c)` is an
// unsigned 4-byte dot at 38.1 lane-dots/cycle/SM (10.7x).  Signed dots are rewritten exactly:
//   v unsigned 0..31 (Q5_K): sum v*u = dot8(v, u+128, 0) - 128*sum(v)         (u signed, biased by ^0x80)
//   both signed (IQ4_NL):    sum v*u = dot8(v+128, u+128, 0) - 128*(sum v + sum u) - 4*128*128
// and sum(x+128) = dot8(x+128, 0x01010101) - 512.  The integer result is identical to __dp4a, so the kernels stay
// bitwise equal.  MAYA_EXP_FAST=0 restores the __dp4a path.
__device__ __forceinline__ unsigned iq_udot(unsigned a, unsigned b, unsigned c) {
#if defined(STRATA_USE_MUSA)
    return __musa_dot8_u32(a, b, c);
#else
    unsigned r = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) r += (unsigned) ((a >> (8 * i)) & 0xffu) * (unsigned) ((b >> (8 * i)) & 0xffu);
    return r;
#endif
}
static constexpr unsigned kIqOnes = 0x01010101u;
inline bool iq_exp_fast() {
    static const bool v = [] { const char* e = std::getenv("MAYA_EXP_FAST"); return e == nullptr || std::atoi(e) != 0; }();
    return v;
}

// ---------------------------------------------------------------- the dot products (vecdotq.cuh)
__device__ __forceinline__ float vec_dot_q2_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
    const float d2 = bq2_0->d;
    const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
    const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
        const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
        const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
        const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = ggml_cuda_dp4a(u, qx, sumi);
        sumi = ggml_cuda_dp4a(v, qy, sumi);
    }
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d2 * d8 * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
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
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xs_grid)[q2[l0 / 2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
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
        const int* grid_pos = (const int*) (iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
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
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                        iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq1_m_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = ggml_cuda_dp4a(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = ggml_cuda_dp4a(grid1, u1, sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
        sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*) bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

// IQ1_S: one call covers one 32-elem q8_1 chunk (iqs 0..7 within a 256 block); the delta term rides
// the q8_1 block's fp16 sum (ds.y) exactly as vecdotq.cuh does it.
__device__ __forceinline__ float vec_dot_iq1_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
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
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }
    const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    const float2 ds = __half22float2(bq8_1[iqs].ds);
    return d1q * (ds.x * sumi + ds.y * delta);
}

__device__ __forceinline__ float vec_dot_iq4_nl_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int aux_q4 = get_int_b2(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }
    const float d = __half2float(bq4->d) * __low2float(bq8_1->ds);
    return d * sumi;
}

// Q5_0 (vecdotq.cuh's vec_dot_q5_0_q8_1 + _impl<VDR 2>, unchanged): unsloth's Qwen3.8 UD-IQ2_XS keeps one layer's
// routed down experts (blk.4) in this format.  One call covers half a 32-value block (iqs 0 or 2).
__device__ __forceinline__ float vec_dot_q5_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_0* bq5_0 = (const block_q5_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = get_int_b2(bq5_0->qs, iqs + i);
        const int vh = get_int_b2(bq5_0->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i);
        const int u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
    }
    const float d5 = __half2float(bq5_0->d);
    const float2 ds8f = __half22float2(bq8_1->ds);
    return d5 * (sumi * ds8f.x - (16 * 2 / QI5_0) * ds8f.y);
}

// IQ4_XS: 256 values as 8 sub-blocks of 32 (6-bit scale each); one call covers one sub-block (iqs = 4 * sub-block),
// and `bq8_1` is the super-block's first q8_1 block, so the call's activation is bq8_1[iqs / 4].  Strata's Qwen IQ3_S
// file keeps one layer's routed gate/up experts in this format.
__device__ __forceinline__ float vec_dot_iq4_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = ggml_cuda_dp4a(v.x, u0, sumi);
        sumi = ggml_cuda_dp4a(v.y, u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds);
    return d * sumi;
}

// Q5_K: 256 values, 8 sub-blocks of 32 with 6-bit scales and mins; one call covers 2 x 4 values of two sub-blocks
// (VDR 2).  CYBER-FROST-3.8's routed gate/up experts are Q5_K.  vecdotq.cuh's vec_dot_q5_K_q8_1 and its _impl_vmmq at
// the pinned commit (the branch-free scale unpacking).
__device__ __forceinline__ float vec_dot_q5_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_K* bq5_K = (const block_q5_K*) vbq + kbx;
    int vl[2], vh[2], u[2 * QR5_K];
    float d8[QR5_K];
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    // The block's 32 bytes of `qh` are what every call in it shifts, and sixteen calls a block each read eight
    // bytes of them: 128 bytes of traffic for 32.  Eight lanes of the block's sixteen hold its eight ints (one
    // each, 32 bytes) and the rest shuffle, which is a pure load replacement - the values are the same ints at
    // the same offsets, `iqs` decides which.
    {
        const int lane = (int) (threadIdx.x & 31);
        const int base16 = lane & 16;                             // the two halves of a warp hold two blocks
        const int own = (lane & 8) ? 0 : ((const int*) bq5_K->qh)[lane & 7];
        const unsigned mask = __activemask();
        const int o = (iqs / 2) % 4;
        vh[0] = __shfl_sync(mask, own, base16 + o, 32) >> bq8_offset;
        vh[1] = __shfl_sync(mask, own, base16 + o + 4, 32) >> bq8_offset;
    }
    const uint16_t* scales = (const uint16_t*) bq5_K->scales;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = ggml_cuda_dp4a(v0i, u[2 * i + 0], ggml_cuda_dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 0], ggml_cuda_dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(bq5_K->dm);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

// ---------------------------------------------------------------- the formats
// qk = values per block, ipb = dot calls per block (qi / vdr), step = the iqs stride between calls.
template<int TY> struct Fmt;
template<> struct Fmt<16> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<17> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<18> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<20> { static constexpr int qk = 32, ipb = 2, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<6> { static constexpr int qk = 32, ipb = 2, step = 2;    // Q5_0: QI5_0 4 / VDR 2
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<21> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<23> { static constexpr int qk = 256, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<22> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<29> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_m_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<19> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<13> { static constexpr int qk = 256, ipb = 16, step = 2;   // QI5_K 32 / VDR 2
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<42> { static constexpr int qk = 64, ipb = 2, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_0_q8_1(v, y, kbx, iqs); } };
#include "iq_kquant.cuh"   // glm-dsa B3.5: Fmt<10> .. Fmt<14>, the K-quants (Q2_K .. Q6_K) for native_expert_grouped

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided.
template<int TY>
__device__ __forceinline__ float row_dot(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}

/// One row against NC q8_1 activations at once.
///
/// row_dot() is called once per activation column and re-reads and re-dequantises the SAME weight bytes
/// each time, so a k-column batch paid the weight traffic k times.  Here the block index is the OUTER loop:
/// one block is loaded and decoded once and applied to every column.  The per-lane accumulation order is
/// unchanged (same k, same stride, same warp_sum), so each column is bit-identical to the single-column
/// call - this is a scheduling change, not an arithmetic one (tests/iq_mmvq_parity_test.cu checks it over
/// every supported format and width).
template<int TY, int NC>
__device__ __forceinline__ void row_dot_multi(const uint8_t* row, const block_q8_1* x, int xb, int nb, int lane,
                                              float* s) {
    using F = Fmt<TY>;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const block_q8_1* base = x + (size_t) kbx * (F::qk / 32);
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] += F::dot(row, base + (size_t) c * (size_t) xb, kbx, iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = warp_sum(s[c]);
}

template<int TY, int NC>
__global__ void __launch_bounds__(128) mmvq_multi_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                         const block_q8_1* __restrict__ x, float* __restrict__ y,
                                                         int n_in, int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk;
    const int xb = n_in / 32;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    int c0 = 0;
    for (; c0 + NC <= ncols; c0 += NC) {
        float s[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] = 0.0f;
        row_dot_multi<TY, NC>(wr, x + (size_t) c0 * (size_t) xb, xb, nb, lane, s);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) y[(size_t) (c0 + c) * (size_t) n_out + (size_t) row] = s[c];
        }
    }
    for (; c0 < ncols; ++c0) {                 // the tail: the single-column form
        const float s = row_dot<TY>(wr, x + (size_t) c0 * (size_t) xb, nb, lane);
        if (lane == 0) y[(size_t) c0 * (size_t) n_out + (size_t) row] = s;
    }
}

template<int TY>
__global__ void __launch_bounds__(128) mmvq_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                   const block_q8_1* __restrict__ x, float* __restrict__ y, int n_in,
                                                   int n_out, int ncols);

/// The widest column group a batch supports; a single column keeps the plain kernel.
template<int TY>
inline void launch_mmvq(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, int ncols,
                        const dim3& grid, const dim3& block, cudaStream_t s) {
    if (ncols >= 8)
        mmvq_multi_kernel<TY, 8><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, ncols);
    else if (ncols >= 4)
        mmvq_multi_kernel<TY, 4><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, ncols);
    else if (ncols >= 2)
        mmvq_multi_kernel<TY, 2><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, ncols);
    else
        mmvq_kernel<TY><<<grid, block, 0, s>>>(W, rb, X, y, n_in, n_out, ncols);
}

template<int TY>
__global__ void __launch_bounds__(128) mmvq_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                   const block_q8_1* __restrict__ x, float* __restrict__ y, int n_in,
                                                   int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot<TY>(wr, x + (size_t) c * (n_in / 32), nb, lane);
        if (lane == 0) y[(size_t) c * n_out + row] = s;
    }
}

// ---------------------------------------------------------------- grouped native experts
constexpr int GU_ROWS = 8;     // rows per block (one warp each)

// IQ4_NL's dot through a 256-entry shared-memory table instead of __byte_perm.  Measured on this card over one
// layer's 25600 down rows of 360 B (9.2 MB): __byte_perm 0.256 ms (36 GB/s), the table 0.105 ms (88 GB/s), 2.44x -
// the same ratio GLM's IQ4_XS moe_down measured here (0.759 -> 0.362 ms).  `s_tab[b]` holds the two codebook values
// of byte b (two 4-bit indices) as int8 pairs XORed with 0x80, so the dp4a works on them directly and the 128 bias
// is subtracted back (the identity get_int_from_table_16's callers use).
__device__ __forceinline__ void iq4nl_table_init(uint16_t* s_tab, int tid, int nthreads) {
    const int8_t* kv = (const int8_t*) kvalues_iq4nl;
    for (int i = tid; i < 256; i += nthreads) {
        const uint32_t u0 = (uint32_t) ((uint8_t) kv[i & 15] ^ 0x80u);
        const uint32_t u1 = (uint32_t) ((uint8_t) kv[(i >> 4) & 15] ^ 0x80u);
        s_tab[i] = (uint16_t) (u0 | (u1 << 8));
    }
}

// The down product for IQ4_NL: one warp a row, the codebook in shared memory.
template<int NR>
__global__ void __launch_bounds__(32 * NR) native_down_iq4nl_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                   const int32_t* __restrict__ grp_start,
                                                                   const int32_t* __restrict__ n_groups,
                                                                   const int32_t* __restrict__ ent_dst,
                                                                   const block_q8_1* __restrict__ hq,
                                                                   NativeExpertLayout L, float* __restrict__ out) {
    // THE GROUP CHECK COMES FIRST.  The grid's y dimension is the CAPACITY (`cap_groups`), not the number of
    // groups a window actually has: at a T~8 window the grouping makes about 74 groups while the grid reserves
    // the capacity, so a large majority of the launched blocks have no group to compute.  Filling the 256-entry
    // codebook table and paying a block barrier before finding that out costs every one of those idle blocks a
    // real prologue, and this kernel is the default IQ4_NL down path.
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    __shared__ uint16_t s_tab[256];
    iq4nl_table_init(s_tab, (int) threadIdx.x, 32 * NR);
    __syncthreads();
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int r = blockIdx.x * NR + warp;
    if (r >= (int) L.n_embd) return;
    const int nb = (int) (L.n_ff / 32), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const uint8_t* wr = (const uint8_t*) grp_ptr[g] + L.down_off + (size_t) r * L.d_row;
    for (int e = e0; e < e1; ++e) {
        const block_q8_1* hrow = hq + (size_t) e * hb;
        float acc = 0.0f;
        for (int k = lane; k < nb * 2; k += 32) {          // Fmt<20>: ipb = 2, step = 2
            const int kbx = k / 2, iqs = 2 * (k % 2);
            const block_iq4_nl* b = (const block_iq4_nl*) wr + kbx;
            const int* q8 = (const int*) hrow[kbx].qs + iqs;
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int aux = (int) (((const unsigned short*) b->qs)[iqs + l]);
                const uint32_t w4 = (uint32_t) aux;
                const uint32_t p0 = (uint32_t) s_tab[(w4 >> 0) & 0xFFu] | ((uint32_t) s_tab[(w4 >> 8) & 0xFFu] << 16);
                const uint32_t p1 = (uint32_t) s_tab[(w4 >> 16) & 0xFFu] | ((uint32_t) s_tab[(w4 >> 24) & 0xFFu] << 16);
                sumi = __dp4a((int) p0, q8[l + 0], sumi) - 128 * __dp4a(0x01010101, q8[l + 0], 0);
                sumi = __dp4a((int) p1, q8[l + 4], sumi) - 128 * __dp4a(0x01010101, q8[l + 4], 0);
            }
            acc += __half2float(b->d) * __low2float(hrow[kbx].ds) * (float) sumi;
        }
        acc = warp_sum(acc);
        if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = acc;
    }
}


template<int TG>
__global__ void __launch_bounds__(256) native_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_tok,
                                                        const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                        float* __restrict__ gate, float* __restrict__ up) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GU_ROWS + warp;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr = blob + (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; ++e) {
        const float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
        if (lane == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = s;
    }
}

// A mixed layer's half (gate: UP = false, up: UP = true) by its own type TG: the same rows, dot and stores as
// native_gu_kernel's for that half.  native_expert_grouped launches it twice where the gate and up types differ.
template<int TG, bool UP>
__global__ void __launch_bounds__(256) native_gu_half_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                             const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups,
                                                             const int32_t* __restrict__ ent_tok,
                                                             const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                             float* __restrict__ dst) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * GU_ROWS + warp;              // 0 .. n_ff
    if (r >= L.n_ff) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr = UP ? blob + L.up_off + (size_t) r * L.u_row : blob + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; ++e) {
        const float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
        if (lane == 0) dst[(size_t) e * L.n_ff + r] = s;
    }
}

// THE GROUP'S ENTRIES SHARE ONE WEIGHT FRAGMENT.  `native_gu_kernel` calls the whole dot per entry, so a group of
// e entries re-reads and re-unpacks the same 1760-byte row e times; here the fragment is unpacked once per
// (block, iqs) and then one accumulation per entry runs on it.  Each entry's accumulation is the same k sequence,
// lane-strided the same way, so its value is what row_dot<TG> produced - the change is scheduling, and
// research/mp22/expert_gemv_real_dot_bench.mu measures it at 1.35x an entry.
template<bool FAST>
__global__ void __launch_bounds__(256) native_gu_q5k_entries_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GU_ROWS + warp;
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const block_q5_K* wr = (const block_q5_K*) ((const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0) +
                                                (size_t) r * L.gu_row);
    const int nb = (int) (L.n_embd / QK_K), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int nent = e1 - e0;
    constexpr int kMaxEnt = 8;   // a group holds at most max_t * k entries
    float acc[kMaxEnt];
#pragma unroll
    for (int i = 0; i < kMaxEnt; ++i) acc[i] = 0.0f;
    for (int k = lane; k < nb * 16; k += 32) {
        const int kbx = k / 16, iqs = 2 * (k % 16);
        const block_q5_K* b = wr + kbx;
        int vl[2], vh[2];
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = (const int*) (b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        vl[0] = ql[0];
        vl[1] = ql[4];
        {
            const int base16 = lane & 16;
            const int own = (lane & 8) ? 0 : ((const int*) b->qh)[lane & 7];
            const unsigned mask = __activemask();
            const int o = (iqs / 2) % 4;
            vh[0] = __shfl_sync(mask, own, base16 + o, 32) >> bq8_offset;
            vh[1] = __shfl_sync(mask, own, base16 + o + 4, 32) >> bq8_offset;
        }
        const uint16_t* scales = (const uint16_t*) b->scales;
        const int j = bq8_offset / 2, jm = j & 1;
        const uint32_t s0 = scales[jm + 0], s2v = scales[jm + 2], s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2v & 0x3f3f) & ~hi) | (((s4 >> 4) & 0x0f0f) | ((s2v & 0xc0c0) >> 2)) & hi);
        const uint8_t* sc = (const uint8_t*) aux;
        const uint8_t* mm = sc + 2;
        const float2 dm5f = __half22float2(b->dm);
        // weight-side decode hoisted out of the entry loop
        int v0[QR5_K], v1[QR5_K], sv0[QR5_K], sv1[QR5_K];
#pragma unroll
        for (int q = 0; q < QR5_K; ++q) {
            const int vl0i = (vl[0] >> (4 * q)) & 0x0F0F0F0F, vl1i = (vl[1] >> (4 * q)) & 0x0F0F0F0F;
            const int vh0i = ((vh[0] >> q) << 4) & 0x10101010, vh1i = ((vh[1] >> q) << 4) & 0x10101010;
            v0[q] = vl0i | vh0i;
            v1[q] = vl1i | vh1i;
            if (FAST) {
                sv0[q] = (int) iq_udot((unsigned) v0[q], kIqOnes, 0u);
                sv1[q] = (int) iq_udot((unsigned) v1[q], kIqOnes, 0u);
            }
        }
        for (int e = e0; e < e1; ++e) {
            const block_q8_1* x = xq + (size_t) ent_tok[e] * xb;
            int u[2 * QR5_K];
            float d8[QR5_K];
#pragma unroll
            for (int q = 0; q < QR5_K; ++q) {
                const block_q8_1* bq8i = x + kbx * (QK_K / 32) + bq8_offset + q;
                d8[q] = __low2float(bq8i->ds);
                const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
                u[2 * q + 0] = q8[0];
                u[2 * q + 1] = q8[4];
            }
            float sumf_d = 0.0f, sumf_m = 0.0f;
            if (FAST) {
                unsigned ub[2 * QR5_K];
                int sb[2 * QR5_K];
#pragma unroll
                for (int i = 0; i < 2 * QR5_K; ++i) {
                    ub[i] = (unsigned) u[i] ^ 0x80808080u;
                    sb[i] = (int) iq_udot(ub[i], kIqOnes, 0u) - 512;
                }
#pragma unroll
                for (int q = 0; q < QR5_K; ++q) {
                    const int dot1 = (int) iq_udot((unsigned) v0[q], ub[2 * q + 0], 0u)
                                   + (int) iq_udot((unsigned) v1[q], ub[2 * q + 1], 0u)
                                   - 128 * (sv0[q] + sv1[q]);
                    const int dot2 = sb[2 * q + 0] + sb[2 * q + 1];
                    sumf_d += d8[q] * (dot1 * sc[q]);
                    sumf_m += d8[q] * (dot2 * mm[q]);
                }
            } else {
#pragma unroll
                for (int q = 0; q < QR5_K; ++q) {
                    const int dot1 = ggml_cuda_dp4a(v0[q], u[2 * q + 0], ggml_cuda_dp4a(v1[q], u[2 * q + 1], 0));
                    const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * q + 0], ggml_cuda_dp4a(0x01010101, u[2 * q + 1], 0));
                    sumf_d += d8[q] * (dot1 * sc[q]);
                    sumf_m += d8[q] * (dot2 * mm[q]);
                }
            }
            acc[e - e0] += dm5f.x * sumf_d - dm5f.y * sumf_m;
        }
    }
    for (int i = 0; i < nent; ++i) {
        float sv = acc[i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
        if (lane == 0) (is_up ? up : gate)[(size_t) (e0 + i) * L.n_ff + r] = sv;
    }
}



// The down projection has the same defect in the other direction: the group's entries share the IQ4_NL row they
// multiply, and the engine calls the whole dot per entry.  This kernel walks each row's blocks once and applies
// them to every entry of the group.  The activation of an entry is its own quantised swiglu row, so only the
// weight side is shared; each entry's accumulation order is row_dot's.
template<bool FAST>
__global__ void __launch_bounds__(256) native_down_entries_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= L.n_embd) return;
    const uint8_t* wr = (const uint8_t*) grp_ptr[g] + L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<20>::qk), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    constexpr int kMaxEnt = 8;
    float acc[kMaxEnt];
#pragma unroll
    for (int i = 0; i < kMaxEnt; ++i) acc[i] = 0.0f;
    for (int k = lane; k < nb * Fmt<20>::ipb; k += 32) {
        const int kbx = k / Fmt<20>::ipb, iqs = Fmt<20>::step * (k % Fmt<20>::ipb);
        if (FAST) {
            const block_iq4_nl* bq4 = (const block_iq4_nl*) wr + kbx;
            unsigned vbx[2], vby[2];
            int svx[2], svy[2];
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int aux = get_int_b2(bq4->qs, iqs + l);
                const int2 v = get_int_from_table_16(aux, kvalues_iq4nl);
                vbx[l] = (unsigned) v.x ^ 0x80808080u;
                vby[l] = (unsigned) v.y ^ 0x80808080u;
                svx[l] = (int) iq_udot(vbx[l], kIqOnes, 0u) - 512;
                svy[l] = (int) iq_udot(vby[l], kIqOnes, 0u) - 512;
            }
            const float dw = __half2float(bq4->d);
            for (int e = e0; e < e1; ++e) {
                const block_q8_1* hrow = hq + (size_t) e * hb;
                const int* q8 = (const int*) hrow[kbx].qs + iqs;
                int sumi = 0;
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const unsigned ub0 = (unsigned) q8[l + 0] ^ 0x80808080u;
                    const unsigned ub1 = (unsigned) q8[l + 4] ^ 0x80808080u;
                    const int su0 = (int) iq_udot(ub0, kIqOnes, 0u) - 512;
                    const int su1 = (int) iq_udot(ub1, kIqOnes, 0u) - 512;
                    const int U0 = (int) iq_udot(vbx[l], ub0, 0u);
                    const int U1 = (int) iq_udot(vby[l], ub1, 0u);
                    sumi += (U0 + U1) - 128 * (svx[l] + svy[l] + su0 + su1) - 131072;
                }
                const float d = dw * __low2float(hrow[kbx].ds);
                acc[e - e0] += d * (float) sumi;
            }
        } else {
            for (int e = e0; e < e1; ++e)
                acc[e - e0] += vec_dot_iq4_nl_q8_1(wr, hq + (size_t) e * hb + kbx, kbx, iqs);
        }
    }
    for (int i = 0; i < e1 - e0; ++i) {
        float sv = acc[i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
        if (lane == 0) out[(size_t) ent_dst[e0 + i] * L.n_embd + r] = sv;
    }
}


// Single-entry fast path for Q5_K gate/up (T=1, cap_entries <= 16): stages the group's single Q8_1
// activation row (biased u8, 16-byte sums, block scales) in shared memory, loads 16-byte qs/qh chunks via __ldg
// with 8 lanes/block (LPR=16, 2 rows/warp), and avoids warp shuffles on qh.
template<int NW, int LPR>
__launch_bounds__(NW * 32, 2)
__global__ void native_gu_q5k_e1_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    static_assert(32 % LPR == 0 && LPR >= 8);
    constexpr int RPW = 32 / LPR;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e1 <= e0) return;

    const int nb8 = (int) (L.n_embd >> 5), nblk = (int) (L.n_embd >> 8);
    extern __shared__ char shraw[];
    uint4* s_ub4 = reinterpret_cast<uint4*>(shraw);
    int* s_su16 = reinterpret_cast<int*>(s_ub4 + nb8 * 2);
    float* s_d8 = reinterpret_cast<float*>(s_su16 + nb8 * 2);

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_in_w = lane / LPR, l_in_r = lane & (LPR - 1);
    const int row = ((int) blockIdx.x * NW + warp) * RPW + r_in_w;
    const bool row_ok = row < 2 * (int) L.n_ff;
    const bool is_up = row >= (int) L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const block_q5_K* wr = row_ok
        ? (const block_q5_K*) ((const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0) + (size_t) r * L.gu_row)
        : nullptr;
    const bool aligned16 = (((uintptr_t) wr & 15) == 0);
    const int c = l_in_r & 7, chunk = c >> 1, half_idx = c & 1;
    const int b_step = LPR >> 3, b_init = l_in_r >> 3;
    const int sh0 = 2 * chunk, sh1 = 2 * chunk + 1;

    for (int e = e0; e < e1; ++e) {
        const block_q8_1* x = xq + (size_t) ent_tok[e] * nb8;
        for (int i = tid; i < nb8 * 2; i += NW * 32) {
            const int blk = i >> 1, h = i & 1;
            const int* q8 = (const int*) x[blk].qs + h * 4;
            const unsigned u0 = (unsigned) q8[0] ^ 0x80808080u;
            const unsigned u1 = (unsigned) q8[1] ^ 0x80808080u;
            const unsigned u2 = (unsigned) q8[2] ^ 0x80808080u;
            const unsigned u3 = (unsigned) q8[3] ^ 0x80808080u;
            s_ub4[i] = make_uint4(u0, u1, u2, u3);
            unsigned s = iq_udot(u0, kIqOnes, 0u);
            s = iq_udot(u1, kIqOnes, s);
            s = iq_udot(u2, kIqOnes, s);
            s = iq_udot(u3, kIqOnes, s);
            s_su16[i] = (int) s - 2048;
        }
        for (int i = tid; i < nb8; i += NW * 32) s_d8[i] = __low2float(x[i].ds);
        __syncthreads();

        float acc = 0.0f;
        if (row_ok) {
            for (int b = b_init; b < nblk; b += b_step) {
                const block_q5_K* blk = wr + b;
                uint4 ql4, qh4;
                if (aligned16) {
                    ql4 = __ldg(reinterpret_cast<const uint4*>(blk->qs + 32 * chunk + 16 * half_idx));
                    qh4 = __ldg(reinterpret_cast<const uint4*>(blk->qh + 16 * half_idx));
                } else {
                    const uint32_t* pl = reinterpret_cast<const uint32_t*>(blk->qs + 32 * chunk + 16 * half_idx);
                    const uint32_t* ph = reinterpret_cast<const uint32_t*>(blk->qh + 16 * half_idx);
                    ql4 = make_uint4(__ldg(pl), __ldg(pl + 1), __ldg(pl + 2), __ldg(pl + 3));
                    qh4 = make_uint4(__ldg(ph), __ldg(ph + 1), __ldg(ph + 2), __ldg(ph + 3));
                }
                const int x0 = (b * 8 + 2 * chunk) * 2 + half_idx;
                const int x1 = (b * 8 + 2 * chunk + 1) * 2 + half_idx;
                const uint4 ub0 = s_ub4[x0], ub1 = s_ub4[x1];
                const unsigned ql[4] = {ql4.x, ql4.y, ql4.z, ql4.w};
                const unsigned qh[4] = {qh4.x, qh4.y, qh4.z, qh4.w};
                const unsigned u0[4] = {ub0.x, ub0.y, ub0.z, ub0.w};
                const unsigned u1[4] = {ub1.x, ub1.y, ub1.z, ub1.w};
                unsigned dot0 = 0, sv0 = 0, dot1 = 0, sv1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned v0 = (ql[j] & 0x0f0f0f0fu) | (((qh[j] >> sh0) << 4) & 0x10101010u);
                    const unsigned v1 = ((ql[j] >> 4) & 0x0f0f0f0fu) | (((qh[j] >> sh1) << 4) & 0x10101010u);
                    dot0 = iq_udot(v0, u0[j], dot0);
                    sv0 = iq_udot(v0, kIqOnes, sv0);
                    dot1 = iq_udot(v1, u1[j], dot1);
                    sv1 = iq_udot(v1, kIqOnes, sv1);
                }
                const int dp0 = (int) dot0 - ((int) sv0 << 7);
                const int dp1 = (int) dot1 - ((int) sv1 << 7);
                const uint16_t* scales = (const uint16_t*) blk->scales;
                const int jm = chunk & 1;
                const uint32_t s0 = __ldg(scales + jm + 0);
                const uint32_t s2v = __ldg(scales + jm + 2);
                const uint32_t s4 = __ldg(scales + jm + 4);
                const uint32_t hi = (uint32_t) -(int32_t) (chunk >= 2);
                uint16_t aux[2];
                aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
                aux[1] = (uint16_t) (((s2v & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2v & 0xc0c0) >> 2)) & hi));
                const uint8_t* sc = (const uint8_t*) aux;
                const uint8_t* mm = sc + 2;
                const uint32_t dm32 = __ldg(reinterpret_cast<const uint32_t*>(&blk->dm));
                const float2 dm5f = __half22float2(*reinterpret_cast<const __half2*>(&dm32));
                const float d8_0 = s_d8[b * 8 + 2 * chunk];
                const float d8_1 = s_d8[b * 8 + 2 * chunk + 1];
                const float sumf_d = d8_0 * (float) (dp0 * (int) sc[0]) + d8_1 * (float) (dp1 * (int) sc[1]);
                const float sumf_m = d8_0 * (float) (s_su16[x0] * (int) mm[0]) + d8_1 * (float) (s_su16[x1] * (int) mm[1]);
                acc += dm5f.x * sumf_d - dm5f.y * sumf_m;
            }
        }
#pragma unroll
        for (int off = 1; off < LPR; off <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off, 32);
        if (l_in_r == 0 && row_ok) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = acc;
        if (e + 1 < e1) __syncthreads();
    }
}

// Single-entry fast path for IQ4_NL down (T=1, cap_entries <= 16): stages the entry's q8_1 row,
// precomputed half-block activation sums, and 256-entry 2-nibble IQ4 codebook (zero __byte_perm) in shared memory,
// using __ldg(uint16_t*) loads and 8 lanes/row.
template<int NW, int LPR>
__launch_bounds__(NW * 32, 1)
__global__ void native_down_iq4nl_e1_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    static_assert(32 % LPR == 0);
    constexpr int RPW = 32 / LPR;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e1 <= e0) return;

    const int nb = (int) (L.n_ff / 32);
    extern __shared__ char shraw[];
    float* s_dh = reinterpret_cast<float*>(shraw);
    unsigned* s_ub = reinterpret_cast<unsigned*>(s_dh + nb);
    int* s_su2 = reinterpret_cast<int*>(s_ub + nb * 8);
    uint32_t* s_tab32 = reinterpret_cast<uint32_t*>(s_su2 + nb * 2);

    const int tid = (int) threadIdx.x;
    for (int i = tid; i < 256; i += NW * 32) {
        const uint32_t lo = (uint8_t) (kvalues_iq4nl[i & 15] + 128);
        const uint32_t hi = (uint8_t) (kvalues_iq4nl[i >> 4] + 128);
        s_tab32[i] = lo | (hi << 16);
    }

    const int warp = tid >> 5, lane = tid & 31;
    const int r_in_w = lane / LPR, l_in_r = lane & (LPR - 1);
    const int r = ((int) blockIdx.x * NW + warp) * RPW + r_in_w;
    const bool row_ok = r < (int) L.n_embd;
    const block_iq4_nl* wr = row_ok
        ? (const block_iq4_nl*) ((const uint8_t*) grp_ptr[g] + L.down_off + (size_t) r * L.d_row)
        : nullptr;

    for (int e = e0; e < e1; ++e) {
        const block_q8_1* hrow = hq + (size_t) e * nb;
        for (int i = tid; i < nb * 8; i += NW * 32) {
            const int kbx = i >> 3, j = i & 7;
            s_ub[i] = (unsigned) ((const int*) hrow[kbx].qs)[j] ^ 0x80808080u;
        }
        for (int i = tid; i < nb; i += NW * 32) s_dh[i] = __low2float(hrow[i].ds);
        __syncthreads();
        for (int k = tid; k < nb * 2; k += NW * 32) {
            const int kbx = k >> 1, iqs = 2 * (k & 1);
            unsigned su = iq_udot(s_ub[kbx * 8 + iqs + 0], kIqOnes, 0u);
            su = iq_udot(s_ub[kbx * 8 + iqs + 1], kIqOnes, su);
            su = iq_udot(s_ub[kbx * 8 + iqs + 4], kIqOnes, su);
            su = iq_udot(s_ub[kbx * 8 + iqs + 5], kIqOnes, su);
            s_su2[k] = -128 * ((int) su - 2048);
        }
        __syncthreads();

        float acc = 0.0f;
        if (row_ok) {
            for (int k = l_in_r; k < nb * 2; k += LPR) {
                const int kbx = k >> 1, iqs = 2 * (k & 1);
                const uint16_t* p16 = reinterpret_cast<const uint16_t*>(wr + kbx);
                const uint16_t dh = __ldg(p16);
                unsigned dot = 0, sv = 0;
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const uint16_t w0 = __ldg(p16 + 1 + 2 * (iqs + l));
                    const uint16_t w1 = __ldg(p16 + 2 + 2 * (iqs + l));
                    const uint32_t p01 = s_tab32[w0 & 0xff] | (s_tab32[w0 >> 8] << 8);
                    const uint32_t p23 = s_tab32[w1 & 0xff] | (s_tab32[w1 >> 8] << 8);
                    const unsigned vbx = (p01 & 0x0000ffffu) | (p23 << 16);
                    const unsigned vby = (p01 >> 16) | (p23 & 0xffff0000u);
                    sv = iq_udot(vbx, kIqOnes, sv);
                    sv = iq_udot(vby, kIqOnes, sv);
                    dot = iq_udot(vbx, s_ub[kbx * 8 + iqs + l], dot);
                    dot = iq_udot(vby, s_ub[kbx * 8 + iqs + l + 4], dot);
                }
                const int sumi = (int) dot - ((int) sv << 7) + s_su2[k];
                acc += __half2float(*reinterpret_cast<const __half*>(&dh)) * s_dh[kbx] * (float) sumi;
            }
        }
#pragma unroll
        for (int off = 1; off < LPR; off <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off, 32);
        if (l_in_r == 0 && row_ok) out[(size_t) ent_dst[e] * L.n_embd + r] = acc;
        if (e + 1 < e1) __syncthreads();
    }
}

template<bool UP>
bool launch_gu_half(int ty, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
                    float* dst) {
#define MAYA_GU_HALF(T) case T: native_gu_half_kernel<T, UP><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, \
                                                                                  ent_tok, X, L, dst); return true;
    switch (ty) {
        MAYA_GU_HALF(10) MAYA_GU_HALF(11) MAYA_GU_HALF(12) MAYA_GU_HALF(13) MAYA_GU_HALF(14)
        MAYA_GU_HALF(16) MAYA_GU_HALF(17) MAYA_GU_HALF(18) MAYA_GU_HALF(19) MAYA_GU_HALF(20)
        MAYA_GU_HALF(21) MAYA_GU_HALF(22) MAYA_GU_HALF(23) MAYA_GU_HALF(29)
        default: return false;
    }
#undef MAYA_GU_HALF
}

// swiglu + q8_1 in one kernel: `h` is kept (the caller's scratch) and `y` gets the quantised form the down
// product reads.  The quantisation is quantize_q8_1_kernel's, block for block.
__global__ void swiglu_quant_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                    float* __restrict__ h, block_q8_1* __restrict__ y, float limit, long long n,
                                    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ grp_start,
                                    int64_t n_ff) {
    if (n_groups != nullptr && *n_groups <= 0) return;
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (n_groups != nullptr && grp_start != nullptr) {
        const int ng = *n_groups;
        const long long i0 = (long long) grp_start[0] * n_ff;
        const long long i1 = (long long) grp_start[ng] * n_ff;
        if (i < i0 || i >= i1) return;
    }
    float hv;
    if (limit == INFINITY) {
        const float g = gate[i];
        hv = (g / (1.0f + __expf(-g))) * up[i];
    } else {
        const float g = fminf(gate[i], limit);
        const float u = fminf(fmaxf(up[i], -limit), limit);
        hv = (g / (1.0f + expf(-g))) * u;
    }
    h[i] = hv;
    float amax = fabsf(hv), sum = hv;   // the very reduction quantize_q8_1_kernel does
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : fmaxf(-127.0f, fminf(127.0f, roundf(hv / d)));
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}
__global__ void swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                                      float limit, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // limit = +inf is the plain unclamped path (qwen4exp, __expf); a finite limit is GLM's clamped
    // swiglu, which needs the precise expf - glm_ffn's parity tolerance is tighter than the
    // intrinsic's argument-scaled error at the |g| ~ 30 the model's gates reach
    if (limit == INFINITY) {
        const float g = gate[i];
        h[i] = (g / (1.0f + __expf(-g))) * up[i];
        return;
    }
    const float g = fminf(gate[i], limit);
    const float u = fminf(fmaxf(up[i], -limit), limit);
    h[i] = (g / (1.0f + expf(-g))) * u;
}

template<int TD>
__global__ void __launch_bounds__(256) native_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_dst,
                                                          const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                          float* __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= L.n_embd) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr = blob + L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; ++e) {
        const float s = row_dot<TD>(wr, hq + (size_t) e * hb, nb, lane);
        if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s;
    }
}

// ---------------------------------------------------------------- q8_1 (quantize.cu)
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = fminf(amax / 127.0f, 65504.0f);   // finite in FP16 (upstream #1448); below that nothing changes
    const int8_t q = amax == 0.0f ? 0 : fmaxf(-127.0f, fminf(127.0f, roundf(xi / d)));
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

// ---------------------------------------------------------------- dequant (dequantize.cuh)
template<typename dst_t> __device__ __forceinline__ dst_t cvt(float v);
template<> __device__ __forceinline__ float cvt<float>(float v) { return v; }
template<> __device__ __forceinline__ __half cvt<__half>(float v) { return __float2half(v); }

template<typename dst_t>
__device__ void dq_iq2_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xxs* x = (const block_iq2_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* aux8 = (const uint8_t*) q2;
    const uint8_t* grid = (const uint8_t*) (iq2xxs_grid + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template<typename dst_t>
__device__ void dq_iq2_xs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xs* x = (const block_iq2_xs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* grid = (const uint8_t*) (iq2xs_grid + (q2[il] & 511));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template<typename dst_t>
__device__ void dq_iq2_s(const void* vx, int64_t ibs, dst_t* yy, int tid, const uint64_t* codebook = iq2s_grid) {
    const block_iq2_s* x = (const block_iq2_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint64_t grid = codebook[x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)];
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
    for (int j = 0; j < 8; ++j)
        y[j] = cvt<dst_t>(d * (uint8_t) (grid >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template<typename dst_t>
__device__ void dq_iq3_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid, const uint32_t* codebook = iq3xxs_grid) {
    const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* q3 = x[ibs].qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*) (x[ibs].qs + QK_K / 4) + 2 * ib;
    const uint32_t grid1 = codebook[q3[2 * il + 0]];
    const uint32_t grid2 = codebook[q3[2 * il + 1]];
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}
template<typename dst_t>
__device__ void dq_iq3_s(const void* vx, int64_t ibs, dst_t* yy, int tid, const uint32_t* codebook = iq3s_grid) {
    const block_iq3_s* x = (const block_iq3_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* qs = x[ibs].qs + 8 * ib;
    const uint32_t grid1 = codebook[qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)];
    const uint32_t grid2 = codebook[qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)];
    const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4 * ib + il];
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}
// One 128-value half of an IQ3_S superblock: `h` (0 or 1) selects the sub-blocks ib = 4*h .. 4*h + 3, whose
// values land at the chunk-local positions 0 .. 127 (a WK-128 chunk's own column space, not the superblock's
// 256).  `sub` in 0..15 picks the (il, ib&3) pair that dq_iq3_s reads from a lane's tid, so a warp's lanes
// 0..15 and 16..31 decode two rows at once and a lane still decodes the eight values per row that dq_iq3_s
// gives each of its 32.  d, qs, qh, scales and signs stay indexed by the superblock's sub-block ib, and the
// float d and the sign application are dq_iq3_s's own expressions.
template<typename dst_t>
__device__ void dq_iq3_s_half(const void* vx, int64_t ibs, int h, int sub, dst_t* yy, const uint32_t* codebook = iq3s_grid) {
    const block_iq3_s* x = (const block_iq3_s*) vx;
    const int il = sub >> 2, ib4 = sub & 3, ib = 4 * h + ib4;
    dst_t* y = yy + 32 * ib4 + 8 * il;
    const uint8_t* qs = x[ibs].qs + 8 * ib;
    const uint32_t grid1 = codebook[qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)];
    const uint32_t grid2 = codebook[qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)];
    const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4 * ib + il];
    if constexpr (std::is_same_v<dst_t, __half>) {
        // the eight values are contiguous and eight-aligned: four aligned half2 stores, not eight
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const float l0 = d * (float) (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            const float l1 = d * (float) (uint8_t) (grid1 >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 1] ? -1.f : 1.f);
            const float h0 = d * (float) (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            const float h1 = d * (float) (uint8_t) (grid2 >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 5] ? -1.f : 1.f);
            *reinterpret_cast<__half2*>(y + j) = __floats2half2_rn(l0, l1);
            *reinterpret_cast<__half2*>(y + j + 4) = __floats2half2_rn(h0, h1);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            y[j + 0] = cvt<dst_t>(d * (float) (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
            y[j + 4] = cvt<dst_t>(d * (float) (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
        }
    }
}
// The same 128-value half for IQ3_XXS: `h` and `sub` give the sub-block ib = 4*h + (sub & 3) and the value group
// il = sub >> 2 exactly as dq_iq3_s_half, and the codebook, the four-bit gas scale (aux32 bits 28..31) and the
// seven-bit sign group (bits 7*il .. 7*il + 6) are dq_iq3_xxs's own expressions.  Its grid1 holds y[0..3] and
// grid2 y[4..7], so the half path splits the same way dq_iq3_s_half's does.
template<typename dst_t>
__device__ void dq_iq3_xxs_half(const void* vx, int64_t ibs, int h, int sub, dst_t* yy, const uint32_t* codebook = iq3xxs_grid) {
    const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
    const int il = sub >> 2, ib4 = sub & 3, ib = 4 * h + ib4;
    dst_t* y = yy + 32 * ib4 + 8 * il;
    const uint8_t* q3 = x[ibs].qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*) (x[ibs].qs + QK_K / 4) + 2 * ib;
    const uint32_t grid1 = codebook[q3[2 * il + 0]];
    const uint32_t grid2 = codebook[q3[2 * il + 1]];
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    if constexpr (std::is_same_v<dst_t, __half>) {
        // the eight values are contiguous and eight-aligned: four aligned half2 stores, not eight
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const float l0 = d * (float) (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            const float l1 = d * (float) (uint8_t) (grid1 >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 1] ? -1.f : 1.f);
            const float h0 = d * (float) (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            const float h1 = d * (float) (uint8_t) (grid2 >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 5] ? -1.f : 1.f);
            *reinterpret_cast<__half2*>(y + j) = __floats2half2_rn(l0, l1);
            *reinterpret_cast<__half2*>(y + j + 4) = __floats2half2_rn(h0, h1);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            y[j + 0] = cvt<dst_t>(d * (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
            y[j + 4] = cvt<dst_t>(d * (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
        }
    }
}
// And the same 128-value half for IQ2_XXS (Maya-S's gate/up matrices, the larger half of the expert weight): `h`,
// `sub`, `il`, `ib4` and the output mapping are dq_iq3_xxs_half's, while IQ2_XXS keeps TWO 8-value groups per
// 16-value sub-block (its aux32 packs seven sign bits for each of four groups, not eight for two), at qs[4*ib + il]
// and qs[4*ib + il + 2].  Its eight values per group are contiguous and eight-aligned: four half2 stores.
template<typename dst_t>
__device__ void dq_iq2_xxs_half(const void* vx, int64_t ibs, int h, int sub, dst_t* yy,
                                const uint64_t* codebook = iq2xxs_grid) {
    const block_iq2_xxs* x = (const block_iq2_xxs*) vx;
    const int il = sub >> 2, ib4 = sub & 3, ib = 4 * h + ib4;
    dst_t* y = yy + 32 * ib4 + 8 * il;
    // ggml's sub-block walk is x.qs + 4*ib32 on a uint16_t* qs (8 bytes a step, 8 steps over the 64-byte qs):
    // q2[0..1] are aux32[0] (the four grid indices, as bytes) and q2[2..3] are aux32[1] (the 4-bit scale and the
    // seven sign bits per group) - the same expressions as ggml's dequantize_row_iq2_xxs.
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* aux8 = (const uint8_t*) q2;
    const uint8_t* grid = (const uint8_t*) (codebook + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    if constexpr (std::is_same_v<dst_t, __half>) {
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const float l0 = d * (float) grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            const float l1 = d * (float) grid[j + 1] * (signs & kmask_iq2xs[j + 1] ? -1.f : 1.f);
            *reinterpret_cast<__half2*>(y + j) = __floats2half2_rn(l0, l1);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            y[j] = cvt<dst_t>(d * (float) grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}
// And the same 128-value half for IQ2_S: `h`, `sub`, `il`, `ib4` and the output mapping are dq_iq3_s_half's, while
// the 1024-entry 64-bit grid, the nibble scale (bits 0..3 for il 0/1, 4..7 for il 2/3) and the sign byte at
// qs[QK_K/8 + 4*ib + il] are dq_iq2_s's own expressions.  Its eight values are one contiguous group, so the half
// path is four half2 stores with nothing split between two grids.
template<typename dst_t>
__device__ void dq_iq2_s_half(const void* vx, int64_t ibs, int h, int sub, dst_t* yy, const uint64_t* codebook = iq2s_grid) {
    const block_iq2_s* x = (const block_iq2_s*) vx;
    const int il = sub >> 2, ib4 = sub & 3, ib = 4 * h + ib4;
    dst_t* y = yy + 32 * ib4 + 8 * il;
    const uint64_t grid = codebook[x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)];
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
    if constexpr (std::is_same_v<dst_t, __half>) {
        // the eight values are contiguous and eight-aligned: four aligned half2 stores, not eight
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const float l0 = d * (float) (uint8_t) (grid >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            const float l1 = d * (float) (uint8_t) (grid >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 1] ? -1.f : 1.f);
            *reinterpret_cast<__half2*>(y + j) = __floats2half2_rn(l0, l1);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            y[j] = cvt<dst_t>(d * (uint8_t) (grid >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}
template<typename dst_t>
__device__ void dq_iq1_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq1_s* x = (const block_iq1_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const float delta = x[ibs].qh[ib] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const float d = (float) x[ibs].d * (2 * ((x[ibs].qh[ib] >> 12) & 7) + 1);
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*) grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[ib] >> 3 * il) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}
template<typename dst_t>
__device__ void dq_iq1_m(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq1_m* x = (const block_iq1_m*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* sc = (const uint16_t*) x[ibs].scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int64_t ib16 = 2 * ib + il / 2;
    const float d = (float) scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = x[ibs].qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*) grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}
template<typename dst_t>
__device__ void dq_iq4_nl(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq4_nl* x = (const block_iq4_nl*) vx + ibs * (QK_K / QK4_NL);
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* q4 = x[ib].qs + 4 * il;
    const float d = (float) x[ib].d;
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
        y[j + 16] = cvt<dst_t>(d * kvalues_iq4nl[q4[j] >> 4]);
    }
}
// Q3_K (the Q2_0 file's token_embd): llama.cpp's dequantize_block_q3_K, its 64 threads folded onto 32
template<typename dst_t>
__device__ void dq_q3_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q3_K* x = (const block_q3_K*) vx + ibs;
    for (int tt = tid; tt < 64; tt += 32) {
        const int r = tt / 4, t2 = r / 2, is0 = r % 2;
        const int l0 = 16 * is0 + 4 * (tt % 4);
        const int n = t2 / 4, j = t2 - 4 * n;
        const uint8_t m = (uint8_t) (1 << (4 * n + j));
        const int is = 8 * n + 2 * j + is0;
        const int shift = 2 * j;
        const int8_t us = is < 4  ? (int8_t) ((x->scales[is - 0] & 0xF) | (((x->scales[is + 8] >> 0) & 3) << 4)) :
                          is < 8  ? (int8_t) ((x->scales[is - 0] & 0xF) | (((x->scales[is + 4] >> 2) & 3) << 4)) :
                          is < 12 ? (int8_t) ((x->scales[is - 8] >> 4) | (((x->scales[is + 0] >> 4) & 3) << 4)) :
                                    (int8_t) ((x->scales[is - 8] >> 4) | (((x->scales[is - 4] >> 6) & 3) << 4));
        const float dl = (float) x->d * (us - 32);
        dst_t* y = yy + 128 * n + 32 * j;
        const uint8_t* q = x->qs + 32 * n;
        const uint8_t* hm = x->hmask;
        for (int l = l0; l < l0 + 4; ++l) y[l] = cvt<dst_t>(dl * ((int8_t) ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)));
    }
}
template<typename dst_t>
__device__ void dq_iq4_xs(const void* vx, int64_t ibs, dst_t* yy, int tid, const int8_t* codebook = kvalues_iq4nl) {
    const block_iq4_xs* x = (const block_iq4_xs*) vx + ibs;
    const int il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* q4 = x->qs + 16 * ib + 4 * il;
    const float d = (float) x->d * ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * codebook[q4[j] & 0xf]);
        y[j + 16] = cvt<dst_t>(d * codebook[q4[j] >> 4]);
    }
}
template<typename dst_t>
__device__ void dq_q2_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    // one "superblock" = 256 values = 4 blocks of 64; thread tid writes 8 values
    const block_q2_0* x = (const block_q2_0*) vx + ibs * 4;
    const int b = tid / 8, part = tid % 8;          // block 0..3, 8 values each
    const float d = (float) x[b].d;
    for (int j = 0; j < 8; ++j) {
        const int i = part * 8 + j;
        const int code = (x[b].qs[i / 4] >> ((i % 4) * 2)) & 3;
        yy[b * 64 + i] = cvt<dst_t>(d * (float) (code - 1));
    }
}

// Q5_0 (llama.cpp's dequantize_q5_0): 8 blocks of 32 per "superblock" of 256, laid out like dq_iq4_nl
template<typename dst_t>
__device__ void dq_q5_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_0* x = (const block_q5_0*) vx + ibs * (QK_K / QK5_0);
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* qs = x[ib].qs + 4 * il;
    const uint32_t qh = (uint32_t) x[ib].qh[0] | ((uint32_t) x[ib].qh[1] << 8) | ((uint32_t) x[ib].qh[2] << 16) |
                        ((uint32_t) x[ib].qh[3] << 24);
    const float d = (float) x[ib].d;
    for (int j = 0; j < 4; ++j) {
        const int k = 4 * (int) il + j;
        const int x0 = (qs[j] & 0xf) | (((qh >> k) << 4) & 0x10);
        const int x1 = (qs[j] >> 4) | ((qh >> (k + 12)) & 0x10);
        y[j + 0] = cvt<dst_t>((x0 - 16) * d);
        y[j + 16] = cvt<dst_t>((x1 - 16) * d);
    }
}

// Q5_K (llama.cpp's dequantize_row_q5_K): 256 values = 8 sub-blocks of 32; thread tid (0..31) handles lane tid across all 8 sub-blocks.
template<typename dst_t>
__device__ void dq_q5_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_K* x = (const block_q5_K*) vx + ibs;
    const float2 dm = __half22float2(x->dm);
    const uint8_t* qsc = x->scales;
    const uint8_t qhl = x->qh[tid];
#pragma unroll
    for (int gi = 0; gi < 8; ++gi) {
        int sc, m;
        if (gi < 4) {
            sc = qsc[gi] & 63;
            m = qsc[gi + 4] & 63;
        } else {
            sc = (qsc[gi + 4] & 0xF) | ((qsc[gi - 4] >> 6) << 4);
            m = (qsc[gi + 4] >> 4) | ((qsc[gi] >> 6) << 4);
        }
        const float d1 = dm.x * (float) sc;
        const float m1 = dm.y * (float) m;
        const int j64 = gi >> 1;
        const int hi = gi & 1;
        const uint8_t qbyte = x->qs[32 * j64 + tid];
        const int nib = hi ? (qbyte >> 4) : (qbyte & 0xF);
        const int q = nib | (((qhl >> gi) & 1) << 4);
        yy[gi * 32 + tid] = cvt<dst_t>(d1 * (float) q - m1);
    }
}

// ---- Vectorized __half dequantizers: one warp (32 lanes) decodes one 256-value superblock.
// Q5_K: lane -> sub-block gi = lane >> 2 (0..7), 8 contiguous columns c0 = (lane & 3) * 8.  Each lane
// reads 8 qs bytes and 8 qh bytes as aligned uint2 and writes its 8 halfs as one aligned uint4; the
// warp's 32 uint4 stores cover the whole 512-byte block contiguously.  Values are dq_q5_k's own.
__device__ __forceinline__ uint32_t half2_bits(float a, float b) {
    union { __half2 h; uint32_t u; } v;
    v.h = __floats2half2_rn(a, b);
    return v.u;
}
__device__ __forceinline__ void dq_q5_k_half_warp(const void* vx, int64_t ibs, __half* yy, int lane) {
    const block_q5_K* x = (const block_q5_K*) vx + ibs;
    const float2 dm = __half22float2(x->dm);
    const uint8_t* qsc = x->scales;
    const int gi = lane >> 2;
    const int c0 = (lane & 3) * 8;
    int sc, m;
    if (gi < 4) {
        sc = qsc[gi] & 63;
        m = qsc[gi + 4] & 63;
    } else {
        sc = (qsc[gi + 4] & 0xF) | ((qsc[gi - 4] >> 6) << 4);
        m = (qsc[gi + 4] >> 4) | ((qsc[gi] >> 6) << 4);
    }
    const float d1 = dm.x * (float) sc;
    const float m1 = dm.y * (float) m;
    const uint2 qsb = *reinterpret_cast<const uint2*>(x->qs + 32 * (gi >> 1) + c0);
    const uint2 qhb = *reinterpret_cast<const uint2*>(x->qh + c0);
    const uint32_t qsw[2] = {qsb.x, qsb.y};
    const uint32_t qhw[2] = {qhb.x, qhb.y};
    const int hi = gi & 1;
    float v[8];
#pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int qb = (int) ((qsw[wi] >> (8 * j)) & 0xFFu);
            const int nib = hi ? (qb >> 4) : (qb & 0xF);
            const int bit = (int) ((qhw[wi] >> (8 * j + gi)) & 1u);
            const int q = nib | (bit << 4);
            v[4 * wi + j] = d1 * (float) q - m1;
        }
    }
    uint4 out;
    out.x = half2_bits(v[0], v[1]);
    out.y = half2_bits(v[2], v[3]);
    out.z = half2_bits(v[4], v[5]);
    out.w = half2_bits(v[6], v[7]);
    *reinterpret_cast<uint4*>(yy + gi * 32 + c0) = out;
}
// IQ4_NL: lane -> block ib = lane >> 2 (0..7), segment h = lane & 3: 0/1 the low nibbles of
// qs[0..7] / qs[8..15] (values 0..15), 2/3 the high nibbles (values 16..31).  Each lane writes 8
// contiguous halfs as one aligned uint4; the 4 lanes of a block cover its 32 values (64 bytes) in order.
__device__ __forceinline__ void dq_iq4_nl_half_warp(const void* vx, int64_t ibs, __half* yy, int lane) {
    const block_iq4_nl* x = (const block_iq4_nl*) vx + ibs * (QK_K / QK4_NL);
    const int ib = lane >> 2;
    const int h = lane & 3;
    const bool high = h >= 2;
    const uint8_t* q4 = x[ib].qs + (h & 1) * 8;
    const float d = (float) x[ib].d;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t qb = q4[j];
        const int nib = high ? (qb >> 4) : (qb & 0xF);
        v[j] = d * (float) kvalues_iq4nl[nib];
    }
    uint4 out;
    out.x = half2_bits(v[0], v[1]);
    out.y = half2_bits(v[2], v[3]);
    out.z = half2_bits(v[4], v[5]);
    out.w = half2_bits(v[6], v[7]);
    *reinterpret_cast<uint4*>(yy + 32 * ib + 8 * h) = out;
}
template<typename dst_t>
__device__ __forceinline__ void dq_dispatch(int ty, const void* vx, int64_t ibs, dst_t* y, int tid) {
    switch (ty) {
        case 6: dq_q5_0(vx, ibs, y, tid); break;
        case 13: dq_q5_k(vx, ibs, y, tid); break;
        case 16: dq_iq2_xxs(vx, ibs, y, tid); break;
        case 17: dq_iq2_xs(vx, ibs, y, tid); break;
        case 18: dq_iq3_xxs(vx, ibs, y, tid); break;
        case 20: dq_iq4_nl(vx, ibs, y, tid); break;
        case 21: dq_iq3_s(vx, ibs, y, tid); break;
        case 22: dq_iq2_s(vx, ibs, y, tid); break;
        case 29: dq_iq1_m(vx, ibs, y, tid); break;
        case 19: dq_iq1_s(vx, ibs, y, tid); break;
        case 23: dq_iq4_xs(vx, ibs, y, tid); break;
        case 11: dq_q3_k(vx, ibs, y, tid); break;
        case 42: dq_q2_0(vx, ibs, y, tid); break;
        default: break;
    }
}

// flat: superblock i -> y + 256 i.  Each warp decodes one superblock; DQ_WARPS warps per CTA.
constexpr int DQ_WARPS = 4;
template<typename dst_t, int WARPS>
__global__ void dequant_flat_kernel(int ty, const void* __restrict__ vx, dst_t* __restrict__ y, int64_t nb) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t i = (int64_t) blockIdx.x * WARPS + warp;
    if (i < nb) dq_dispatch<dst_t>(ty, vx, i, y + i * QK_K, lane);
}
template<int WARPS>
__global__ void dequant_q5k_flat_half_kernel(const void* __restrict__ vx, __half* __restrict__ y, int64_t nb) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t i = (int64_t) blockIdx.x * WARPS + warp;
    if (i < nb) dq_q5_k_half_warp(vx, i, y + i * QK_K, lane);
}
template<int WARPS>
__global__ void dequant_iq4nl_flat_half_kernel(const void* __restrict__ vx, __half* __restrict__ y, int64_t nb) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t i = (int64_t) blockIdx.x * WARPS + warp;
    if (i < nb) dq_iq4_nl_half_warp(vx, i, y + i * QK_K, lane);
}
// gate/up: superblock i of a role matrix (n_embd/256 per row) -> interleaved row 2r + parity
template<int WARPS>
__global__ void dequant_gu_kernel(int ty, const void* __restrict__ gate, const void* __restrict__ up, int per_row,
                                  int64_t total, __half* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t i = blockIdx.x * (uint32_t) WARPS + (uint32_t) warp;
    if (i >= (uint32_t) total) return;
    const int parity = blockIdx.y;
    const uint32_t r = i / (uint32_t) per_row;
    const uint32_t c = i - r * (uint32_t) per_row;
    const int64_t off = ((2 * (int64_t) r + parity) * (int64_t) per_row + (int64_t) c) * QK_K;
    dq_dispatch<__half>(ty, parity ? up : gate, (int64_t) i, y + off, lane);
}
template<int WARPS>
__global__ void dequant_q5k_gu_kernel(const void* __restrict__ gate, const void* __restrict__ up, int per_row,
                                      int64_t total, __half* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t i = blockIdx.x * (uint32_t) WARPS + (uint32_t) warp;
    if (i >= (uint32_t) total) return;
    const int parity = blockIdx.y;
    const uint32_t r = i / (uint32_t) per_row;
    const uint32_t c = i - r * (uint32_t) per_row;
    const int64_t off = ((2 * (int64_t) r + parity) * (int64_t) per_row + (int64_t) c) * QK_K;
    dq_q5_k_half_warp(parity ? up : gate, (int64_t) i, y + off, lane);
}
template<int WARPS>
__global__ void dequant_iq4nl_gu_kernel(const void* __restrict__ gate, const void* __restrict__ up, int per_row,
                                        int64_t total, __half* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t i = blockIdx.x * (uint32_t) WARPS + (uint32_t) warp;
    if (i >= (uint32_t) total) return;
    const int parity = blockIdx.y;
    const uint32_t r = i / (uint32_t) per_row;
    const uint32_t c = i - r * (uint32_t) per_row;
    const int64_t off = ((2 * (int64_t) r + parity) * (int64_t) per_row + (int64_t) c) * QK_K;
    dq_iq4_nl_half_warp(parity ? up : gate, (int64_t) i, y + off, lane);
}

// dequant_gu_kernel for a mixed layer: the gate blocks by tg, the up blocks by tu (the same interleaved rows)
template<int WARPS>
__global__ void dequant_gu2_kernel(int tg, int tu, const void* __restrict__ gate, const void* __restrict__ up,
                                   int per_row, int64_t total, __half* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t i = blockIdx.x * (uint32_t) WARPS + (uint32_t) warp;
    if (i >= (uint32_t) total) return;
    const int parity = blockIdx.y;
    const uint32_t r = i / (uint32_t) per_row;
    const uint32_t c = i - r * (uint32_t) per_row;
    const int64_t off = ((2 * (int64_t) r + parity) * (int64_t) per_row + (int64_t) c) * QK_K;
    dq_dispatch<__half>(parity ? tu : tg, parity ? up : gate, (int64_t) i, y + off, lane);
}

struct IqPtrBatch {
    const void* ptr[kIqDequantBatchMax] = {};
};

// FAST_MODE: 0 = generic dq_dispatch, 1 = Q5_K half_warp, 2 = IQ4_NL half_warp
template<int WARPS, int FAST_MODE>
__global__ void dequant_flat_batch_kernel(int ty, IqPtrBatch srcs, int64_t nb, __half* __restrict__ y_base,
                                          size_t dst_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t i = (int64_t) blockIdx.x * WARPS + warp;
    if (i >= nb) return;
    const void* vx = srcs.ptr[blockIdx.y];
    __half* dst = y_base + (size_t) blockIdx.y * dst_stride + i * QK_K;
    if constexpr (FAST_MODE == 1) dq_q5_k_half_warp(vx, i, dst, lane);
    else if constexpr (FAST_MODE == 2) dq_iq4_nl_half_warp(vx, i, dst, lane);
    else dq_dispatch<__half>(ty, vx, i, dst, lane);
}

template<int WARPS, int FAST_MODE>
__global__ void dequant_gu_batch_kernel(int tg, int tu, IqPtrBatch gates, IqPtrBatch ups, int per_row, int64_t total,
                                        __half* __restrict__ y_base, size_t dst_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t i = blockIdx.x * (uint32_t) WARPS + (uint32_t) warp;
    if (i >= (uint32_t) total) return;
    const int parity = blockIdx.y;
    const int b = blockIdx.z;
    const uint32_t r = i / (uint32_t) per_row;
    const uint32_t c = i - r * (uint32_t) per_row;
    const int64_t off = ((2 * (int64_t) r + parity) * (int64_t) per_row + (int64_t) c) * QK_K;
    const void* vx = parity ? ups.ptr[b] : gates.ptr[b];
    __half* dst = y_base + (size_t) b * dst_stride + off;
    if constexpr (FAST_MODE == 1) dq_q5_k_half_warp(vx, (int64_t) i, dst, lane);
    else if constexpr (FAST_MODE == 2) dq_iq4_nl_half_warp(vx, (int64_t) i, dst, lane);
    else dq_dispatch<__half>(parity ? tu : tg, vx, (int64_t) i, dst, lane);
}


// Coalesced uint4-smem IQ4_NL batch dequant: 32 superblocks (4,608 B = 288 uint4s) loaded coalesced into smem.
template<int NSB, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) dequant_flat_iq4nl_u4_smem_kernel(
    IqPtrBatch srcs, int64_t nb, __half* __restrict__ y_base, size_t dst_stride) {
    constexpr int TH = WARPS * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int b = blockIdx.y;
    const int64_t i0 = (int64_t) blockIdx.x * NSB;
    const int valid = (i0 + NSB <= nb) ? NSB : (int) (nb - i0);
    if (valid <= 0) return;

    __shared__ uint4 smem[NSB * 9];
    __shared__ float slut[16];
    if (tid < 16) slut[tid] = (float) kvalues_iq4nl[tid];
    const uint4* src = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(srcs.ptr[b]) + i0 * 144);
    const int n_u4 = valid * 9;
    for (int idx = tid; idx < n_u4; idx += TH) smem[idx] = __ldg(src + idx);
    __syncthreads();

    __half* yb = y_base + (size_t) b * dst_stride;
    const block_iq4_nl* sbx = reinterpret_cast<const block_iq4_nl*>(smem);
    const int ib = lane >> 2, h = lane & 3;
    const bool high = h >= 2;
    for (int s = warp; s < valid; s += WARPS) {
        const block_iq4_nl* x = sbx + s * 8;
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(x[ib].qs + (h & 1) * 8);
        const float d = (float) x[ib].d;
        uint4 out;
        uint32_t* op = reinterpret_cast<uint32_t*>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t w = q16[j];
            const uint8_t b0 = (uint8_t) (w & 0xFFu), b1 = (uint8_t) (w >> 8);
            op[j] = half2_bits(d * slut[high ? (b0 >> 4) : (b0 & 0xF)],
                               d * slut[high ? (b1 >> 4) : (b1 & 0xF)]);
        }
        *reinterpret_cast<uint4*>(yb + (i0 + s) * QK_K + 32 * ib + 8 * h) = out;
    }
}

// Coalesced uint4-smem Q5_K gate/up batch dequant specialized for per_row == 10 (n_embd == 2560).
template<int ROWS>
__global__ void __launch_bounds__(256) dequant_gu_q5k_u4_smem_10_kernel(
    IqPtrBatch gates, IqPtrBatch ups, int n_ff, __half* __restrict__ y_base, size_t dst_stride) {
    constexpr int SB = ROWS * 10;
    constexpr int U4_CNT = (SB * 176) / 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int parity = blockIdx.y, b = blockIdx.z;
    const int r0 = blockIdx.x * ROWS;
    const int r_cnt = (r0 + ROWS <= n_ff) ? ROWS : (n_ff - r0);
    if (r_cnt <= 0) return;

    __shared__ uint4 smem[U4_CNT];
    const uint4* src = reinterpret_cast<const uint4*>(
        static_cast<const block_q5_K*>(parity ? ups.ptr[b] : gates.ptr[b]) + (size_t) r0 * 10);
    const int n_u4 = (r_cnt * 10 * 176) / 16;
    for (int idx = tid; idx < n_u4; idx += 256) smem[idx] = __ldg(src + idx);
    __syncthreads();

    __half* yb = y_base + (size_t) b * dst_stride;
    const int sb_cnt = r_cnt * 10;
    const block_q5_K* sbx = reinterpret_cast<const block_q5_K*>(smem);
    const int gi = lane >> 2, c0 = (lane & 3) * 8, hi = gi & 1;

    for (int s = warp; s < sb_cnt; s += 8) {
        const block_q5_K* x = sbx + s;
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&x->dm));
        const uint32_t* sc_u = reinterpret_cast<const uint32_t*>(x->scales);
        const uint32_t s0 = sc_u[0], s1 = sc_u[1], s2 = sc_u[2];
        int sc, m;
        if (gi < 4) { sc = (s0 >> (8 * gi)) & 63; m = (s1 >> (8 * gi)) & 63; }
        else {
            const int g4 = gi - 4;
            sc = ((s2 >> (8 * g4)) & 0xF) | (((s0 >> (8 * g4 + 6)) & 3) << 4);
            m = ((s2 >> (8 * g4 + 4)) & 0xF) | (((s1 >> (8 * g4 + 6)) & 3) << 4);
        }
        const float d1 = dm.x * (float) sc, m1 = dm.y * (float) m;
        const uint2 qsb = *reinterpret_cast<const uint2*>(x->qs + 32 * (gi >> 1) + c0);
        const uint2 qhb = *reinterpret_cast<const uint2*>(x->qh + c0);
        const uint32_t qsw[2] = {qsb.x, qsb.y}, qhw[2] = {qhb.x, qhb.y};
        uint4 out;
        uint32_t* op = reinterpret_cast<uint32_t*>(&out);
#pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            float vf[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int qb = (int) ((qsw[wi] >> (8 * j)) & 0xFFu);
                const int nib = hi ? (qb >> 4) : (qb & 0xF);
                const int bit = (int) ((qhw[wi] >> (8 * j + gi)) & 1u);
                vf[j] = d1 * (float) (nib | (bit << 4)) - m1;
            }
            op[2 * wi] = half2_bits(vf[0], vf[1]);
            op[2 * wi + 1] = half2_bits(vf[2], vf[3]);
        }
        const int r_loc = s / 10, c = s - r_loc * 10;
        const int r = r0 + r_loc;
        const int64_t off = ((2 * (int64_t) r + parity) * 10 + (int64_t) c) * QK_K;
        *reinterpret_cast<uint4*>(yb + off + gi * 32 + c0) = out;
    }
}

// Generic coalesced uint4-smem Q5_K gate/up batch dequant (any per_row).
template<int NSB, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) dequant_gu_q5k_u4_smem_gen_kernel(
    IqPtrBatch gates, IqPtrBatch ups, int per_row, int64_t total,
    __half* __restrict__ y_base, size_t dst_stride) {
    constexpr int TH = WARPS * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int parity = blockIdx.y, b = blockIdx.z;
    const int64_t i0 = (int64_t) blockIdx.x * NSB;
    const int valid = (i0 + NSB <= total) ? NSB : (int) (total - i0);
    if (valid <= 0) return;

    __shared__ uint4 smem[NSB * 11];
    const uint4* src = reinterpret_cast<const uint4*>(
        static_cast<const block_q5_K*>(parity ? ups.ptr[b] : gates.ptr[b]) + i0);
    const int n_u4 = valid * 11;
    for (int idx = tid; idx < n_u4; idx += TH) smem[idx] = __ldg(src + idx);
    __syncthreads();

    __half* yb = y_base + (size_t) b * dst_stride;
    const block_q5_K* sbx = reinterpret_cast<const block_q5_K*>(smem);
    const int gi = lane >> 2, c0 = (lane & 3) * 8, hi = gi & 1;

    for (int s = warp; s < valid; s += WARPS) {
        const block_q5_K* x = sbx + s;
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&x->dm));
        const uint32_t* sc_u = reinterpret_cast<const uint32_t*>(x->scales);
        const uint32_t s0 = sc_u[0], s1 = sc_u[1], s2 = sc_u[2];
        int sc, m;
        if (gi < 4) { sc = (s0 >> (8 * gi)) & 63; m = (s1 >> (8 * gi)) & 63; }
        else {
            const int g4 = gi - 4;
            sc = ((s2 >> (8 * g4)) & 0xF) | (((s0 >> (8 * g4 + 6)) & 3) << 4);
            m = ((s2 >> (8 * g4 + 4)) & 0xF) | (((s1 >> (8 * g4 + 6)) & 3) << 4);
        }
        const float d1 = dm.x * (float) sc, m1 = dm.y * (float) m;
        const uint2 qsb = *reinterpret_cast<const uint2*>(x->qs + 32 * (gi >> 1) + c0);
        const uint2 qhb = *reinterpret_cast<const uint2*>(x->qh + c0);
        const uint32_t qsw[2] = {qsb.x, qsb.y}, qhw[2] = {qhb.x, qhb.y};
        uint4 out;
        uint32_t* op = reinterpret_cast<uint32_t*>(&out);
#pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            float vf[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int qb = (int) ((qsw[wi] >> (8 * j)) & 0xFFu);
                const int nib = hi ? (qb >> 4) : (qb & 0xF);
                const int bit = (int) ((qhw[wi] >> (8 * j + gi)) & 1u);
                vf[j] = d1 * (float) (nib | (bit << 4)) - m1;
            }
            op[2 * wi] = half2_bits(vf[0], vf[1]);
            op[2 * wi + 1] = half2_bits(vf[2], vf[3]);
        }
        const uint32_t i = (uint32_t) (i0 + s);
        const uint32_t r = i / (uint32_t) per_row, c = i - r * (uint32_t) per_row;
        const int64_t off = ((2 * (int64_t) r + parity) * (int64_t) per_row + (int64_t) c) * QK_K;
        *reinterpret_cast<uint4*>(yb + off + gi * 32 + c0) = out;
    }
}

bool is_iq(int t) { return t == 16 || t == 17 || t == 18 || t == 19 || t == 20 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 || t == 11; }

}  // namespace

bool iq_supported(int t) noexcept { return is_iq(t); }

size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 2: return (size_t) (n / 32) * sizeof(block_q4_0);
        case 6: return (size_t) (n / 32) * sizeof(block_q5_0);
        case 8: return (size_t) (n / 32) * sizeof(block_q8_0);
        case 12: return (size_t) (n / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n / 256) * sizeof(block_q6_K);
        case 16: return (size_t) (n / 256) * sizeof(block_iq2_xxs);
        case 17: return (size_t) (n / 256) * sizeof(block_iq2_xs);
        case 18: return (size_t) (n / 256) * sizeof(block_iq3_xxs);
        case 20: return (size_t) (n / 32) * sizeof(block_iq4_nl);
        case 21: return (size_t) (n / 256) * sizeof(block_iq3_s);
        case 22: return (size_t) (n / 256) * sizeof(block_iq2_s);
        case 29: return (size_t) (n / 256) * sizeof(block_iq1_m);
        case 19: return (size_t) (n / 256) * sizeof(block_iq1_s);
        case 23: return (size_t) (n / 256) * sizeof(block_iq4_xs);
        case 10: return (size_t) (n / 256) * sizeof(block_q2_K);   // glm-dsa B3.5: native_expert_layout's Q2_K rows
        case 11: return (size_t) (n / 256) * sizeof(block_q3_K);
        case 42: return (size_t) (n / 64) * sizeof(block_q2_0);
        default: return 0;
    }
}

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    quantize_q8_1_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, (block_q8_1*) y, n);
    check("quantize_q8_1_rows");
}

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const dim3 grid((unsigned) ((n_out + 3) / 4)), block(32, 4);
    const size_t rb = iq_row_bytes(t, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
        case 16: launch_mmvq<16>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 17: launch_mmvq<17>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 18: launch_mmvq<18>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 20: launch_mmvq<20>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 21: launch_mmvq<21>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 22: launch_mmvq<22>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 23: launch_mmvq<23>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 29: launch_mmvq<29>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 19: launch_mmvq<19>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 42: launch_mmvq<42>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 13: launch_mmvq<13>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        default: std::fprintf(stderr, "iq_mmvq: type %d is not supported\n", t); std::exit(1);
    }
    check("iq_mmvq");
}

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream) {
    // (+ Q5_0: a routed down matrix of unsloth's Qwen3.8 UD-IQ2_XS; iq_supported() stays the i-quant set)
    if (n % 256 != 0 || !(is_iq(t) || t == 6 || t == 13)) { std::fprintf(stderr, "iq_dequant_f16: bad arguments (type %d)\n", t); std::exit(1); }
    const int64_t nb = n / 256;
    const unsigned grid = (unsigned) ((nb + DQ_WARPS - 1) / DQ_WARPS);
    const bool dst16 = (((uintptr_t) dst) & 15) == 0;
    if (t == 13 && dst16 && (((uintptr_t) src) & 7) == 0)
        dequant_q5k_flat_half_kernel<DQ_WARPS><<<grid, DQ_WARPS * 32, 0, (cudaStream_t) stream>>>(src, (__half*) dst, nb);
    else if (t == 20 && dst16 && (((uintptr_t) src) & 1) == 0)
        dequant_iq4nl_flat_half_kernel<DQ_WARPS><<<grid, DQ_WARPS * 32, 0, (cudaStream_t) stream>>>(src, (__half*) dst, nb);
    else
        dequant_flat_kernel<__half, DQ_WARPS><<<grid, DQ_WARPS * 32, 0, (cudaStream_t) stream>>>(t, src, (__half*) dst, nb);
    check("iq_dequant_f16");
}

namespace {
__global__ void embed_rows_kernel(int ty, const uint8_t* __restrict__ table, size_t row_bytes,
                                  const int32_t* __restrict__ tokens, int64_t n_embd, float* __restrict__ y) {
    const int t = blockIdx.y;
    const int64_t b = blockIdx.x;
    const uint8_t* row = table + (size_t) tokens[t] * row_bytes;
    dq_dispatch<float>(ty, row, b, y + (size_t) t * n_embd + b * QK_K, threadIdx.x);
}
}  // namespace

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream) {
    if (n_tok <= 0) return;
    if (n_embd % 256 != 0 || !is_iq(t)) { std::fprintf(stderr, "iq_embed_rows: bad arguments\n"); std::exit(1); }
    embed_rows_kernel<<<dim3((unsigned) (n_embd / 256), (unsigned) n_tok), 32, 0, (cudaStream_t) stream>>>(
        t, (const uint8_t*) table, row_bytes, tokens, n_embd, out);
    check("iq_embed_rows");
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n % 256 != 0 || !is_iq(t)) { std::fprintf(stderr, "iq_dequant_f32: bad arguments\n"); std::exit(1); }
    const int64_t nb = n / 256;
    const unsigned grid = (unsigned) ((nb + DQ_WARPS - 1) / DQ_WARPS);
    dequant_flat_kernel<float, DQ_WARPS><<<grid, DQ_WARPS * 32, 0, (cudaStream_t) stream>>>(t, src, dst, nb);
    check("iq_dequant_f32");
}

void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream) {
    if (n_embd % 256 != 0 || !(is_iq(t) || t == 6 || t == 13)) { std::fprintf(stderr, "iq_dequant_gu_f16: unsupported type %d\n", t); std::exit(1); }
    const int64_t per_row = n_embd / 256;
    const int64_t total = n_ff * per_row;
    const dim3 grid((unsigned) ((total + DQ_WARPS - 1) / DQ_WARPS), 2);
    const cudaStream_t s = (cudaStream_t) stream;
    const bool dst16 = (((uintptr_t) dst) & 15) == 0;
    if (t == 13 && dst16 && (((uintptr_t) gate) & 7) == 0 && (((uintptr_t) up) & 7) == 0)
        dequant_q5k_gu_kernel<DQ_WARPS><<<grid, DQ_WARPS * 32, 0, s>>>(
            gate, up, (int) per_row, total, (__half*) dst);
    else if (t == 20 && dst16 && (((uintptr_t) gate) & 1) == 0 && (((uintptr_t) up) & 1) == 0)
        dequant_iq4nl_gu_kernel<DQ_WARPS><<<grid, DQ_WARPS * 32, 0, s>>>(
            gate, up, (int) per_row, total, (__half*) dst);
    else
        dequant_gu_kernel<DQ_WARPS><<<grid, DQ_WARPS * 32, 0, s>>>(
            t, gate, up, (int) per_row, total, (__half*) dst);
    check("iq_dequant_gu_f16");
}

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    L.u_type = gu_type;
    L.u_row = L.gu_row;
    return L;
}

NativeExpertLayout native_expert_layout(int gu_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L = native_expert_layout(gu_type, d_type, n_embd, n_ff);
    if (up_type == gu_type || up_type < 0) return L;
    L.u_type = up_type;
    L.u_row = iq_row_bytes(up_type, n_embd);
    L.down_off = L.up_off + (size_t) n_ff * L.u_row;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    return L;
}

void iq_dequant_gu_f16_mixed(int gate_type, int up_type, const void* gate, const void* up, int64_t n_ff,
                             int64_t n_embd, uint16_t* dst, void* stream) {
    if (up_type == gate_type) {
        iq_dequant_gu_f16(gate_type, gate, up, n_ff, n_embd, dst, stream);
        return;
    }
    const int64_t per_row = n_embd / 256;
    const int64_t total = n_ff * per_row;
    const dim3 grid((unsigned) ((total + DQ_WARPS - 1) / DQ_WARPS), 2);
    dequant_gu2_kernel<DQ_WARPS><<<grid, DQ_WARPS * 32, 0, (cudaStream_t) stream>>>(
        gate_type, up_type, gate, up, (int) per_row, total, (__half*) dst);
    check("iq_dequant_gu_f16_mixed");
}

static bool all_aligned(const void* const* ptrs, int count, uintptr_t mask) {
    for (int i = 0; i < count; ++i)
        if ((((uintptr_t) ptrs[i]) & mask) != 0) return false;
    return true;
}

void iq_dequant_batch_f16(int t, const void* const* srcs, int count, int64_t n, uint16_t* dst_base,
                          size_t dst_stride_elems, void* stream) {
    if (count <= 0) return;
    if (count > kIqDequantBatchMax || n % 256 != 0 || !(is_iq(t) || t == 6 || t == 13)) {
        std::fprintf(stderr, "iq_dequant_batch_f16: bad arguments (type %d, count %d)\n", t, count);
        std::exit(1);
    }
    IqPtrBatch batch;
    for (int i = 0; i < count; ++i) batch.ptr[i] = srcs[i];
    const int64_t nb = n / 256;
    const dim3 grid((unsigned) ((nb + DQ_WARPS - 1) / DQ_WARPS), (unsigned) count);
    const cudaStream_t s = (cudaStream_t) stream;
    const bool dst16 = (((uintptr_t) dst_base) & 15) == 0 && (dst_stride_elems & 7) == 0;
    if (t == 13 && dst16 && all_aligned(srcs, count, 7))
        dequant_flat_batch_kernel<DQ_WARPS, 1><<<grid, DQ_WARPS * 32, 0, s>>>(
            t, batch, nb, (__half*) dst_base, dst_stride_elems);
    else if (t == 20 && dst16 && all_aligned(srcs, count, 15))
        dequant_flat_iq4nl_u4_smem_kernel<32, 8><<<dim3((unsigned) ((nb + 31) / 32), (unsigned) count), 256, 0, s>>>(
            batch, nb, (__half*) dst_base, dst_stride_elems);
    else if (t == 20 && dst16 && all_aligned(srcs, count, 1))
        dequant_flat_batch_kernel<DQ_WARPS, 2><<<grid, DQ_WARPS * 32, 0, s>>>(
            t, batch, nb, (__half*) dst_base, dst_stride_elems);
    else
        dequant_flat_batch_kernel<DQ_WARPS, 0><<<grid, DQ_WARPS * 32, 0, s>>>(
            t, batch, nb, (__half*) dst_base, dst_stride_elems);
    check("iq_dequant_batch_f16");
}

void iq_dequant_gu_batch_f16(int gate_type, int up_type, const void* const* gates, const void* const* ups, int count,
                             int64_t n_ff, int64_t n_embd, uint16_t* dst_base, size_t dst_stride_elems, void* stream) {
    if (count <= 0) return;
    if (up_type < 0) up_type = gate_type;
    if (count > kIqDequantBatchMax || n_embd % 256 != 0 || !(is_iq(gate_type) || gate_type == 6 || gate_type == 13) ||
        !(is_iq(up_type) || up_type == 6 || up_type == 13)) {
        std::fprintf(stderr, "iq_dequant_gu_batch_f16: unsupported types %d/%d count %d\n", gate_type, up_type, count);
        std::exit(1);
    }
    IqPtrBatch gb, ub;
    for (int i = 0; i < count; ++i) { gb.ptr[i] = gates[i]; ub.ptr[i] = ups[i]; }
    const int64_t per_row = n_embd / 256;
    const int64_t total = n_ff * per_row;
    const dim3 grid((unsigned) ((total + DQ_WARPS - 1) / DQ_WARPS), 2, (unsigned) count);
    const cudaStream_t s = (cudaStream_t) stream;
    const bool dst16 = (((uintptr_t) dst_base) & 15) == 0 && (dst_stride_elems & 7) == 0;
    if (gate_type == up_type && gate_type == 13 && dst16 && per_row == 10 && all_aligned(gates, count, 15) &&
        all_aligned(ups, count, 15))
        dequant_gu_q5k_u4_smem_10_kernel<4><<<dim3((unsigned) ((n_ff + 3) / 4), 2, (unsigned) count), 256, 0, s>>>(
            gb, ub, (int) n_ff, (__half*) dst_base, dst_stride_elems);
    else if (gate_type == up_type && gate_type == 13 && dst16 && all_aligned(gates, count, 15) &&
             all_aligned(ups, count, 15))
        dequant_gu_q5k_u4_smem_gen_kernel<40, 8><<<dim3((unsigned) ((total + 39) / 40), 2, (unsigned) count), 256, 0, s>>>(
            gb, ub, (int) per_row, total, (__half*) dst_base, dst_stride_elems);
    else if (gate_type == up_type && gate_type == 13 && dst16 && all_aligned(gates, count, 7) && all_aligned(ups, count, 7))
        dequant_gu_batch_kernel<DQ_WARPS, 1><<<grid, DQ_WARPS * 32, 0, s>>>(
            gate_type, up_type, gb, ub, (int) per_row, total, (__half*) dst_base, dst_stride_elems);
    else if (gate_type == up_type && gate_type == 20 && dst16 && all_aligned(gates, count, 1) && all_aligned(ups, count, 1))
        dequant_gu_batch_kernel<DQ_WARPS, 2><<<grid, DQ_WARPS * 32, 0, s>>>(
            gate_type, up_type, gb, ub, (int) per_row, total, (__half*) dst_base, dst_stride_elems);
    else
        dequant_gu_batch_kernel<DQ_WARPS, 0><<<grid, DQ_WARPS * 32, 0, s>>>(
            gate_type, up_type, gb, ub, (int) per_row, total, (__half*) dst_base, dst_stride_elems);
    check("iq_dequant_gu_batch_f16");
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    return 3 * ((f + 255) & ~(size_t) 255) + (((size_t) cap * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255);
}

// IQ4_NL's dot through a shared-memory codebook table is the default (measured 2.44x on this card);
// MAYA_EXPERT_IQ4NL=0 restores the __byte_perm version.
static bool iq4nl_smem() {
    static const bool v = [] {
        const char* e = std::getenv("MAYA_EXPERT_IQ4NL");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return v;
}

bool native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           float swiglu_limit) {
    // glm-dsa B3.5: a type with no kernel below (the two switches' cases) is refused before any launch and reported by
    // the caller; it stopped the process (std::exit) when the K-quants were missing
    const auto has_kernel = [](int t) { return (t >= 10 && t <= 14) || (t >= 16 && t <= 23) || t == 29 || t == 42; };
    if (!has_kernel(L.gu_type) || !(has_kernel(L.d_type) || L.d_type == 6)) {   // (down: Maya v1.1.55 Q5_0 too)
        std::fprintf(stderr, "native_expert_grouped: no kernel for gate/up type %d, down type %d\n", L.gu_type, L.d_type);
        return false;
    }
    if (cap_groups <= 0 || cap_entries <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
    const dim3 ggu((unsigned) ((2 * L.n_ff + GU_ROWS - 1) / GU_ROWS), (unsigned) cap_groups);
    // this model's gate and up are both Q5_K: one unpacked fragment serves the group's entries (see the kernel)
    if (L.gu_type == 13 && (L.u_type < 0 || L.u_type == L.gu_type)) {
        // (the down side of the same layer is launched below through the type switch; its shared-fragment kernel
        // is dispatched there)

        if (iq_exp_fast()) {
            if (cap_entries <= 80 && L.n_embd <= 8192 && (L.n_embd % QK_K) == 0) {
                constexpr int NW = 8, LPR = 16, RPW = 32 / LPR;
                const dim3 g1((unsigned) ((2 * L.n_ff + NW * RPW - 1) / (NW * RPW)), (unsigned) cap_groups);
                const size_t sh = (size_t) (L.n_embd / 32) * 44;
                native_gu_q5k_e1_kernel<NW, LPR><<<g1, NW * 32, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            } else {
                native_gu_q5k_entries_kernel<true><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            }
        } else {
            native_gu_q5k_entries_kernel<false><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        }
    } else if (L.u_type >= 0 && L.u_type != L.gu_type) {
        // a mixed layer: the gate rows by their type, the up rows by theirs (two launches, the same products)
        const dim3 gh((unsigned) ((L.n_ff + GU_ROWS - 1) / GU_ROWS), (unsigned) cap_groups);
        if (!has_kernel(L.u_type) || L.gu_type == 42 || L.u_type == 42 ||
            !launch_gu_half<false>(L.gu_type, gh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate) ||
            !launch_gu_half<true>(L.u_type, gh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, up)) {
            std::fprintf(stderr, "native_expert_grouped: no kernel for gate type %d with up type %d\n", L.gu_type,
                         L.u_type);
            return false;
        }
    } else switch (L.gu_type) {
        case 16: native_gu_kernel<16><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 17: native_gu_kernel<17><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 18: native_gu_kernel<18><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 21: native_gu_kernel<21><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 22: native_gu_kernel<22><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 23: native_gu_kernel<23><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 29: native_gu_kernel<29><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 19: native_gu_kernel<19><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 42: native_gu_kernel<42><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 10: native_gu_kernel<10><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 11: native_gu_kernel<11><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 12: native_gu_kernel<12><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 13: native_gu_kernel<13><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 14: native_gu_kernel<14><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 20: native_gu_kernel<20><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        default: std::fprintf(stderr, "native_expert_grouped: gate/up type %d\n", L.gu_type); return false;
    }
    check("native_expert_grouped/gu");
    const long long nh = (long long) cap_entries * L.n_ff;
    // One launch, not two: the swiglu result is quantised in the same kernel (a warp already holds one 32-value
    // block, which is what the q8_1 reduction needs).  This is the first of the per-layer fusions: the expert
    // path was gu, swiglu, quantise, down, and the middle two are the same data twice.
    swiglu_quant_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, hq, swiglu_limit, nh, n_groups, grp_start, L.n_ff);
    const dim3 gd((unsigned) ((L.n_embd + 7) / 8), (unsigned) cap_groups);
    switch (L.d_type) {
        case 6: native_down_kernel<6><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 18: native_down_kernel<18><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 20: {
                     // (probe) the shared-fragment down kernel against the two paths that were here
                     static const bool dn_share = [] { const char* v = std::getenv("MAYA_DN_SHARE"); return v == nullptr || v[0] != '0'; }();
                     if (dn_share) {
                         if (iq_exp_fast()) {
                             if (cap_entries <= 80 && L.n_ff <= 4096) {
                                 constexpr int NW = 16, LPR = 8, RPW = 32 / LPR;
                                 const dim3 gd1((unsigned) ((L.n_embd + NW * RPW - 1) / (NW * RPW)), (unsigned) cap_groups);
                                 const size_t sh = (size_t) (L.n_ff / 32) * 44 + 1024;
                                 native_down_iq4nl_e1_kernel<NW, LPR><<<gd1, NW * 32, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                             } else {
                                 native_down_entries_kernel<true><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                             }
                         } else {
                             native_down_entries_kernel<false><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                         }
                     } else if (iq4nl_smem()) {
                         const dim3 gq((unsigned) ((L.n_embd + 3) / 4), (unsigned) cap_groups);
                         native_down_iq4nl_kernel<4><<<gq, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                     } else native_down_kernel<20><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                 } break;
        case 23: native_down_kernel<23><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 42: native_down_kernel<42><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 10: native_down_kernel<10><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 11: native_down_kernel<11><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 12: native_down_kernel<12><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 13: native_down_kernel<13><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 14: native_down_kernel<14><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 16: native_down_kernel<16><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 17: native_down_kernel<17><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 19: native_down_kernel<19><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 21: native_down_kernel<21><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 22: native_down_kernel<22><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 29: native_down_kernel<29><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        default: std::fprintf(stderr, "native_expert_grouped: down type %d\n", L.d_type); return false;
    }
    check("native_expert_grouped/down");
    return true;   // glm-dsa B3.5: launched
}
}  // namespace strata::kernels

// ---- Volta prompt experts (MAYA_PF_WMMA): a group's experts as one launch of FP16 tensor-core tiles, the weights
// dequantized into shared memory by dq_dispatch (the FP16 path's own formulas), the activations FP16, FP32 sums.
// Replaces MMQ's dp4a products on sm_70, and the FP16 path's dequantize-to-global + one cuBLAS call per expert.
// The grouped FP16 tensor-core products.  Upstream guarded the kernel body on `__CUDA_ARCH__ >= 700`
// (sm_70 = the first CUDA part with a usable m16n16k16 HMMA).  MUSA's mcc defines neither __CUDA_ARCH__ nor the
// nvcuda namespace, so on the MTT S4000 that guard compiled every one of these kernels to an EMPTY BODY - a launch
// that reports success and writes nothing (verified: research/r6/guard.mu).  mtmusa::wmma is a working
// m16n16k16 HMMA (75 TFLOP/s against 8.5 on FFMA, and numerically exact: research/r6/wmma_num.mu test1 rel L2
// 7.3e-08), so the backend takes the same bodies through its own namespace.  GLMF_WG_TC is the portable spelling of
// the sm_70 test; it is also the only place the two namespaces are chosen between.
#if defined(STRATA_USE_MUSA)
#define GLMF_WG_WMMA mtmusa
#define GLMF_WG_TC 1
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#define GLMF_WG_WMMA nvcuda
#define GLMF_WG_TC 1
#else
#define GLMF_WG_TC 0
#endif
#if !defined(__HIPCC__) || defined(STRATA_USE_MUSA)
#include <mma.h>
namespace strata::kernels {
namespace {
constexpr int WG_BM = 64, WG_BN = 128, WG_XK = 128, WG_MT = 4;
// Block width.  On MUSA wmma is a collective over the PHYSICAL 128-lane warp (see WG_PW below), so a 256-thread
// block holds only two of them and each must carry four 32 x 32 sub-tiles: 32 accumulator fragments, i.e. 256
// registers a thread, far past the 255 a thread has.  Measured at that shape the product spilled to 1.0 TFLOP/s and
// 0.6 GB/s on the weights (research/r8/gemm_bench.mu) - slower than the FP16 path it was meant to replace, which is
// why the first correct build of this branch ran a 32K prompt 10.8x slower.  A 512-thread block holds four physical
// warps, so each carries two sub-tiles: 16 fragments, the same register bill the CUDA layout has always had.
// 256 on both backends.  A wider MUSA block (512) halves each physical warp's sub-tile count and so the register
// bill, and measured 1.6 TFLOP/s against 1.0 - but IQ2_S's small tile is XK 32, where a 512-thread block gives
// XQ = 64*(32/8)/512 = 0, i.e. no activation tile loaded at all, and that instantiation came out WRONG
// (research/r8/down_probe.mu: 493 unwritten rows).  That kernel is left out of MAYA_PF_WMMA instead of being
// threaded differently, because the product is not on the default path at all (see moe_wmma_on).
constexpr int WG_THREADS = 256;
// The 64 x 128 output tile is cut into 32 x 32 sub-tiles, one per warp in CUDA's 32-lane spelling.  On MUSA the
// wmma intrinsic is a collective over the PHYSICAL warp, which MTT S4000 reports as 128 lanes: a 256-thread block
// is two physical warps, and a 32-lane sub-warp of one that calls load_matrix_sync/mma_sync gets nothing back
// (research/r8/warp_scope.mu: of eight logical warps only 0 and 4 - the leaders of the two physical warps -
// produced a result; the rest left the accumulator at its fill).  That is why this product wrote zeros past the
// first 32 of every 128 output columns (research/r8/gemm_probe3.mu), which the router read as a non-finite score.
// So the sub-tiles are dealt out to PHYSICAL warps and each carries its share in a loop.  On CUDA WG_PW is 32, so
// every warp still carries exactly one sub-tile and the layout is unchanged there.
#if defined(STRATA_USE_MUSA)
constexpr int WG_PW = 128;
#else
constexpr int WG_PW = 32;
#endif
constexpr int WG_NPC = WG_THREADS / WG_PW;                              // physical warps in a block
constexpr int WG_NS  = (WG_BM / 32) * (WG_BN / 32);                     // 32 x 32 sub-tiles the tile holds
constexpr int WG_NSP = WG_NS / WG_NPC;                                  // sub-tiles each physical warp carries
// The static codebook a TY carries (the kernel's `codebook`), which counts toward the block's shared memory.
__host__ __device__ constexpr size_t wg_codebook_words(int ty) {
    // ty 16 (IQ2_XXS): TABLE of 256 uint64 (iq2xxs_grid) - Maya-S's gate/up matrices
    return (size_t) (ty == 22 ? 1024 : ty == 21 ? 256 : ty == 18 ? 128 : ty == 16 ? 256 : 2);
}
__host__ __device__ constexpr size_t gemm_iq_f16_grouped_smem(int wk, int xk = WG_XK) {
    return (size_t) WG_BN * (wk + 8) * 2 + (size_t) WG_BM * (xk + 8) * 2;
}
// A block covers 128 weight rows of one expert and up to MT * WG_BM token rows.
// Each weight chunk is decoded once into shared memory; activations use a BM x XK tile.
// Eight warps use 32 x 32 m-tiles and FP32 accumulators for MT m-tiles.
// DEC selects the decoder: 0 dq_dispatch (WK 256) or, for TY 18/21/22 at WK 128, dq_iq3_xxs_half / dq_iq3_s_half /
// dq_iq2_s_half, 1 Q2_0 (64 values), 2 IQ4_NL (32 values).  Two tile shapes: the wide one (MT = WG_MT = 4, 256 token
// rows, one block per SM) and the small one (MT = 2, 128 token rows, 43 KiB of weight tile at XK 64 or 39 KiB at
// XK 32, plus the static codebook under 48 KiB, so two blocks fit one V100 SM).  The launcher picks the shape from
// the launch's largest expert; both are exact and differ only in how many token rows share one weight decode.
// Optional ids gather input rows.  With a weight table (wsrc 1 = gate/up, 2 = down) expert e's matrix is the
// table's device pointer; otherwise experts are contiguous with expert_bytes stride.
template<int WK, int DEC, int TY = 0, int XK = WG_XK, int MT = WG_MT>
__global__ void __launch_bounds__(WG_THREADS, MT == 2 ? 2 : 1) gemm_iq_f16_grouped_kernel(
        int ty, const uint8_t* __restrict__ W, size_t expert_bytes, size_t row_bytes, int K,
        const __half* __restrict__ X, int ldx, const int32_t* __restrict__ bounds, const int32_t* __restrict__ ids,
        int ch_per_e, float* __restrict__ Y, int ldy, int wsrc, GroupedWeightTable tbl) {
    static_assert(gemm_iq_f16_grouped_smem(WK, XK) >= (size_t) WG_BM * (WG_BN + 4) * sizeof(float));
    static_assert(DEC != 2 || WK == 128, "IQ4_NL decodes one 128-value chunk per k0 step");
    static_assert(MT != 2 || (WK == 128 && (XK == 64 || (TY == 22 && XK == 32))),
                  "the two-m-tile tiles are the 128-value chunks; only IQ2_S's 8 KiB codebook needs XK 32");
    static_assert(MT != 2 || wg_codebook_words(TY) * sizeof(uint64_t) + gemm_iq_f16_grouped_smem(WK, XK) <= 48 * 1024,
                  "a small tile's static codebook and dynamic tiles must fit 48 KiB so two blocks fit one SM");
#if GLMF_WG_TC
    using namespace GLMF_WG_WMMA;
    constexpr int LDW = WK + 8, LDX = XK + 8;
    extern __shared__ __align__(16) unsigned char wg_smem[];
    __half* sw = reinterpret_cast<__half*>(wg_smem);            // [BN][LDW]
    __half* sx = sw + WG_BN * LDW;                              // [BM][LDX]
    const int e = blockIdx.y / ch_per_e, ch = blockIdx.y % ch_per_e;
    const int c0 = bounds[e] + ch * MT * WG_BM, r1 = bounds[e + 1];
    if (c0 >= r1) return;
    const int crow = min(MT * WG_BM, r1 - c0);
    const int nmt = (crow + WG_BM - 1) / WG_BM;
    const int n0 = blockIdx.x * WG_BN;
    const uint8_t* we = wsrc == 0 ? W + (size_t) e * expert_bytes
                                  : (const uint8_t*) (wsrc == 1 ? tbl.gu[e] : tbl.dn[e]);
    const int tid = threadIdx.x, lane = tid & 31;                // (lane: the decoders' 32-lane walk)
    const int warp = tid >> 5;
    // the 32 x 32 sub-tiles this PHYSICAL warp carries: sub-tile `sub` is rows (sub >> 2)*32, cols (sub & 3)*32
    const int pw = tid / WG_PW;
    auto sub_of = [pw](int sp) { return pw + sp * WG_NPC; };
    auto sub_wm = [](int sub) { return sub >> 2; };
    auto sub_wn = [](int sub) { return sub & 3; };
    __shared__ uint64_t codebook[wg_codebook_words(TY)];
    auto* grid32 = reinterpret_cast<uint32_t*>(codebook);
    auto* grid8 = reinterpret_cast<int8_t*>(codebook);
    if constexpr (DEC == 0 && TY != 0) {
        if constexpr (TY == 22) {
            for (int i = tid; i < 1024; i += WG_THREADS) codebook[i] = iq2s_grid[i];
        } else if constexpr (TY == 21) {
            for (int i = tid; i < 512; i += WG_THREADS) grid32[i] = iq3s_grid[i];
        } else if constexpr (TY == 18) {
            for (int i = tid; i < 256; i += WG_THREADS) grid32[i] = iq3xxs_grid[i];
        } else if constexpr (TY == 16) {
            for (int i = tid; i < 256; i += WG_THREADS) codebook[i] = iq2xxs_grid[i];
        } else if (tid < 16) grid8[tid] = kvalues_iq4nl[tid];
        __syncthreads();
    } else if constexpr (DEC == 2) {
        if (tid < 16) grid8[tid] = kvalues_iq4nl[tid];
        __syncthreads();
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MT][WG_NSP][2][2];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int s = 0; s < WG_NSP; ++s)
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int b = 0; b < 2; ++b) wmma::fill_fragment(acc[t][s][a][b], 0.0f);
    // the activation tiles in order (k0, m-tile, half): the next one's XQ uint4 per thread are loaded into registers
    // while the current one is multiplied (the first before the weights' dequantization)
    constexpr int XQ = WG_BM * (XK / 8) / WG_THREADS;
    const int nx = WK / XK, per_k = nmt * nx, total = (K / WK) * per_k;
    uint4 xr[XQ];
    auto load_x = [&](int it) {
        const int kb = it / per_k, rem = it % per_k, t = rem / nx, xh = rem % nx;
        const int rows = min(WG_BM, crow - t * WG_BM);
#pragma unroll
        for (int q = 0; q < XQ; ++q) {
            const int i = tid + q * WG_THREADS, r = i / (XK / 8), c = (i % (XK / 8)) * 8;
            const int row = c0 + t * WG_BM + r;                  // the output row; ids gathers its input row
            xr[q] = r < rows ? *reinterpret_cast<const uint4*>(X + (size_t) (ids ? ids[row] : row) * ldx + kb * WK +
                                                              xh * XK + c)
                             : make_uint4(0, 0, 0, 0);
        }
    };
    load_x(0);
    int it = 0;
    for (int k0 = 0; k0 < K; k0 += WK) {
        if constexpr (DEC == 0) {
            if constexpr (WK == 128 && (TY == 16 || TY == 18 || TY == 21 || TY == 22)) {
                // The small tile: a WK-128 chunk is one 128-value half of an IQ3_XXS / IQ3_S / IQ2_S superblock,
                // its sub-blocks ib = 4*kh .. 4*kh + 3 landing at columns 0 .. 127, sixteen lanes to a row and two
                // rows per warp, so a lane decodes the same eight values per half as the 256-value decoders below
                // give it per superblock.  The wide tile keeps those decoders.
                const int kh = (k0 % 256) / 128, sub = lane & 15, rr = lane >> 4;
                for (int r = 2 * warp + rr; r < WG_BN; r += 2 * (WG_THREADS / 32)) {
                    const uint8_t* wr = we + (size_t) (n0 + r) * row_bytes;
                    auto* out = sw + r * LDW;
                    if constexpr (TY == 16) dq_iq2_xxs_half(wr, k0 / 256, kh, sub, out, codebook);
                    else if constexpr (TY == 18) dq_iq3_xxs_half(wr, k0 / 256, kh, sub, out, grid32);
                    else if constexpr (TY == 21) dq_iq3_s_half(wr, k0 / 256, kh, sub, out, grid32);
                    else dq_iq2_s_half(wr, k0 / 256, kh, sub, out, codebook);
                }
            } else {
                for (int r = warp; r < WG_BN; r += WG_THREADS / 32) {
                    const auto* wr = we + (size_t) (n0 + r) * row_bytes;
                    auto* out = sw + r * LDW;
                    if constexpr (TY == 22) dq_iq2_s(wr, k0 / 256, out, lane, codebook);
                    else if constexpr (TY == 21) dq_iq3_s(wr, k0 / 256, out, lane, grid32);
                    else if constexpr (TY == 18) dq_iq3_xxs(wr, k0 / 256, out, lane, grid32);
                    else if constexpr (TY == 23) dq_iq4_xs(wr, k0 / 256, out, lane, grid8);
                    else dq_dispatch<__half>(ty, wr, k0 / 256, out, lane);
                }
            }
        } else if constexpr (DEC == 1) {
            const int r = tid >> 1, blk = tid & 1;               // one thread per (row, 64-value block)
            if (r < WG_BN) {
            const block_q2_0* b = reinterpret_cast<const block_q2_0*>(we + (size_t) (n0 + r) * row_bytes) + k0 / 64 + blk;
            // Codes select {-d, signed zero, d, 2*d}. Pack two exact FP16 weights with
            // a byte permutation instead of repeated integer-to-float conversions.
            const uint32_t d = __half_as_ushort(b->d);
            const uint32_t z = __half_as_ushort(__hmul(b->d, __float2half(0.0f)));
            const uint32_t twice = __half_as_ushort(__hadd(b->d, b->d));
            const uint32_t table01 = (d ^ 0x8000u) | (z << 16);
            const uint32_t table23 = d | (twice << 16);
            uint4 q4;
            memcpy(&q4, b->qs, 16);
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q4);
            __half* o = sw + r * LDW + blk * 64;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const unsigned q = qb[c] >> (4 * pair);
                    const unsigned a = (q & 3u) << 1, b = ((q >> 2) & 3u) << 1;
                    const unsigned selector = 0x1010u | a | (a << 4) | (b << 8) | (b << 12);
                    *reinterpret_cast<uint32_t*>(o + 4 * c + 2 * pair) = __byte_perm(table01, table23, selector);
                }
            }
            }
        } else {
            const int r = tid >> 1, h = tid & 1;                 // one thread per (row, 64-value half of the chunk)
            if (r < WG_BN) {
            const block_iq4_nl* b = reinterpret_cast<const block_iq4_nl*>(we + (size_t) (n0 + r) * row_bytes) + k0 / 32 + 2 * h;
            __half* o = sw + r * LDW + h * 64;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const __half2 d = __halves2half2(b[blk].d, b[blk].d);
                const uint8_t* qs = b[blk].qs;
#pragma unroll
                for (int j = 0; j < 16; j += 2) {
                    uint16_t q;
                    memcpy(&q, qs + j, sizeof(q));
                    const __half2 lo = __floats2half2_rn((float) grid8[q & 0xf], (float) grid8[(q >> 8) & 0xf]);
                    const __half2 hi = __floats2half2_rn((float) grid8[(q >> 4) & 0xf], (float) grid8[q >> 12]);
                    *reinterpret_cast<__half2*>(o + 32 * blk + j) = __hmul2(d, lo);
                    *reinterpret_cast<__half2*>(o + 32 * blk + 16 + j) = __hmul2(d, hi);
                }
            }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= nmt) break;
#pragma unroll 1
            for (int xh = 0; xh < WK / XK; ++xh, ++it) {
                __syncthreads();                                 // the previous X tile is consumed (and W is written)
#pragma unroll
                for (int q = 0; q < XQ; ++q) {
                    const int i = tid + q * WG_THREADS, r = i / (XK / 8), c = (i % (XK / 8)) * 8;
                    if (r < WG_BM) *reinterpret_cast<uint4*>(sx + r * LDX + c) = xr[q];
                }
                __syncthreads();
                if (it + 1 < total) load_x(it + 1);
#pragma unroll
                for (int kk = 0; kk < XK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[WG_NSP][2];
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[WG_NSP][2];
#pragma unroll
                    for (int s = 0; s < WG_NSP; ++s) {
                        const int wms = sub_wm(sub_of(s)), wns = sub_wn(sub_of(s));
#pragma unroll
                        for (int f = 0; f < 2; ++f) {
                            wmma::load_matrix_sync(a[s][f], sx + (wms * 32 + f * 16) * LDX + kk, LDX);
                            wmma::load_matrix_sync(b[s][f], sw + (wns * 32 + f * 16) * LDW + xh * XK + kk, LDW);
                        }
                    }
#pragma unroll
                    for (int s = 0; s < WG_NSP; ++s)
#pragma unroll
                        for (int fa = 0; fa < 2; ++fa)
#pragma unroll
                            for (int fb = 0; fb < 2; ++fb)
                                wmma::mma_sync(acc[t][s][fa][fb], a[s][fa], b[s][fb], acc[t][s][fa][fb]);
                }
            }
        }
        __syncthreads();                                         // W is consumed before the next chunk
    }
    float* so = reinterpret_cast<float*>(wg_smem);               // [BM][BN + 4] per m-tile
    constexpr int LDO = WG_BN + 4;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t >= nmt) break;
        const int rows = min(WG_BM, crow - t * WG_BM);
#pragma unroll
        for (int s = 0; s < WG_NSP; ++s) {
            const int wms = sub_wm(sub_of(s)), wns = sub_wn(sub_of(s));
#pragma unroll
            for (int fa = 0; fa < 2; ++fa)
#pragma unroll
                for (int fb = 0; fb < 2; ++fb)
                    wmma::store_matrix_sync(so + (wms * 32 + fa * 16) * LDO + wns * 32 + fb * 16, acc[t][s][fa][fb], LDO,
                                            wmma::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < rows * (WG_BN / 4); i += WG_THREADS) {
            const int r = i / (WG_BN / 4), c = (i % (WG_BN / 4)) * 4;
            *reinterpret_cast<float4*>(Y + (size_t) (c0 + t * WG_BM + r) * ldy + n0 + c) = *reinterpret_cast<const float4*>(so + r * LDO + c);
        }
        __syncthreads();
    }
#endif
}

// The FP16 tensor cores need sm_70+, and the dynamic-shared-memory attribute is per device (a two-GPU process must
// raise it on each card): cache, per device, which instantiations the attribute was accepted for.  A 128 x 264-half
// weight tile is 83 KiB, past the 64 KiB a Turing card allows and within Volta's / Ampere's opt-in limit.  The bits:
// 1 queried, 2 the WK-256 gate/up kernels, 4 the WK-128 Q2_0 kernel, 8 the wide WK-128 IQ4_NL kernel,
// 16 the small IQ3_S tile, 32 the small IQ4_NL tile, 64 the small IQ3_XXS tile, 128 the small IQ2_S tile.  Each
// tile shape has its own bit: a device that refuses one attribute must keep that shape on the MMQ path rather than
// launch a kernel whose tile was never attributed.
unsigned gemm_iq_f16_grouped_caps(int dev) {
    static thread_local unsigned per_dev[64];   // per-thread: two prefill objects may first touch one device at once
    if (dev < 0 || dev >= 64) return 0;
    if (!(per_dev[dev] & 1u)) {
        unsigned caps = 1u;                      // queried
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) major = 0;
#if defined(STRATA_USE_MUSA)
        // The MUSA compat layer reports compute capability 2.2 (musaDevAttrComputeCapability*), which fails the
        // sm_70 test the caps probe below asks for even though mtmusa::wmma is a working m16n16k16 HMMA.  Gate on
        // the backend instead, and let the cudaFuncSetAttribute calls below still decide what each tile may take.
        const bool has_tc = true;
#else
        const bool has_tc = major >= 7;
#endif
        if (has_tc) {
            const bool gu = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<256, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(256)) == cudaSuccess;
            const bool g18 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<256, 0, 18>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(256)) == cudaSuccess;
            const bool g21 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<256, 0, 21>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(256)) == cudaSuccess;
            const bool g22 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<256, 0, 22>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(256)) == cudaSuccess;
            const bool g23 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<256, 0, 23>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(256)) == cudaSuccess;
            const bool d1 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 1, 0, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128, 64)) == cudaSuccess;
            const bool d2 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128)) == cudaSuccess;
            const bool d21 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 0, 21, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128, 64)) == cudaSuccess;
            const bool d2s = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 2, 0, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128, 64)) == cudaSuccess;
            const bool d18 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 0, 18, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128, 64)) == cudaSuccess;
            const bool d22 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 0, 22, 32, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128, 32)) == cudaSuccess;
            const bool d16 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 0, 16, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128, 64)) == cudaSuccess;
            if (!gu || !g18 || !g21 || !g22 || !g23 || !d1 || !d2 || !d21 || !d2s || !d18 || !d22 || !d16) (void) cudaGetLastError();
            // 2 = "this device can run a gate/up product at all", which now means EITHER tile: the wide one when the
            // 83 KiB attribute is accepted, else the small one (43 KiB), which every backend takes.  The per-shape
            // bits below say exactly which tiles are usable, and the launcher picks from them.
            const bool wide_gu = gu && g18 && g21 && g22 && g23;
            const bool small_gu = d16 && d18 && d21 && d22;
            caps |= ((wide_gu || small_gu) ? 2u : 0u) | (d1 ? 4u : 0u) | (d2 ? 8u : 0u) |
                    (d21 ? 16u : 0u) | (d2s ? 32u : 0u) | (d18 ? 64u : 0u) | (d22 ? 128u : 0u) |
                    (d16 ? 256u : 0u) | (wide_gu ? 512u : 0u);
        }
        per_dev[dev] = caps;
    }
    return per_dev[dev];
}
}  // namespace

bool gemm_iq_f16_grouped_supported(int dev) { return (gemm_iq_f16_grouped_caps(dev) & 2u) != 0; }

bool gemm_iq_f16_grouped(int ty, const void* W, size_t expert_bytes, int n_out, int K, const void* X, int ldx,
                         const int32_t* bounds, int n_experts, int max_rows, float* Y, int ldy, void* stream,
                         const int32_t* ids, const GroupedWeightTable* indirect, bool down) {
    if (n_out <= 0 || K <= 0 || n_out % WG_BN != 0 || n_experts <= 0 || max_rows <= 0) return false;
    if (indirect != nullptr && n_experts > indirect->n) return false;   // the table must cover the whole launch
    if (ldx < K || ldx % 8 != 0 || ldy < n_out || ldy % 4 != 0) return false;   // uint4 loads / float4 stores
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    // The IQ gate/up formats and IQ4_NL use 128-row tiles for short groups and 256-row tiles for wide groups.
    // The weight chunk is 128 values for IQ4_NL and Q2_0, and 128 (short) or 256 (wide) for IQ3_XXS / IQ3_S / IQ2_S.
    const int dec = ty == 42 ? 1 : ty == 20 ? 2 : 0;
    // A gate/up superblock is 256 values, so its K must split into whole 256-value chunks; the Q2_0 and IQ4_NL
    // kernels work on 64- and 32-value blocks, so a 640-column down product splits into whole 128-value chunks.
    if (dec == 0 ? (K % 256 != 0 || !is_iq(ty)) : K % 128 != 0) return false;
    const unsigned caps = gemm_iq_f16_grouped_caps(dev);
    // The small tile decodes a weight chunk once per 128 token rows but hides the decode behind two blocks per
    // SM, which wins while the group's largest expert holds at most one chunk; past that the wide tile's half as
    // frequent weight decode pays for its single block.  Both tiles are exact: only the chunking differs.
    const bool small_ok = dec == 2 || (dec == 0 && (ty == 16 || ty == 18 || ty == 21 || ty == 22));
    const unsigned small_bit = dec == 2 ? 32u : ty == 22 ? 128u : ty == 18 ? 64u : ty == 16 ? 256u : 16u;
    // The wide tile's 128 x 256 half weight tile is 83 KiB, which needs the sm_70+ 96 KiB opt-in.  A device that
    // refuses that attribute (MUSA's 72 KiB is one) still runs the SAMLL tile on the same fused body: 43 KiB of
    // weight tile at XK 64, which every one of these backends accepts.  The difference is only granularity - the
    // small tile re-decodes a weight chunk once per 128 token rows instead of once per 256 - so it is preferred
    // even for groups wider than two chunks rather than falling back to dequantizing 50 MB an expert to global.
    const bool small = small_ok && (max_rows <= 2 * WG_BM || !(caps & 512u));
    const unsigned need = small ? small_bit : dec == 0 ? 2u : dec == 1 ? 4u : 8u;
    if (!(caps & need)) return false;
    const size_t row_bytes = iq_row_bytes(ty, K);
    const int mt = small || dec == 1 ? 2 : WG_MT;
    const int chunks = (max_rows + mt * WG_BM - 1) / (mt * WG_BM);
    const dim3 grid((unsigned) (n_out / WG_BN), (unsigned) (n_experts * chunks));
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* w = (const uint8_t*) W;
    const __half* x = (const __half*) X;
    const int wsrc = indirect == nullptr ? 0 : (down ? 2 : 1);
    const GroupedWeightTable tbl = indirect != nullptr ? *indirect : GroupedWeightTable{};
    if (dec == 0 && small && ty == 16)
        gemm_iq_f16_grouped_kernel<128, 0, 16, 64, 2><<<grid, WG_THREADS, gemm_iq_f16_grouped_smem(128, 64), s>>>(
            ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && small && ty == 18)
        gemm_iq_f16_grouped_kernel<128, 0, 18, 64, 2><<<grid, WG_THREADS, gemm_iq_f16_grouped_smem(128, 64), s>>>(
            ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && small && ty == 21)
        gemm_iq_f16_grouped_kernel<128, 0, 21, 64, 2><<<grid, WG_THREADS, gemm_iq_f16_grouped_smem(128, 64), s>>>(
            ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && small && ty == 22)
        gemm_iq_f16_grouped_kernel<128, 0, 22, 32, 2><<<grid, WG_THREADS, gemm_iq_f16_grouped_smem(128, 32), s>>>(
            ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && ty == 18)
        gemm_iq_f16_grouped_kernel<256, 0, 18><<<grid, WG_THREADS, gemm_iq_f16_grouped_smem(256), s>>>(
            ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && ty == 21)
        gemm_iq_f16_grouped_kernel<256, 0, 21><<<grid, WG_THREADS, gemm_iq_f16_grouped_smem(256), s>>>(
            ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && ty == 22)
        gemm_iq_f16_grouped_kernel<256, 0, 22><<<grid, WG_THREADS, gemm_iq_f16_grouped_smem(256), s>>>(
            ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && ty == 23)
        gemm_iq_f16_grouped_kernel<256, 0, 23><<<grid, WG_THREADS, gemm_iq_f16_grouped_smem(256), s>>>(
            ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0)
        gemm_iq_f16_grouped_kernel<256, 0><<<grid, WG_THREADS, gemm_iq_f16_grouped_smem(256), s>>>(
            ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 1)
        gemm_iq_f16_grouped_kernel<128, 1, 0, 64, 2><<<grid, WG_THREADS, gemm_iq_f16_grouped_smem(128, 64), s>>>(
            ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (small)
        gemm_iq_f16_grouped_kernel<128, 2, 0, 64, 2><<<grid, WG_THREADS, gemm_iq_f16_grouped_smem(128, 64), s>>>(
            ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else
        gemm_iq_f16_grouped_kernel<128, 2><<<grid, WG_THREADS, gemm_iq_f16_grouped_smem(128), s>>>(
            ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace strata::kernels
#else
namespace strata::kernels {
bool gemm_iq_f16_grouped(int, const void*, size_t, int, int, const void*, int, const int32_t*, int, int, float*, int, void*,
                         const int32_t*, const GroupedWeightTable*, bool) {
    return false;
}
bool gemm_iq_f16_grouped_supported(int) { return false; }
}  // namespace strata::kernels
#endif
