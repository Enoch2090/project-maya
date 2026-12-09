// src/kernels/cuda/glm_batch.cu - see include/strata/kernels/glm_batch.hpp.
//
// Every kernel here is the batched twin of a one-token kernel in glm_fast.cu with the same per-token arithmetic
// (same operation order where the order is observable), so a prompt read in chunks leaves the state the token path
// would have left up to float rounding - the projections around them (FP16 tensor-core GEMMs instead of q8_1 dot
// products) are where the two paths really differ, as llama.cpp's batched and one-token paths do.
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
// rocWMMA (the f16q prompt attention) knows gfx11 and gfx12 only: its config.hpp stops a device pass for any other
// architecture (RDNA 2, gfx1030) with a static_assert, so that pass leaves it out and compiles the f16q kernel empty -
// a GPU without WMMA never takes f16q (glm_prefill.cu's mla_attn_path).  The host pass reads it only when the build
// targets WMMA-capable archs (hip_backend.cmake's STRATA_HAS_WMMA) - an RDNA 2-only build skips the include entirely,
// so it links without the rocWMMA headers (ROCm 7 no longer ships them).
#if (!(defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__) && STRATA_HAS_WMMA) || \
    ((defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)))
#define STRATA_ROCWMMA 1
#else
#define STRATA_ROCWMMA 0
#endif
#if STRATA_ROCWMMA
// The HIP bf16/fp8 headers rocWMMA pulls in define the __shfl_*_sync names that the force-included hip_compat macros
// remap; hide the macros while they are read.
#pragma push_macro("__shfl_xor_sync")
#undef __shfl_xor_sync
#pragma push_macro("__shfl_down_sync")
#undef __shfl_down_sync
#pragma push_macro("__shfl_up_sync")
#undef __shfl_up_sync
#pragma push_macro("__shfl_sync")
#undef __shfl_sync
#include <rocwmma/rocwmma.hpp>
#pragma pop_macro("__shfl_xor_sync")
#pragma pop_macro("__shfl_down_sync")
#pragma pop_macro("__shfl_up_sync")
#pragma pop_macro("__shfl_sync")
#endif
#endif
#include "strata/kernels/glm_batch.hpp"
#include "dsa_topk.cuh"
#include "glm_lat8.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
#include <mma.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::kernels::glmb {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA)) && defined(__gfx906__)
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}
__device__ __forceinline__ float warp_max(float v) {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA)) && defined(__gfx906__)
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201f)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}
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
// the DSA latent cache is FP16 (uint16_t bits): read / written in F32
__device__ __forceinline__ float lat_f(uint16_t v) { return __half2float(__ushort_as_half(v)); }
__device__ __forceinline__ uint16_t lat_h(float v) { return __half_as_ushort(__float2half(v)); }
// the INT8 latent records as FP16: lat8_rec, lat8_h4, lat8_h8 (glm_lat8.cuh)
__device__ __forceinline__ float dsigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

std::atomic<int> g_errors{0};
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glm_batch %s: %s\n", what, cudaGetErrorString(e));
        g_errors.fetch_add(1, std::memory_order_relaxed);
    }
}
// a shape a kernel cannot take: refused before the launch and counted like a failed launch (B2.2)
void refused(const char* what, int n) {
    std::fprintf(stderr, "glm_batch %s: shape %d unsupported (refused)\n", what, n);
    g_errors.fetch_add(1, std::memory_order_relaxed);
}
unsigned nblk(int64_t n, int b = 256) { return (unsigned) ((n + b - 1) / b); }

// ---------------------------------------------------------------- conversions
__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __uint_as_float((uint32_t) src[i] << 16);
}
__global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}
#ifdef STRATA_USE_MUSA
__global__ void f32_to_f16_vec4_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = src[i];
    __half2 h0 = __floats2half2_rn(v.x, v.y);
    __half2 h1 = __floats2half2_rn(v.z, v.w);
    dst[i] = make_uint2(*(const uint32_t*) &h0, *(const uint32_t*) &h1);
}
__global__ void bf16_to_f16_vec8_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int64_t n8) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const uint4 w = src[i];
    __half2 h0 = __floats2half2_rn(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u));
    __half2 h1 = __floats2half2_rn(__uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u));
    __half2 h2 = __floats2half2_rn(__uint_as_float(w.z << 16), __uint_as_float(w.z & 0xffff0000u));
    __half2 h3 = __floats2half2_rn(__uint_as_float(w.w << 16), __uint_as_float(w.w & 0xffff0000u));
    dst[i] = make_uint4(*(const uint32_t*) &h0, *(const uint32_t*) &h1,
                        *(const uint32_t*) &h2, *(const uint32_t*) &h3);
}
#endif
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__uint_as_float((uint32_t) src[i] << 16));
}
__global__ void embed_rows_kernel(const float* __restrict__ emb, float* __restrict__ R, int T, int E) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * 4 * E) return;
    const int64_t t = i / (4 * (int64_t) E);
    const int e = (int) (i % E);
    R[i] = emb[t * E + e];
}

// ---------------------------------------------------------------- mHC
__global__ void __launch_bounds__(256) hc_update_kernel(const float* __restrict__ block_out, float* __restrict__ R,
                                                        const float* __restrict__ post, const float* __restrict__ comb,
                                                        float* __restrict__ ss, int E) {
    const int t = blockIdx.x;
    float* Rt = R + (size_t) t * 4 * E;
    __shared__ float sred[32];
    __shared__ float sp[4], sc[16];
    if (block_out != nullptr) {
        if (threadIdx.x < 4) sp[threadIdx.x] = post[t * 4 + threadIdx.x];
        if (threadIdx.x < 16) sc[threadIdx.x] = comb[t * 16 + threadIdx.x];
    }
    __syncthreads();
    float acc = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float r[4] = {Rt[e], Rt[E + e], Rt[2 * E + e], Rt[3 * E + e]};
        if (block_out != nullptr) {
            const float b = block_out[(size_t) t * E + e];
            float n[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                float v = b * sp[d];
#pragma unroll
                for (int s = 0; s < 4; ++s) v += sc[d * 4 + s] * r[s];
                n[d] = v;
            }
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                r[d] = n[d];
                Rt[d * E + e] = n[d];
            }
        }
        acc += r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
    }
    if (ss == nullptr) return;
    acc = block_sum(acc, sred);
    if (threadIdx.x == 0) ss[t] = acc;
}

__global__ void __launch_bounds__(256) hc_finish_kernel(const HcFinishArgs a) {
    const int hc = 4;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int E = a.n_embd, hc_dim = hc * E;
    __shared__ float smix[25], s_pre[4], sred[32];
    if (tid < 24) smix[tid] = a.mix[(size_t) t * 24 + tid];
    if (tid == 24) smix[24] = a.ss[t];
    __syncthreads();
    const float inv = rsqrtf(smix[24] / (float) hc_dim + a.norm_eps);
    if (warp == 0) {
        if (lane < hc) {
            const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
            s_pre[lane] = pre_v;
            a.pre[t * 4 + lane] = pre_v;
            a.post[t * 4 + lane] = 2.0f * dsigmoid(smix[hc + lane] * inv * a.w_scale[1] + a.w_base[hc + lane]);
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
        if (lane < 16) a.comb[t * 16 + d * hc + s] = c;
    }
    __syncthreads();
    const float* Rt = a.R + (size_t) t * hc * E;
    float mixed[16];   // E <= 16 * blockDim.x
    float ss2 = 0.0f;
    const int per = E / (int) blockDim.x;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) acc += s_pre[s] * Rt[s * E + e];
        mixed[i] = acc;
        ss2 += acc * acc;
    }
    ss2 = block_sum(ss2, sred);
    const float inv2 = rsqrtf(ss2 / (float) E + a.norm_eps);
    __half* x16 = (__half*) a.x16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        const float xv = mixed[i] * inv2 * a.norm_w[e];
        a.x[(size_t) t * E + e] = xv;
        x16[(size_t) t * E + e] = __float2half(xv);
    }
}

// ---------------------------------------------------------------- KDA
struct Ptr3 {
    const float* p[3];
};
struct WPtr3 {
    float* p[3];
};

// one thread a channel and a run of kConvRun tokens, the window sliding in registers: each input is read once (one
// thread an output read it dconv times and split a 64-bit index twice - 6.6 ms for a 4096-token sub-batch of a
// 3090, ~7x its traffic; now ~1 ms).  The same taps in the same order: bitwise the same outputs.
constexpr int kConvRun = 16;
template <int HIST>
__global__ void __launch_bounds__(256) kda_conv_kernel(Ptr3 proj, Ptr3 w, const float* __restrict__ conv_state,
                                                       WPtr3 out, int T, int DI) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= DI) return;
    const int role = blockIdx.z, t0 = blockIdx.y * kConvRun, t1 = min(T, t0 + kConvRun);
    const float* in = proj.p[role];
    const float* st = conv_state + (size_t) role * DI * HIST + (size_t) HIST * c;
    const float* wc = w.p[role] + (size_t) (HIST + 1) * c;
    float wr[HIST + 1], win[HIST > 0 ? HIST : 1];
#pragma unroll
    for (int j = 0; j <= HIST; ++j) wr[j] = wc[j];
#pragma unroll
    for (int j = 0; j < HIST; ++j) {
        const int tt = t0 - HIST + j;
        win[j] = tt >= 0 ? in[(size_t) tt * DI + c] : st[HIST + tt];
    }
    float* o = out.p[role];
    for (int t = t0; t < t1; ++t) {
        const float cur = in[(size_t) t * DI + c];
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < HIST; ++tap) acc += wr[tap] * win[tap];
        acc += wr[HIST] * cur;
        o[(size_t) t * DI + c] = acc / (1.0f + __expf(-acc));
#pragma unroll
        for (int j = 0; j + 1 < HIST; ++j) win[j] = win[j + 1];
        if (HIST > 0) win[HIST > 0 ? HIST - 1 : 0] = cur;
    }
}

__global__ void kda_conv_state_1ch_kernel(const float* __restrict__ proj, float* __restrict__ conv_state_role,
                                          int T, int DI, int dconv) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= DI) return;
    const int hist = dconv - 1;
    float* st = conv_state_role + (size_t) hist * c;
    float old[8];
    for (int j = 0; j < hist && j < 8; ++j) old[j] = st[j];
    for (int j = 0; j < hist && j < 8; ++j) {
        const int tt = T - hist + j;
        st[j] = tt >= 0 ? proj[(size_t) tt * DI + c] : old[hist + tt];
    }
}

__global__ void kda_conv_state_kernel(Ptr3 proj, float* __restrict__ conv_state, int T, int DI, int dconv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * DI) return;
    const int role = i / DI, c = i - role * DI;
    const int hist = dconv - 1;
    float* st = conv_state + (size_t) role * DI * hist + (size_t) hist * c;
    float old[8];
    for (int j = 0; j < hist && j < 8; ++j) old[j] = st[j];
    for (int j = 0; j < hist && j < 8; ++j) {
        const int tt = T - hist + j;
        st[j] = tt >= 0 ? proj.p[role][(size_t) tt * DI + c] : old[hist + tt];
    }
}

__global__ void __launch_bounds__(256) kda_rec_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                                      const float* __restrict__ v, const float* __restrict__ g1_raw,
                                                      const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                                                      float lb, const float* __restrict__ beta_raw,
                                                      float* __restrict__ state, const float* __restrict__ g2_raw,
                                                      const float* __restrict__ norm_w, float eps, int n_head, int T,
                                                      __half* __restrict__ out) {
    constexpr int HD = 128;
    const int h = blockIdx.x, t = threadIdx.x, j = t & (HD - 1), half = t >> 7;
    const int DI = n_head * HD;
    __shared__ float sq[HD], sk[HD], sdec[HD], sdel[HD];
    __shared__ float sacc[2][HD];
    __shared__ float sred[32];
    float* Sh = state + (size_t) h * HD * HD;
    float reg[64];
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) reg[ii] = Sh[(half * 64 + ii) * HD + j];
    const float a_h = ssm_a[h];
    const float nw = norm_w[j];
    const float dtb = t < HD ? dt_bias[h * HD + t] : 0.0f;
    for (int tok = 0; tok < T; ++tok) {
        const size_t base = (size_t) tok * DI + (size_t) h * HD;
        float qv = 0.0f, kv = 0.0f, gr = 0.0f;
        if (t < HD) {
            qv = q[base + t];
            kv = k[base + t];
            gr = g1_raw[base + t];
        }
        const float b = 1.0f / (1.0f + expf(-beta_raw[(size_t) tok * n_head + h]));
        const float vj = half == 0 ? v[base + j] : 0.0f;
        const float g2 = half == 0 ? g2_raw[base + j] : 0.0f;
        const float ssq = block_sum(qv * qv, sred);
        const float ssk = block_sum(kv * kv, sred);
        if (t < HD) {
            sq[t] = qv * rsqrtf(ssq + 1e-6f);
            sk[t] = kv * rsqrtf(ssk + 1e-6f);
            sdec[t] = __expf(lb * dsigmoid(-(gr + dtb) * a_h));
        }
        __syncthreads();
        float A = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float s = reg[ii] * sdec[i];
            reg[ii] = s;
            A += s * sk[i];
        }
        sacc[half][j] = A;
        __syncthreads();
        if (half == 0) sdel[j] = b * (vj - (sacc[0][j] + sacc[1][j]));
        __syncthreads();
        const float dl = sdel[j];
        float O = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float s2 = reg[ii] + sk[i] * dl;
            reg[ii] = s2;
            O += s2 * sq[i];
        }
        __syncthreads();
        sacc[half][j] = O;
        __syncthreads();
        const float o = (sacc[0][j] + sacc[1][j]) * rsqrtf((float) HD);
        float ss = half == 0 ? o * o : 0.0f;
        ss = block_sum(ss, sred);
        const float inv = rsqrtf(ss / (float) HD + eps);
        if (half == 0) out[base + j] = __float2half(o * inv * nw * dsigmoid(g2));
    }
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) Sh[(half * 64 + ii) * HD + j] = reg[ii];
}

// ---- kda_rec in three parts (kda_rec_split): the prologue and the output gate as parallel kernels, the
//      recurrence with KJ value columns a block - each head over 128 / KJ blocks, 3 barriers a token, the next
//      token's key-dim values loaded while this one computes
__global__ void __launch_bounds__(128) kda_prep_kernel(float* __restrict__ q, float* __restrict__ k,
                                                       float* __restrict__ g1, const float* __restrict__ dt_bias,
                                                       const float* __restrict__ ssm_a, float lb, int n_head) {
    __shared__ float sred[32];
    const int h = blockIdx.y, i = threadIdx.x;
    const size_t base = ((size_t) blockIdx.x * n_head + h) * 128 + i;
    const float qv = q[base], kv = k[base];
    const float ssq = block_sum(qv * qv, sred);
    const float ssk = block_sum(kv * kv, sred);
    q[base] = qv * rsqrtf(ssq + 1e-6f);
    k[base] = kv * rsqrtf(ssk + 1e-6f);
    g1[base] = __expf(lb * dsigmoid(-(g1[base] + dt_bias[h * 128 + i]) * ssm_a[h]));
}

template <int KJ>
__global__ void __launch_bounds__(256) kda_rec_split_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                                                            float* v, const float* __restrict__ dec,
                                                            const float* __restrict__ beta_raw,
                                                            float* __restrict__ state, int n_head, int T) {
    constexpr int HD = 128, NG = 256 / KJ, IPT = HD / NG;   // NG groups of IPT key dims, a thread a column of each
    const int h = blockIdx.x, t = threadIdx.x, jj = t % KJ, gi = t / KJ;
    const int j = blockIdx.y * KJ + jj;
    const int DI = n_head * HD;
    __shared__ float sq[HD], sk[HD], sd[HD];
    __shared__ float sA[NG][KJ], sO[NG][KJ];
    float* Sh = state + (size_t) h * HD * HD;
    float reg[IPT];
#pragma unroll
    for (int ii = 0; ii < IPT; ++ii) reg[ii] = Sh[(gi * IPT + ii) * HD + j];
    float pq = 0.0f, pk = 0.0f, pd = 0.0f;
    if (t < HD && T > 0) {
        pq = qn[(size_t) h * HD + t];
        pk = kn[(size_t) h * HD + t];
        pd = dec[(size_t) h * HD + t];
    }
    for (int tok = 0; tok < T; ++tok) {
        const size_t base = (size_t) tok * DI + (size_t) h * HD;
        // (every read of sq/sk/sd for the token before ended before its third barrier)
        if (t < HD) {
            sq[t] = pq;
            sk[t] = pk;
            sd[t] = pd;
            if (tok + 1 < T) {
                pq = qn[base + DI + t];
                pk = kn[base + DI + t];
                pd = dec[base + DI + t];
            }
        }
        const float vj = v[base + j];
        const float b = 1.0f / (1.0f + expf(-beta_raw[(size_t) tok * n_head + h]));
        __syncthreads();
        float A = 0.0f;
#pragma unroll
        for (int ii = 0; ii < IPT; ++ii) {
            const int i = gi * IPT + ii;
            const float s = reg[ii] * sd[i];
            reg[ii] = s;
            A += s * sk[i];
        }
        sA[gi][jj] = A;
        __syncthreads();
        float At = 0.0f;
#pragma unroll
        for (int g = 0; g < NG; ++g) At += sA[g][jj];
        const float dl = b * (vj - At);
        float O = 0.0f;
#pragma unroll
        for (int ii = 0; ii < IPT; ++ii) {
            const int i = gi * IPT + ii;
            const float s2 = reg[ii] + sk[i] * dl;
            reg[ii] = s2;
            O += s2 * sq[i];
        }
        sO[gi][jj] = O;
        __syncthreads();
        if (gi == 0) {   // the raw output over v: only this column's threads read v[base + j], before the barriers
            float Ot = 0.0f;
#pragma unroll
            for (int g = 0; g < NG; ++g) Ot += sO[g][jj];
            v[base + j] = Ot;
        }
    }
#pragma unroll
    for (int ii = 0; ii < IPT; ++ii) Sh[(gi * IPT + ii) * HD + j] = reg[ii];
}

__global__ void __launch_bounds__(128) kda_out_kernel(const float* __restrict__ o_raw, const float* __restrict__ g2_raw,
                                                      const float* __restrict__ norm_w, float eps, int n_head,
                                                      __half* __restrict__ out) {
    __shared__ float sred[32];
    const int j = threadIdx.x;
    const size_t base = ((size_t) blockIdx.x * n_head + blockIdx.y) * 128 + j;
    const float o = o_raw[base] * rsqrtf(128.0f);
    const float ss = block_sum(o * o, sred);
    const float inv = rsqrtf(ss / 128.0f + eps);
    out[base] = __float2half(o * inv * norm_w[j] * dsigmoid(g2_raw[base]));
}

// ---------------------------------------------------------------- DSA
// value c of a latent row y into row `row` of a cache (FP16 rows, or INT8 records written by whole warps)
__device__ __forceinline__ void lat_put(uint16_t* lat, int row, float y, bool q8, int kv_lora, int c) {
    if (q8) {
        uint8_t* rec = (uint8_t*) lat8_rec(lat, kv_lora, row);
        float amax = fabsf(y);
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const __half d16 = __float2half(amax / 127.0f);
        const float d = __half2float(d16);
        ((int8_t*) rec)[c] = (int8_t) (d > 0.0f ? max(-127, min(127, __float2int_rn(y / d))) : 0);
        if ((c & 31) == 0) ((__half*) (rec + kv_lora))[c >> 5] = d16;
    } else {
        lat[(size_t) kv_lora * row + c] = lat_h(y);
    }
}
__global__ void __launch_bounds__(512) dsa_prep_kernel(const DsaPrepArgs a) {
    __shared__ float sred[32];
    const int t = blockIdx.x, role = blockIdx.y, tid = threadIdx.x;
    const int p = a.p0 + t;
    if (role == 0) {
        if (a.qr_raw == nullptr) return;   // the NextN block's cache fill needs no queries
        float vals[4];
        float ss = 0.0f;
        int n = 0;
        for (int e = tid; e < a.q_lora && n < 4; e += 512, ++n) {
            vals[n] = a.qr_raw[(size_t) t * a.q_lora + e];
            ss += vals[n] * vals[n];
        }
        ss = block_sum(ss, sred);
        const float inv = rsqrtf(ss / (float) a.q_lora + a.eps);
        n = 0;
        __half* q16 = (__half*) a.qr16;
        for (int e = tid; e < a.q_lora && n < 4; e += 512, ++n) {
            const float y = vals[n] * inv * a.q_a_norm[e];
            a.qr[(size_t) t * a.q_lora + e] = y;
            q16[(size_t) t * a.q_lora + e] = __float2half(y);
        }
        return;
    }
    if (role == 1) {
        const float v = tid < a.kv_lora ? a.kv_raw[(size_t) t * a.kv_lora + tid] : 0.0f;
        const float ss = block_sum(v * v, sred);
        const float inv = rsqrtf(ss / (float) a.kv_lora + a.eps);
        if (tid < a.kv_lora) {   // (kv_lora % 32 == 0: whole warps)
            const float y = v * inv * a.kv_norm[tid];
            if (a.lat != nullptr) lat_put(a.lat, p, y, a.lat_q8, a.kv_lora, tid);
            if (a.lat_host != nullptr) {   // KV streaming: the host copy, and the block's VRAM slot when it is resident
                lat_put(a.lat_host, p, y, a.lat_q8, a.kv_lora, tid);
                const int sl = a.lat_table[p / a.lat_page];
                if (sl >= 0) lat_put(a.lat_slots, sl * a.lat_page + p % a.lat_page, y, a.lat_q8, a.kv_lora, tid);
            }
        }
        return;
    }
    const int K = a.idx_key;
    const float v = tid < K ? a.ik_raw[(size_t) t * K + tid] : 0.0f;
    const float s1 = block_sum(v, sred);
    const float s2 = block_sum(v * v, sred);
    const float mu = s1 / (float) K;
    const float inv = rsqrtf(s2 / (float) K - mu * mu + a.eps);
    if (tid < K) {
        a.ik_cache[(size_t) K * (p % a.ring) + tid] = (v - mu) * inv * a.k_norm_w[tid] + a.k_norm_b[tid];
        a.ig_cache[(size_t) K * (p % a.ring) + tid] = a.ig_raw[(size_t) t * K + tid];
    }
}

__global__ void dsa_pool_kernel(const float* __restrict__ ik, const float* __restrict__ ig, const float* __restrict__ ape,
                                float* __restrict__ pooled, int K, int kpool, int pool0, int ring) {
    const int pi = pool0 + blockIdx.x, tid = threadIdx.x;
    if (tid >= K) return;
    float lg[16];
    float mx = -INFINITY;
    for (int m = 0; m < kpool && m < 16; ++m) {
        lg[m] = ig[(size_t) tid + (size_t) K * ((pi * kpool + m) % ring)] + ape[tid + K * m];
        mx = fmaxf(mx, lg[m]);
    }
    float den = 0.0f;
    for (int m = 0; m < kpool && m < 16; ++m) {
        lg[m] = expf(lg[m] - mx);
        den += lg[m];
    }
    float acc = 0.0f;
    for (int m = 0; m < kpool && m < 16; ++m) acc += (lg[m] / den) * ik[(size_t) tid + (size_t) K * ((pi * kpool + m) % ring)];
    pooled[(size_t) tid + (size_t) K * pi] = acc;
}

constexpr int SCORE_POOLS = 64;   // pools per block (8 warps x 8)
__global__ void __launch_bounds__(256) dsa_score_kernel(const float* __restrict__ iq, const float* __restrict__ pooled,
                                                        const float* __restrict__ iw, int key_dim, int idx_heads,
                                                        int p0, int kpool, float* __restrict__ score, int score_ld) {
    extern __shared__ float s_iq[];   // idx_heads * key_dim, then idx_heads weights
    const int t = blockIdx.y;
    const int n_vis = (p0 + t + 1) / kpool;
    const int pbeg = blockIdx.x * SCORE_POOLS;
    if (pbeg >= n_vis) return;
    float* s_iw = s_iq + idx_heads * key_dim;
    for (int i = threadIdx.x; i < idx_heads * key_dim; i += blockDim.x) s_iq[i] = iq[(size_t) t * idx_heads * key_dim + i];
    for (int i = threadIdx.x; i < idx_heads; i += blockDim.x) s_iw[i] = iw[(size_t) t * idx_heads + i];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int pend = min(n_vis, pbeg + SCORE_POOLS);
    for (int p = pbeg + warp; p < pend; p += 8) {
        const float* pk = pooled + (size_t) key_dim * p;
        float acc = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.0f;
            for (int e = lane; e < key_dim; e += 32) dot += s_iq[h * key_dim + e] * pk[e];
            dot = warp_sum(dot);
            acc += fmaxf(dot, 0.0f) * s_iw[h];
        }
        if (lane == 0) score[(size_t) t * score_ld + p] = acc;
    }
}

// The same scores as a register-tiled FP32 GEMM (idx_heads 32, key_dim 128): a block takes 4 tokens' 128 (token, head)
// query rows against 64 pools, k in chunks of 32 through shared memory, 8 x 4 accumulators a thread; the epilogue sums
// relu(dot) * w over each token's 32 heads.  FP32 throughout - only the summation order differs from dsa_score_kernel
// (which split each 128-long dot across a warp and shuffled it down once a head and pool: ~0.9 TFLOPS on a 3090,
// 111 ms for 4096 tokens at position 10240; this one ~15x faster).
constexpr int TS_T = 4, TS_P = 64, TS_K = 32;
__global__ void __launch_bounds__(256) dsa_score_tiled_kernel(const float* __restrict__ iq,
                                                              const float* __restrict__ pooled,
                                                              const float* __restrict__ iw, int p0, int kpool, int T,
                                                              int max_vis, float* __restrict__ score, int score_ld) {
    constexpr int H = 32, K = 128, R = TS_T * H;   // 128 query rows
    __shared__ float As[TS_K][R + 4];              // [k][row]
    __shared__ float Bs[TS_K][TS_P + 4];           // [k][pool]
    __shared__ float red[4][TS_T][TS_P];           // the 4 head quarters' partial sums
    const int t0 = blockIdx.y * TS_T, pbeg = blockIdx.x * TS_P;
    const int t_last = min(T, t0 + TS_T) - 1;
    if (pbeg >= (p0 + t_last + 1) / kpool) return;   // no pool of this tile is visible to any of its tokens
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;   // rows ty*8 .. +7, pools tx*4 .. +3
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TS_K) {
        // A: 128 rows x 32 k = 1024 float4, 4 a thread (row = token-in-tile * 32 + head)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = tid + 256 * q, r = idx >> 3, kk = (idx & 7) * 4;
            const int t = t0 + (r >> 5);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < T) v = *(const float4*) (iq + ((size_t) t * H + (r & 31)) * K + k0 + kk);
            As[kk + 0][r] = v.x;
            As[kk + 1][r] = v.y;
            As[kk + 2][r] = v.z;
            As[kk + 3][r] = v.w;
        }
        // B: 64 pools x 32 k = 512 float4, 2 a thread
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int idx = tid + 256 * q, pp = idx >> 3, kk = (idx & 7) * 4;
            const int p = pbeg + pp;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (p < max_vis) v = *(const float4*) (pooled + (size_t) p * K + k0 + kk);
            Bs[kk + 0][pp] = v.x;
            Bs[kk + 1][pp] = v.y;
            Bs[kk + 2][pp] = v.z;
            Bs[kk + 3][pp] = v.w;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < TS_K; ++kk) {
            const float4 a0 = *(const float4*) &As[kk][ty * 8], a1 = *(const float4*) &As[kk][ty * 8 + 4];
            const float4 b = *(const float4*) &Bs[kk][tx * 4];
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, bb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], bb[j], acc[i][j]);
        }
        __syncthreads();
    }
    // epilogue: this thread's 8 heads (quarter ty & 3 of token ty >> 2) -> relu * w, summed; then the 4 quarters
    const int tt = ty >> 2, qh = ty & 3, t = t0 + tt;
    float wv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wv[i] = t < T ? iw[(size_t) t * H + qh * 8 + i] : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += fmaxf(acc[i][j], 0.0f) * wv[i];
        red[qh][tt][tx * 4 + j] = sum;
    }
    __syncthreads();
    // 256 threads = 4 tokens x 64 pools
    {
        const int ot = tid >> 6, op = tid & 63, tok = t0 + ot, p = pbeg + op;
        if (tok < T && p < (p0 + tok + 1) / kpool)
            score[(size_t) tok * score_ld + p] = red[0][ot][op] + red[1][ot][op] + red[2][ot][op] + red[3][ot][op];
    }
}

#ifdef STRATA_USE_MUSA
__device__ __forceinline__ unsigned pf_dsa_key(float f) {
    if (isnan(f)) return 0u;
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ int pf_warp_scan_inc(int v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}
__device__ __forceinline__ void pf_select_top_pools_fast(const float* __restrict__ sc, int n_vis, int top, int kpool,
                                                         int* __restrict__ cells) {
    constexpr int NT = 1024;
    __shared__ unsigned s_hist[8][256];
    __shared__ int s_wgt[32], s_weq[32];
    __shared__ unsigned s_prefix, s_mask;
    __shared__ int s_need;
    __shared__ int s_top[1024];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hbank = warp & 7;
    if (tid == 0) { s_prefix = 0u; s_mask = 0u; s_need = top; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid >> 8][tid & 255] = 0u;
        s_hist[(tid >> 8) + 4][tid & 255] = 0u;
        __syncthreads();
        const unsigned prefix = s_prefix, mask = s_mask;
        for (int i = tid; i < n_vis; i += NT) {
            const unsigned k = pf_dsa_key(sc[i]);
            if ((k & mask) == prefix) atomicAdd(&s_hist[hbank][(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        int c = 0, w_inc = 0;
        if (tid < 256) {
            const int bidx = 255 - tid;
            c = (int) (s_hist[0][bidx] + s_hist[1][bidx] + s_hist[2][bidx] + s_hist[3][bidx] +
                       s_hist[4][bidx] + s_hist[5][bidx] + s_hist[6][bidx] + s_hist[7][bidx]);
            w_inc = pf_warp_scan_inc(c, lane);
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
    const int chunk = (n_vis + NT - 1) / NT;
    const int lo = tid * chunk < n_vis ? tid * chunk : n_vis;
    const int hi = lo + chunk < n_vis ? lo + chunk : n_vis;
    int gt = 0, eq = 0;
    for (int i = lo; i < hi; ++i) {
        const unsigned k = pf_dsa_key(sc[i]);
        gt += (k > cut);
        eq += (k == cut);
    }
    const int w_gt = pf_warp_scan_inc(gt, lane);
    const int w_eq = pf_warp_scan_inc(eq, lane);
    if (lane == 31) { s_wgt[warp] = w_gt; s_weq[warp] = w_eq; }
    __syncthreads();
    if (warp == 0) {
        s_wgt[lane] = pf_warp_scan_inc(s_wgt[lane], lane);
        s_weq[lane] = pf_warp_scan_inc(s_weq[lane], lane);
    }
    __syncthreads();
    const int n_gt = s_wgt[31];
    int og = (w_gt - gt) + (warp > 0 ? s_wgt[warp - 1] : 0);
    int oe = (w_eq - eq) + (warp > 0 ? s_weq[warp - 1] : 0);
    for (int i = lo; i < hi; ++i) {
        const unsigned k = pf_dsa_key(sc[i]);
        if (k > cut) s_top[og++] = i;
        else if (k == cut) { if (oe < need_eq) s_top[n_gt + oe] = i; ++oe; }
    }
    __syncthreads();
    const int n_top_cells = top * kpool;
    for (int i = tid; i < n_top_cells; i += NT) {
        const int r = i / kpool, m = i - r * kpool;
        cells[i] = s_top[r] * kpool + m;
    }
}
#endif
__global__ void __launch_bounds__(1024) dsa_select_kernel(const float* __restrict__ score, int score_ld, int p0,
                                                          int kpool, int top_pools_max, int tail, int n_sel_max,
                                                          int* __restrict__ cells_all, int* __restrict__ n_sel_out) {
    const int t = blockIdx.x;
    const int pos = p0 + t;
    const int n_vis = (pos + 1) / kpool;
    const int top = min(top_pools_max, n_vis);
    const int n_sel = kpool * top + (tail ? kpool - 1 : 0);
    int* cells = cells_all + (size_t) t * n_sel_max;
    for (int i = threadIdx.x; i < n_sel; i += blockDim.x) cells[i] = -1;
    if (threadIdx.x == 0) n_sel_out[t] = n_sel;
    __syncthreads();
    if (n_vis <= top_pools_max) {
        for (int i = threadIdx.x; i < n_vis * kpool; i += blockDim.x) cells[i] = i;
    } else {
#ifdef STRATA_USE_MUSA
        if (top <= 1024) {
            pf_select_top_pools_fast(score + (size_t) t * score_ld, n_vis, top, kpool, cells);
        } else
#endif
        // the top pools in rank order, O(n_vis) - src/kernels/cuda/dsa_topk.cuh
        strata::kernels::dsa::select_top_pools(score + (size_t) t * score_ld, n_vis, top, kpool, cells);
    }
    __syncthreads();
    if (threadIdx.x == 0 && tail) {
        for (int m = 0; m < kpool - 1; ++m) {
            const int cell = n_vis * kpool + m;
            if (cell <= pos) cells[top * kpool + m] = cell;
        }
    }
}

// MLA attention for a chunk: block = (token, 16 heads).  The token's cells are walked in chunks of 32 latent rows
// (loaded into shared memory once for the 16 heads), with an online softmax per head; thread c owns the context
// columns c and c + 256 of all 16 heads.  The rows stay FP16 in shared memory, as in the cache (read as F32, the
// same values): 34 KB, under the 48 KB every card gives without an opt-in - F32 rows (66 KB) were over Turing's
// 64 KB, and every launch failed there (issue #8).
constexpr int MB_HG = 16, MB_CH = 32;
// MB_CH_USE: how many of the token's cells are staged in shared memory at a time (sL is MB_CH_USE x 512 FP16).
// It sets this kernel's OCCUPANCY, and on this backend that was the whole cost of the prompt attention.
// The block is 256 threads, but this card's physical warp is 128 lanes (research/r18/occ.mu), so a block is
// only TWO wave slots and the card has 48 of them; shared memory here is 73728 B a CU.  At MB_CH_USE = 32 the
// request is 34816 B, i.e. TWO blocks a CU = 4 of 48 waves = 8% occupancy - and the kernel measured 0.95
// TFLOP/s against this card's 9.20 TFLOP/s F32 FMA peak.  Halving the staged rows to 16 asks 17408 B, four
// blocks fit, 17% occupancy, and the same kernel runs 1.55x faster (0.1377 -> 0.0869 ms a token-layer, 0.95 ->
// 1.50 TFLOP/s) with the same output to 8.8e-08 relative L2 (research/r22/mbch.mu, T=2048, the engine's own
// ascending-prefix cell pattern).  8 is slower again (1.35x): past 17% it is the __syncthreads() once every
// MB_CH_USE cells, not occupancy, that binds.  Must stay 1..32: the softmax walks a 32-lane warp over the
// MB_CH scores of a head, so the lanes past MB_CH_USE are masked (-INFINITY in, nothing written back).
constexpr int MB_CH_USE = 16;
static_assert(MB_CH_USE >= 1 && MB_CH_USE <= MB_CH, "the softmax walk is a 32-lane warp over MB_CH_USE scores");
constexpr size_t kF32Smem = (size_t) MB_CH_USE * 512 * sizeof(uint16_t) + (size_t) MB_HG * MB_CH_USE * sizeof(float);
static_assert(kF32Smem <= 48 * 1024, "the F32 prompt attention must fit the default 48 KB of shared memory");
__global__ void __launch_bounds__(256) mla_attn_kernel(const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
                                                       const int* __restrict__ cells_all, const int* __restrict__ n_sel_arr,
                                                       int n_sel_max, int n_head, float scale, float* __restrict__ ctx, bool q8) {
    constexpr int KV = 512;
    extern __shared__ float sm[];
    uint16_t* sL = (uint16_t*) sm;   // MB_CH x KV, FP16
    float* sP = sm + MB_CH_USE * KV / 2; // MB_HG x MB_CH
    __shared__ float s_m[MB_HG], s_l[MB_HG], s_scale[MB_HG];
    __shared__ int s_cell[MB_CH_USE];
    const int t = blockIdx.x, h0 = blockIdx.y * MB_HG, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    float q0[16], q1[16];
    {
        const float* qa = q_abs + ((size_t) t * n_head + h0 + 2 * warp) * KV;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            q0[j] = qa[lane + 32 * j];
            q1[j] = qa[KV + lane + 32 * j];
        }
    }
    float acc0[MB_HG], acc1[MB_HG];
#pragma unroll
    for (int hh = 0; hh < MB_HG; ++hh) acc0[hh] = acc1[hh] = 0.0f;
    if (tid < MB_HG) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    for (int s0 = 0; s0 < ns; s0 += MB_CH_USE) {
        __syncthreads();
        if (tid < MB_CH_USE) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        __syncthreads();
        for (int i = tid; i < MB_CH_USE * KV / 4; i += blockDim.x) {
            const int s = i / (KV / 4), c4 = i - s * (KV / 4);
            const int cell = s_cell[s];
            ((uint2*) sL)[i] = cell < 0 ? make_uint2(0u, 0u)
                               : q8 ? lat8_h4(lat8_rec(lat, KV, cell), KV, c4)
                                    : ((const uint2*) (lat + (size_t) KV * cell))[c4];
        }
        __syncthreads();
        for (int s = 0; s < MB_CH_USE; ++s) {
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float l = lat_f(sL[s * KV + lane + 32 * j]);
                a0 += q0[j] * l;
                a1 += q1[j] * l;
            }
            a0 = warp_sum(a0);
            a1 = warp_sum(a1);
            if (lane == 0) {
                const bool ok = s_cell[s] >= 0;
                sP[(2 * warp) * MB_CH + s] = ok ? a0 * scale : -INFINITY;
                sP[(2 * warp + 1) * MB_CH + s] = ok ? a1 * scale : -INFINITY;
            }
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * warp + hh;
            const float v = (lane < MB_CH_USE) ? sP[h * MB_CH + lane] : -INFINITY;
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, warp_max(v));
            const float e = (v == -INFINITY) ? 0.0f : expf(v - m_new);
            const float l = warp_sum(e);
            if (lane < MB_CH_USE) sP[h * MB_CH + lane] = e;
            __syncwarp();
            if (lane == 0) {
                const float sc = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                s_scale[h] = sc;
                s_l[h] = s_l[h] * sc + l;
                s_m[h] = m_new;
            }
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < MB_HG; ++hh) {
            const float sc = s_scale[hh];
            acc0[hh] *= sc;
            acc1[hh] *= sc;
        }
        for (int s = 0; s < MB_CH_USE; ++s) {
            const float l0 = lat_f(sL[s * KV + tid]), l1 = lat_f(sL[s * KV + tid + 256]);
#pragma unroll
            for (int hh = 0; hh < MB_HG; ++hh) {
                const float p = sP[hh * MB_CH + s];
                acc0[hh] += p * l0;
                acc1[hh] += p * l1;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int hh = 0; hh < MB_HG; ++hh) {
        const float L = s_l[hh];
        const float inv = L > 0.0f ? 1.0f / L : 0.0f;
        float* o = ctx + ((size_t) t * n_head + h0 + hh) * KV;
        o[tid] = acc0[hh] * inv;
        o[tid + 256] = acc1[hh] * inv;
    }
}

#if !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
// The same attention on the tensor cores (sm_70+): block = (token, 16 heads), 8 warps.  The token's cells are walked
// in chunks of 32: their latent rows go to FP16 in shared memory, the scores S = Q16 . L^T come from the tensor cores
// (two 16-cell tiles, the K = 512 split in four quarters across the warps and summed), the softmax is the online one
// above in F32, and the context O (F32, in shared memory) is rescaled and O += P . L (32 column tiles, 4 a warp).
// FP16 operands with F32 accumulation, as flash attention: the context is within ~1e-3 of the F32 kernel's.
// 91 KB of shared memory a block - more than Turing allows (64 KB): there the register variant below runs.
constexpr int TC_HG = 16, TC_CH = 32;
constexpr size_t kTcSmem = (size_t) TC_HG * 512 * 4 + (size_t) TC_HG * 512 * 2 + (size_t) TC_CH * 512 * 2 +
                           (size_t) 4 * TC_HG * TC_CH * 4 + (size_t) TC_HG * TC_CH * 2;
__global__ void __launch_bounds__(256) mla_attn_tc_kernel(const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
                                                          const int* __restrict__ cells_all,
                                                          const int* __restrict__ n_sel_arr, int n_sel_max, int n_head,
                                                          float scale, float* __restrict__ ctx, bool q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // Pascal (sm_6x): no tensor cores - mla_attn takes the F32 kernel there (major < 7), never this one
#else
    using namespace nvcuda;
    constexpr int KV = 512;
    extern __shared__ __align__(128) unsigned char tc_sm[];
    float* sO = (float*) tc_sm;                          // TC_HG x KV, F32
    __half* sQ = (__half*) (sO + TC_HG * KV);            // TC_HG x KV
    __half* sL = sQ + TC_HG * KV;                        // TC_CH x KV
    float* sPart = (float*) (sL + TC_CH * KV);           // 4 x TC_HG x TC_CH: the scores' K quarters
    __half* sP = (__half*) (sPart + 4 * TC_HG * TC_CH);  // TC_HG x TC_CH: exp(s - m)
    __shared__ float s_m[TC_HG], s_l[TC_HG], s_sc[TC_HG];
    __shared__ int s_cell[TC_CH];
    const int t = blockIdx.x, h0 = blockIdx.y * TC_HG, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const float* qa = q_abs + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < TC_HG * KV; i += blockDim.x) {
        sQ[i] = __float2half(qa[i]);
        sO[i] = 0.0f;
    }
    if (tid < TC_HG) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    // a chunk's latent rows travel through registers (32 rows x 64 uint4 = 8 a thread): the next chunk's loads are
    // issued before this chunk's arithmetic, so they arrive while it runs
    constexpr int PRE = TC_CH * (KV / 8) / 256;
    uint4 pre[PRE];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            const int cell = c0 + s < ns ? cl[c0 + s] : -1;
            pre[k] = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                     : q8 ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                          : ((const uint4*) (lat + (size_t) KV * cell))[c8];
        }
    };
    issue(0);
    for (int s0 = 0; s0 < ns; s0 += TC_CH) {
        __syncthreads();   // the previous chunk's product has read sL and sP
        if (tid < TC_CH) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            ((uint4*) (sL + s * KV))[c8] = pre[k];
        }
        if (s0 + TC_CH < ns) issue(s0 + TC_CH);
        __syncthreads();
        {
            const int n0 = (warp & 1) * 16, kq = (warp >> 1) * (KV / 4);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < KV / 4; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(a, sQ + kq + k, KV);
                wmma::load_matrix_sync(b, sL + (size_t) n0 * KV + kq + k, KV);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(sPart + (warp >> 1) * TC_HG * TC_CH + n0, acc, TC_CH, wmma::mem_row_major);
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * warp + hh;
            float v = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) v += sPart[q * TC_HG * TC_CH + h * TC_CH + lane];
            v = s_cell[lane] >= 0 ? v * scale : -INFINITY;
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, warp_max(v));
            const float e = (v == -INFINITY) ? 0.0f : expf(v - m_new);
            const float l = warp_sum(e);
            sP[h * TC_CH + lane] = __float2half(e);
            if (lane == 0) {
                const float sc = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                s_sc[h] = sc;
                s_l[h] = s_l[h] * sc + l;
                s_m[h] = m_new;
            }
        }
        __syncthreads();
        for (int i = tid; i < TC_HG * KV; i += blockDim.x) sO[i] *= s_sc[i / KV];
        __syncthreads();
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
            wmma::load_matrix_sync(a0, sP, TC_CH);
            wmma::load_matrix_sync(a1, sP + 16, TC_CH);
#pragma unroll
            for (int j = 0; j < KV / 16 / 8; ++j) {
                const int c0 = (warp * (KV / 16 / 8) + j) * 16;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b0, b1;
                wmma::load_matrix_sync(acc, sO + c0, KV, wmma::mem_row_major);
                wmma::load_matrix_sync(b0, sL + c0, KV);
                wmma::load_matrix_sync(b1, sL + 16 * KV + c0, KV);
                wmma::mma_sync(acc, a0, b0, acc);
                wmma::mma_sync(acc, a1, b1, acc);
                wmma::store_matrix_sync(sO + c0, acc, KV, wmma::mem_row_major);
            }
        }
    }
    __syncthreads();
    float* o = ctx + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < TC_HG * KV; i += blockDim.x) {
        const float L = s_l[i / KV];
        o[i] = L > 0.0f ? sO[i] / L : 0.0f;
    }
#endif
}

// The same attention, two passes and 32 heads a block (DeepSeek-V4's prompt attention, glm_dsv4.cu rows_attn_tc): block
// = (token, 32 heads), 256 threads, tiles of 32 cells (their latent rows FP16 in shared memory, read once a pass for 32
// heads instead of 16).  Pass 1 the exact softmax max / sum per head; pass 2 P = exp(s - m) (FP16) . L straight into
// wmma accumulators - no per-chunk rescale of a context in shared memory - then / sum.  FP16 operands, F32 sums.
constexpr int T2_H = 32, T2_C = 32, T2_LD = 512 + 8, T2_CP = T2_C + 8;
constexpr int T2_RT = T2_H / 16, T2_KP = 8 / (2 * T2_RT), T2_KW = 512 / T2_KP;   // row tiles; score k-parts; width
constexpr int T2_CPT = T2_H * T2_C / 256, T2_TPH = T2_C / T2_CPT;               // softmax: columns a thread, threads a head
constexpr int T2_CT = 32 * T2_RT / 8;                                           // PV: output tiles a warp
constexpr size_t kT2Smem = (size_t) (T2_H + T2_C) * T2_LD * 2 + (size_t) T2_KP * T2_H * T2_C * 4 +
                           (size_t) T2_H * T2_CP * 2 + (size_t) 2 * T2_H * 4;
__global__ void __launch_bounds__(256) mla_attn_tc2_kernel(const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
                                                           const int* __restrict__ cells_all,
                                                           const int* __restrict__ n_sel_arr, int n_sel_max, int n_head,
                                                           float scale, float* __restrict__ ctx, bool q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // Pascal (sm_6x): no tensor cores - mla_attn takes the F32 kernel there (major < 7), never this one
#else
    using namespace nvcuda;
    constexpr int KV = 512;
    extern __shared__ __align__(128) unsigned char t2_sm[];
    __half* sq = (__half*) t2_sm;                           // T2_H x T2_LD
    __half* srow = sq + T2_H * T2_LD;                       // T2_C x T2_LD (the end: T2_H x 256 floats over it)
    float* spart = (float*) (srow + T2_C * T2_LD);          // T2_KP x T2_H x T2_C
    __half* sp16 = (__half*) (spart + T2_KP * T2_H * T2_C); // T2_H x T2_CP
    float* sm = (float*) (sp16 + T2_H * T2_CP);             // T2_H max
    float* sl = sm + T2_H;                                  // T2_H sums
    __shared__ int s_cell[T2_C];
    const int t = blockIdx.x, h0 = blockIdx.y * T2_H, tid = threadIdx.x, wp = tid >> 5;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const float* qa = q_abs + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < T2_H * KV; i += 256) sq[(i / KV) * T2_LD + i % KV] = __float2half_rn(qa[i]);
    if (tid < T2_H) {
        sm[tid] = -INFINITY;
        sl[tid] = 0.0f;
    }
    const int st_c = wp & 1, st_r = (wp >> 1) % T2_RT, kp = wp / (2 * T2_RT);
    const int hh = tid / T2_TPH, c0 = (tid % T2_TPH) * T2_CPT;
    const int pr = wp % T2_RT, pc0 = (wp / T2_RT) * T2_CT;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[T2_CT];
#pragma unroll
    for (int i = 0; i < T2_CT; ++i) wmma::fill_fragment(oacc[i], 0.0f);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i0 = 0; i0 < ns; i0 += T2_C) {
            __syncthreads();
            if (tid < T2_C) s_cell[tid] = i0 + tid < ns ? cl[i0 + tid] : -1;
            __syncthreads();
            for (int i = tid; i < T2_C * (KV / 8); i += 256) {
                const int rr = i / (KV / 8), c8 = i % (KV / 8), cell = s_cell[rr];
                const uint4 v = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                                : q8      ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                                          : ((const uint4*) (lat + (size_t) KV * cell))[c8];
                *(uint4*) (srow + rr * T2_LD + c8 * 8) = v;
            }
            __syncthreads();
            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
                wmma::fill_fragment(sacc, 0.0f);
#pragma unroll
                for (int kk = 0; kk < T2_KW; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fa, sq + st_r * 16 * T2_LD + kp * T2_KW + kk, T2_LD);
                    wmma::load_matrix_sync(fb, srow + st_c * 16 * T2_LD + kp * T2_KW + kk, T2_LD);
                    wmma::mma_sync(sacc, fa, fb, sacc);
                }
                wmma::store_matrix_sync(spart + kp * T2_H * T2_C + st_r * 16 * T2_C + st_c * 16, sacc, T2_C,
                                        wmma::mem_row_major);
            }
            __syncthreads();
            float sv[T2_CPT];
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const int c = c0 + jj;
                float v = 0.0f;
#pragma unroll
                for (int pp = 0; pp < T2_KP; ++pp) v += spart[pp * T2_H * T2_C + hh * T2_C + c];
                sv[jj] = s_cell[c] >= 0 ? v * scale : -INFINITY;
            }
            if (pass == 0) {
                float mt = -INFINITY;
#pragma unroll
                for (int jj = 0; jj < T2_CPT; ++jj) mt = fmaxf(mt, sv[jj]);
#pragma unroll
                for (int o = T2_TPH / 2; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
                const float mo = sm[hh], mn = fmaxf(mo, mt);
                float ps = 0.0f;
                if (mn > -INFINITY)
#pragma unroll
                    for (int jj = 0; jj < T2_CPT; ++jj) ps += sv[jj] > -INFINITY ? expf(sv[jj] - mn) : 0.0f;
#pragma unroll
                for (int o = T2_TPH / 2; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
                __syncwarp();
                if (tid % T2_TPH == 0 && mn > -INFINITY) {
                    sl[hh] = (mo > -INFINITY ? sl[hh] * expf(mo - mn) : 0.0f) + ps;
                    sm[hh] = mn;
                }
            } else {
                const float m = sm[hh];
#pragma unroll
                for (int jj = 0; jj < T2_CPT; ++jj)
                    sp16[hh * T2_CP + c0 + jj] = __float2half_rn(sv[jj] > -INFINITY ? expf(sv[jj] - m) : 0.0f);
                __syncthreads();
#pragma unroll
                for (int kk = 0; kk < T2_C; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::load_matrix_sync(fa, sp16 + pr * 16 * T2_CP + kk, T2_CP);
#pragma unroll
                    for (int i = 0; i < T2_CT; ++i) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bv;
                        wmma::load_matrix_sync(bv, srow + kk * T2_LD + (pc0 + i) * 16, T2_LD);
                        wmma::mma_sync(oacc[i], fa, bv, oacc[i]);
                    }
                }
            }
        }
    }
    __syncthreads();
    // the end, in two halves of the 512 dims (T2_H x 256 floats over the cell tile)
    float* so = (float*) srow;
    for (int half = 0; half < 2; ++half) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < T2_CT; ++i) {
            const int col = (pc0 + i) * 16 - half * (KV / 2);
            if (col >= 0 && col < KV / 2)
                wmma::store_matrix_sync(so + pr * 16 * (KV / 2) + col, oacc[i], KV / 2, wmma::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < T2_H * KV / 2; i += 256) {
            const int hl = i / (KV / 2), d = i % (KV / 2);
            const float L = sl[hl];
            ctx[((size_t) t * n_head + h0 + hl) * KV + half * (KV / 2) + d] = L > 0.0f ? so[hl * (KV / 2) + d] / L : 0.0f;
        }
    }
#endif
}

// The tc2 attention in ONE pass (Volta's default; MAYA_GLM_PREFILL_ATTN=tc2 runs tc2).  tc2 walks a token's cells
// twice - the gather and Q.K^T once for the softmax's max / sum and again for P - because a wmma accumulator's layout
// is not known on Volta, so O could not be rescaled in registers.  mma.sync.m8n8k4's is (the layout measured on a
// V100): here Q.K^T stays on wmma (into shared memory, as tc2), the online softmax keeps each head's max and sum and
// writes P (FP16) and the rescale factor, and P.V runs on mma.m8n8k4 with O in registers - warp w owns heads 16 (w & 1)
// .. +15 and dims 128 (w >> 1) .. +127 (8 groups of 16: 64 floats a lane), rescaled by its rows' factors each tile. The
// next tile's latent rows are read into registers while this one computes (Volta has no cp.async).  The design follows
// 1CatAI/1Cat-vLLM #1092 / #1125 (one pass, FP32 scores and softmax, FP16 operands, F32 sums); the code is this file's.
// Same block, tiles and shared memory as tc2: block = (token, 32 heads), 256 threads.
// The m8n8k4 layout (sm_70): a warp's 4 quad pairs qp = (L >> 2) & 3 each compute an 8 x 8 block - rows 8 (qp & 1) ..,
// columns 8 (qp >> 1) ..; A row 8 rb + (L & 3) + 4 (L >= 16) holds k 0..3; .row B: lane L holds k row L & 3, columns
// 4 (L >= 16) + i of its block; accumulator c[i]: row (L & 1) + (i & 2) + 4 (L >= 16), column (i & 4) + (L & 2) + (i & 1).
__device__ __forceinline__ void v7_mma884rr(float* c, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    (void) c, (void) a0, (void) a1, (void) b0, (void) b1;   // Pascal: never launched (major == 7 only)
#else
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#endif
}
constexpr size_t kV7Smem = kT2Smem + (size_t) T2_H * 4;   // tc2's, and the heads' rescale factors
// SPLIT (the decode, mla_decode_v70): one token's cells in splits of cblk, block (split, 32 heads) - its context
// unnormalised and its heads' max and sum go to part[split][head][KV + 2] for mla_dec_combine_kernel (n_sel_max is the
// token's cell count, n_sel_arr unused); else the prompt's block (token, 32 heads) over all its cells
template <bool SPLIT>
__global__ void __launch_bounds__(256, 1) mla_attn_v70_kernel(const float* __restrict__ q_abs,
                                                              const uint16_t* __restrict__ lat,
                                                              const int* __restrict__ cells_all,
                                                              const int* __restrict__ n_sel_arr, int n_sel_max,
                                                              int n_head, float scale, float* __restrict__ ctx, bool q8,
                                                              int cblk = 0, float* __restrict__ part = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // Pascal (sm_6x): no tensor cores - mla_attn launches this on Volta only
#else
    using namespace nvcuda;
    constexpr int KV = 512, RPT = T2_C * (KV / 8) / 256;   // a tile's 16-byte row pieces a thread
    static_assert(T2_H == 32 && T2_C == 32 && T2_KP == 2 && T2_TPH == 8 && T2_CPT == 4, "the v70 roles assume tc2's tiles");
    extern __shared__ __align__(128) unsigned char v7_sm[];
    __half* sq = (__half*) v7_sm;                           // T2_H x T2_LD
    __half* srow = sq + T2_H * T2_LD;                       // T2_C x T2_LD
    float* spart = (float*) (srow + T2_C * T2_LD);          // T2_KP x T2_H x T2_C
    __half* sp16 = (__half*) (spart + T2_KP * T2_H * T2_C); // T2_H x T2_CP
    float* sm = (float*) (sp16 + T2_H * T2_CP);             // T2_H max
    float* sl = sm + T2_H;                                  // T2_H sums
    float* sc = sl + T2_H;                                  // T2_H this tile's rescale
    __shared__ int s_cell[T2_C];
    const int t = SPLIT ? 0 : blockIdx.x, h0 = blockIdx.y * T2_H, tid = threadIdx.x, wp = tid >> 5, L = tid & 31;
    // the cells [cb0, ns) of the token: all of them, or the split's
    const int cb0 = SPLIT ? blockIdx.x * cblk : 0;
    const int ns = SPLIT ? min(n_sel_max, cb0 + cblk) : n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const float* qa = q_abs + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < T2_H * KV; i += 256) sq[(i / KV) * T2_LD + i % KV] = __float2half_rn(qa[i]);
    if (tid < T2_H) {
        sm[tid] = -INFINITY;
        sl[tid] = 0.0f;
    }
    // Q.K^T roles (tc2's): score tile (st_r, st_c), k-part kp
    const int st_c = wp & 1, st_r = (wp >> 1) & 1, kp = wp >> 2;
    // softmax roles: head hh, its columns c0 .. c0 + 3
    const int hh = tid / T2_TPH, c0 = (tid % T2_TPH) * T2_CPT;
    // P.V roles: the warp's 16 heads (pr) and 128 dims (cbase); the lane's quad pair (rb, cb), j, hi
    const int pr = wp & 1, cbase = (wp >> 1) * 128;
    const int j = L & 3, hi = L >> 4, qp = (L >> 2) & 3, rb = qp & 1, cb = qp >> 1;
    const int ra = 8 * rb + (L & 1) + 4 * hi;   // the lane's accumulator rows ra, ra + 2 of the warp's 16
    float o[8][8];
#pragma unroll
    for (int g = 0; g < 8; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[g][i] = 0.0f;
    uint4 pre[RPT];
    const auto fetch = [&](int i0) {
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int i = tid + 256 * r, rr = i / (KV / 8), c8 = i % (KV / 8);
            const int cell = i0 + rr < ns ? cl[i0 + rr] : -1;
            pre[r] = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                     : q8      ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                               : ((const uint4*) (lat + (size_t) KV * cell))[c8];
        }
    };
    if (ns > cb0) fetch(cb0);
    for (int i0 = cb0; i0 < ns; i0 += T2_C) {
        __syncthreads();   // (the last tile's P.V has read srow and sp16)
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int i = tid + 256 * r, rr = i / (KV / 8), c8 = i % (KV / 8);
            *(uint4*) (srow + rr * T2_LD + c8 * 8) = pre[r];
        }
        if (tid < T2_C) s_cell[tid] = i0 + tid < ns ? cl[i0 + tid] : -1;
        __syncthreads();
        if (i0 + T2_C < ns) fetch(i0 + T2_C);   // in flight while this tile computes
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
            wmma::fill_fragment(sacc, 0.0f);
#pragma unroll
            for (int kk = 0; kk < T2_KW; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, sq + st_r * 16 * T2_LD + kp * T2_KW + kk, T2_LD);
                wmma::load_matrix_sync(fb, srow + st_c * 16 * T2_LD + kp * T2_KW + kk, T2_LD);
                wmma::mma_sync(sacc, fa, fb, sacc);
            }
            wmma::store_matrix_sync(spart + kp * T2_H * T2_C + st_r * 16 * T2_C + st_c * 16, sacc, T2_C,
                                    wmma::mem_row_major);
        }
        __syncthreads();
        {
            float sv[T2_CPT];
            float mt = -INFINITY;
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const int c = c0 + jj;
                const float v = spart[hh * T2_C + c] + spart[T2_H * T2_C + hh * T2_C + c];
                sv[jj] = s_cell[c] >= 0 ? v * scale : -INFINITY;
                mt = fmaxf(mt, sv[jj]);
            }
#pragma unroll
            for (int x = T2_TPH / 2; x > 0; x >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, x));
            const float mo = sm[hh], mn = fmaxf(mo, mt);
            float ps = 0.0f;
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const float p = sv[jj] > -INFINITY ? expf(sv[jj] - mn) : 0.0f;
                ps += p;
                sp16[hh * T2_CP + c0 + jj] = __float2half_rn(p);
            }
#pragma unroll
            for (int x = T2_TPH / 2; x > 0; x >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, x);
            __syncwarp();
            if (tid % T2_TPH == 0) {
                const float corr = mo > -INFINITY ? expf(mo - mn) : 0.0f;
                sl[hh] = sl[hh] * corr + ps;
                sm[hh] = mn;
                sc[hh] = corr;
            }
        }
        __syncthreads();
        // O = O * corr + P V: A = P's row (16 pr +) 8 rb + j + 4 hi, cells 4 st ..; B (.row) = the latent row 4 st + j,
        // dims cbase + 16 g + 8 cb + 4 hi ..
        {
            const float k0 = sc[pr * 16 + ra], k1 = sc[pr * 16 + ra + 2];
#pragma unroll
            for (int g = 0; g < 8; ++g)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[g][i] *= ((i >> 1) & 1) ? k1 : k0;
#pragma unroll
            for (int st = 0; st < T2_C / 4; ++st) {
                const uint2 a = *(const uint2*) (sp16 + (pr * 16 + 8 * rb + j + 4 * hi) * T2_CP + 4 * st);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const uint2 b = *(const uint2*) (srow + (4 * st + j) * T2_LD + cbase + 16 * g + 8 * cb + 4 * hi);
                    v7_mma884rr(o[g], a.x, a.y, b.x, b.y);
                }
            }
        }
    }
    __syncthreads();
    if constexpr (SPLIT) {   // the split's partial: the context as summed (unnormalised), then each head's max and sum
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const int hl = pr * 16 + ra + 2 * x;
            float* orow = part + ((size_t) blockIdx.x * n_head + h0 + hl) * (KV + 2) + cbase;
#pragma unroll
            for (int g = 0; g < 8; ++g)
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    if (((i >> 1) & 1) != x) continue;
                    orow[16 * g + 8 * cb + (i & 4) + (L & 2)] = o[g][i];
                    orow[16 * g + 8 * cb + (i & 4) + (L & 2) + 1] = o[g][i + 1];
                }
        }
        if (tid < T2_H) {
            float* ph = part + ((size_t) blockIdx.x * n_head + h0 + tid) * (KV + 2);
            ph[KV] = sm[tid];
            ph[KV + 1] = sl[tid];
        }
    } else {
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const int hl = pr * 16 + ra + 2 * x;
            const float Ls = sl[hl];
            const float inv = Ls > 0.0f ? 1.0f / Ls : 0.0f;
            float* orow = ctx + ((size_t) t * n_head + h0 + hl) * KV + cbase;
#pragma unroll
            for (int g = 0; g < 8; ++g)
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    if (((i >> 1) & 1) != x) continue;
                    *(float2*) (orow + 16 * g + 8 * cb + (i & 4) + (L & 2)) =
                        make_float2(o[g][i] * inv, o[g][i + 1] * inv);
                }
        }
    }
#endif
}

// mla_decode_v70's merge of its splits' partials: a block per (head, 128 columns), the splits' weights once into shared
// memory (exp(m_split - M)), then one coalesced pass over the splits' rows; ctx = sum w O / sum w l
__global__ void __launch_bounds__(128) mla_dec_combine_kernel(const float* __restrict__ part, int n_split, int n_head,
                                                              float* __restrict__ ctx) {
    constexpr int KV = 512;
    __shared__ float s_w[64];
    __shared__ float s_L;
    const int h = blockIdx.x, tid = threadIdx.x;
    const size_t st = (size_t) n_head * (KV + 2);
    const float* ph = part + (size_t) h * (KV + 2);
    if (tid < 32) {
        float M = -INFINITY;
        for (int b = tid; b < n_split; b += 32) M = fmaxf(M, ph[b * st + KV]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        float Lsum = 0.0f;
        for (int b = tid; b < n_split; b += 32) {
            const float mb = ph[b * st + KV];
            const float w = mb == -INFINITY ? 0.0f : expf(mb - M);
            s_w[b] = w;
            Lsum += w * ph[b * st + KV + 1];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) Lsum += __shfl_xor_sync(0xffffffffu, Lsum, o);
        if (tid == 0) s_L = Lsum;
    }
    __syncthreads();
    const float invL = s_L > 0.0f ? 1.0f / s_L : 0.0f;
    const int c = blockIdx.y * 128 + tid;
    float acc = 0.0f;
#pragma unroll 8
    for (int b = 0; b < n_split; ++b) acc += s_w[b] * ph[b * st + c];
    ctx[(size_t) KV * h + c] = acc * invL;
}

// The same tensor-core attention with the context O in the wmma accumulator registers (four 16-wide column tiles a
// warp) instead of shared memory: 58368 bytes a block, so Turing (64 KB) runs it - by @dummerjindabin (#10).  The
// per-chunk rescale multiplies the fragments' elements by their rows, which assumes the sm_75+ accumulator layout
// (lane l holds rows l/4 and l/4 + 8); Volta's differs (a V100 measured rel L2 0.8-7.9 against the F32 kernel), so
// mla_attn picks it only where the shared-memory kernel does not fit, or with MAYA_GLM_PREFILL_ATTN=tcreg.
constexpr size_t kTcRegSmem = (size_t) TC_HG * 512 * 2 + (size_t) TC_CH * 512 * 2 +
                              (size_t) 4 * TC_HG * TC_CH * 4 + (size_t) TC_HG * TC_CH * 2;
__global__ void __launch_bounds__(256) mla_attn_tc_reg_kernel(const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
                                                              const int* __restrict__ cells_all,
                                                              const int* __restrict__ n_sel_arr, int n_sel_max, int n_head,
                                                              float scale, float* __restrict__ ctx, bool q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // Pascal (sm_6x): no tensor cores - never picked there (it needs sm_75's fragment layout)
#else
    using namespace nvcuda;
    constexpr int KV = 512;
    extern __shared__ __align__(128) unsigned char tc_sm[];
    __half* sQ = (__half*) tc_sm;                        // TC_HG x KV
    __half* sL = sQ + TC_HG * KV;                        // TC_CH x KV
    float* sPart = (float*) (sL + TC_CH * KV);           // 4 x TC_HG x TC_CH: the scores' K quarters
    __half* sP = (__half*) (sPart + 4 * TC_HG * TC_CH);  // TC_HG x TC_CH: exp(s - m)
    __shared__ float s_m[TC_HG], s_l[TC_HG], s_sc[TC_HG];
    __shared__ int s_cell[TC_CH];
    const int t = blockIdx.x, h0 = blockIdx.y * TC_HG, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const float* qa = q_abs + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < TC_HG * KV; i += blockDim.x) sQ[i] = __float2half(qa[i]);
    // the context O: four 16-wide column tiles a warp, held in registers for the whole cell walk
    constexpr int TC_OT = KV / 16 / 8;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO[TC_OT];
#pragma unroll
    for (int j = 0; j < TC_OT; ++j) wmma::fill_fragment(accO[j], 0.0f);
    if (tid < TC_HG) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    // a chunk's latent rows travel through registers (32 rows x 64 uint4 = 8 a thread): the next chunk's loads are
    // issued before this chunk's arithmetic, so they arrive while it runs
    constexpr int PRE = TC_CH * (KV / 8) / 256;
    uint4 pre[PRE];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            const int cell = c0 + s < ns ? cl[c0 + s] : -1;
            pre[k] = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                     : q8 ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                          : ((const uint4*) (lat + (size_t) KV * cell))[c8];
        }
    };
    issue(0);
    for (int s0 = 0; s0 < ns; s0 += TC_CH) {
        __syncthreads();   // the previous chunk's product has read sL and sP
        if (tid < TC_CH) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            ((uint4*) (sL + s * KV))[c8] = pre[k];
        }
        if (s0 + TC_CH < ns) issue(s0 + TC_CH);
        __syncthreads();
        {
            const int n0 = (warp & 1) * 16, kq = (warp >> 1) * (KV / 4);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < KV / 4; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(a, sQ + kq + k, KV);
                wmma::load_matrix_sync(b, sL + (size_t) n0 * KV + kq + k, KV);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(sPart + (warp >> 1) * TC_HG * TC_CH + n0, acc, TC_CH, wmma::mem_row_major);
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * warp + hh;
            float v = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) v += sPart[q * TC_HG * TC_CH + h * TC_CH + lane];
            v = s_cell[lane] >= 0 ? v * scale : -INFINITY;
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, warp_max(v));
            const float e = (v == -INFINITY) ? 0.0f : expf(v - m_new);
            const float l = warp_sum(e);
            sP[h * TC_CH + lane] = __float2half(e);
            if (lane == 0) {
                const float sc = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                s_sc[h] = sc;
                s_l[h] = s_l[h] * sc + l;
                s_m[h] = m_new;
            }
        }
        __syncthreads();
        // rescale the register context by this chunk's factor: lane l holds rows (l>>2) and (l>>2)+8
        {
            const int grp = lane >> 2;
            const float lo = s_sc[grp], hi = s_sc[grp + 8];
#pragma unroll
            for (int j = 0; j < TC_OT; ++j) {
                float* x = accO[j].x;
                x[0] *= lo; x[1] *= lo; x[4] *= lo; x[5] *= lo;
                x[2] *= hi; x[3] *= hi; x[6] *= hi; x[7] *= hi;
            }
        }
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
            wmma::load_matrix_sync(a0, sP, TC_CH);
            wmma::load_matrix_sync(a1, sP + 16, TC_CH);
#pragma unroll
            for (int j = 0; j < TC_OT; ++j) {
                const int c0 = (warp * TC_OT + j) * 16;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b0, b1;
                wmma::load_matrix_sync(b0, sL + c0, KV);
                wmma::load_matrix_sync(b1, sL + 16 * KV + c0, KV);
                wmma::mma_sync(accO[j], a0, b0, accO[j]);
                wmma::mma_sync(accO[j], a1, b1, accO[j]);
            }
        }
    }
    float* o = ctx + ((size_t) t * n_head + h0) * KV;
#pragma unroll
    for (int j = 0; j < TC_OT; ++j) {
        const int c0 = (warp * TC_OT + j) * 16;
        wmma::store_matrix_sync(o + c0, accO[j], KV, wmma::mem_row_major);
    }
    __syncthreads();   // every warp's tiles must be in ctx before the row normalization reads them
    for (int i = tid; i < TC_HG * KV; i += blockDim.x) {
        const float L = s_l[i / KV];
        o[i] = L > 0.0f ? o[i] / L : 0.0f;
    }
#endif
}

// The same attention on Ampere and newer (sm_80+: mma.sync m16n8k16 and ldmatrix), FlashAttention-2 style: block =
// (token, 32 heads), 8 warps.  The 32 heads' queries and each tile of 32 selected latent rows sit in shared memory as
// FP16 (rows padded by 16 bytes: the ldmatrix row addresses then fall in distinct banks); S = Q . L^T and O += P . L
// run as mma.sync with F32 accumulators and O in registers (72 KB of shared memory a block); each gathered latent
// tile serves twice the heads of the kernel above.  The softmax is online per head row, its rescale applied to the O
// fragments (m16n8's C layout: a thread's rows are lane / 4 and lane / 4 + 8).  The absorbed queries are not bounded,
// so each head's row is scaled by a power of two to a largest magnitude near 2^14 (exact; undone on its scores) -
// FP16's mantissa then keeps the result within ~1e-3 of the F32 kernel (rel L2 1.1e-4 over a 7.8K-token prompt).
// RTX 3090, one GPU: prompts of 14.8K / 26.6K tokens 674 / 832 tok/s with the 91 KB kernel, 759 / 966 with this.
constexpr int MT_H = 32, MT_C = 32, MT_KV = 512, MT_LD = MT_KV + 8;   // heads, cells a tile, latent, padded row (fp16)

// ldmatrix needs sm_75 and this mma sm_80: below sm_80 (a build for Volta or Turing) the helpers compile to nothing -
// mla_attn picks this kernel only on Ampere and newer
__device__ __forceinline__ void mt_ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#else
    (void) p;
    r0 = r1 = r2 = r3 = 0u;
#endif
}
__device__ __forceinline__ void mt_ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
#else
    (void) p;
    r0 = r1 = 0u;
#endif
}
__device__ __forceinline__ void mt_ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
#else
    (void) p;
    r0 = r1 = 0u;
#endif
}
__device__ __forceinline__ void mt_mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

constexpr size_t kMtSmem = ((size_t) (MT_H + MT_C) * MT_LD + (size_t) MT_H * (MT_C + 8)) * sizeof(__half) +
                           (size_t) MT_H * MT_C * sizeof(float);
__global__ void __launch_bounds__(256) mla_attn_mma_kernel(const float* __restrict__ q_abs,
                                                           const uint16_t* __restrict__ lat,
                                                           const int* __restrict__ cells_all,
                                                           const int* __restrict__ n_sel_arr, int n_sel_max, int n_head,
                                                           float scale, float* __restrict__ ctx, bool q8) {
    extern __shared__ __align__(16) unsigned char mt_sm[];
    __half* sQ = (__half*) mt_sm;                 // MT_H x MT_LD
    __half* sL = sQ + MT_H * MT_LD;               // MT_C x MT_LD
    __half* sP = sL + MT_C * MT_LD;               // MT_H x (MT_C + 8)
    float* sS = (float*) (sP + MT_H * (MT_C + 8));              // MT_H x MT_C
    __shared__ float s_m[MT_H], s_l[MT_H], s_sc[MT_H], s_qs[MT_H];
    __shared__ int s_cell[MT_C];
    const int t = blockIdx.x, h0 = blockIdx.y * MT_H, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    // the 32 heads' queries -> FP16, each row scaled by 2^e to a largest magnitude in [2^13, 2^14) (warp w: rows 4w..)
    for (int rr = 0; rr < MT_H / 8; ++rr) {
        const int r = warp * (MT_H / 8) + rr;
        const float* qr = q_abs + ((size_t) t * n_head + h0 + r) * MT_KV;
        float mx = 0.f;
        for (int c = lane; c < MT_KV; c += 32) mx = fmaxf(mx, fabsf(qr[c]));
        mx = warp_max(mx);
        int ex = 0;
        if (mx > 0.f) {
            frexpf(mx, &ex);                       // mx in [2^(ex-1), 2^ex)
            ex = max(-60, min(60, 14 - ex));      // mx * 2^ex in [2^13, 2^14)
        }
        const float f = ldexpf(1.0f, ex);
        for (int c = 2 * lane; c < MT_KV; c += 64)
            *(__half2*) (sQ + r * MT_LD + c) = __floats2half2_rn(qr[c] * f, qr[c + 1] * f);
        if (lane == 0) s_qs[r] = ldexpf(1.0f, -ex);
    }
    if (tid < MT_H) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    // O fragments: warp w owns columns [64 w, 64 w + 64) - 8 n-tiles - of both m-tiles (rows 0-15, 16-31)
    float acc[2][8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;
    const int g = lane >> 2, q2 = (lane & 3) * 2;
    for (int s0 = 0; s0 < ns; s0 += MT_C) {
        __syncthreads();
        if (tid < MT_C) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        __syncthreads();
        for (int i = tid; i < MT_C * MT_KV / 8; i += blockDim.x) {
            const int r = i / (MT_KV / 8), c8 = i - r * (MT_KV / 8);
            const int cell = s_cell[r];
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (cell >= 0)
                v = q8 ? lat8_h8(lat8_rec(lat, MT_KV, cell), MT_KV, c8) : ((const uint4*) (lat + (size_t) MT_KV * cell))[c8];
            *(uint4*) (sL + r * MT_LD + 8 * c8) = v;
        }
        __syncthreads();
        // S = Q . L^T: warp w -> m-tile w / 4 (16 heads), n-tile w % 4 (8 cells); 32 k-steps of 16
        {
            const int mt = warp >> 2, nt = warp & 3;
            float sacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
            for (int ks = 0; ks < MT_KV / 16; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                mt_ldsm_x4(a0, a1, a2, a3, sQ + (mt * 16 + (lane & 15)) * MT_LD + ks * 16 + (lane >> 4) * 8);
                mt_ldsm_x2(b0, b1, sL + (nt * 8 + (lane & 7)) * MT_LD + ks * 16 + ((lane >> 3) & 1) * 8);
                mt_mma(sacc, a0, a1, a2, a3, b0, b1);
            }
            const int r0 = mt * 16 + g, c0 = nt * 8 + q2;
            const float fa = scale * s_qs[r0], fb = scale * s_qs[r0 + 8];
            sS[r0 * MT_C + c0] = sacc[0] * fa;
            sS[r0 * MT_C + c0 + 1] = sacc[1] * fa;
            sS[(r0 + 8) * MT_C + c0] = sacc[2] * fb;
            sS[(r0 + 8) * MT_C + c0 + 1] = sacc[3] * fb;
        }
        __syncthreads();
        // the online softmax: 8 threads a head row, 4 cells each
        {
            const int r = tid >> 3, j0 = (tid & 7) * 4;
            float v[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = s_cell[j0 + j] >= 0 ? sS[r * MT_C + j0 + j] : -INFINITY;
                mx = fmaxf(mx, v[j]);
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = s_m[r], m_new = fmaxf(m_old, mx);
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = v[j] == -INFINITY ? 0.f : __expf(v[j] - m_new);
                sum += e;
                sP[r * (MT_C + 8) + j0 + j] = __float2half(e);
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if ((tid & 7) == 0) {
                const float sc = m_old == -INFINITY ? 0.f : __expf(m_old - m_new);
                s_sc[r] = sc;
                s_l[r] = s_l[r] * sc + sum;
                s_m[r] = m_new;
            }
        }
        __syncthreads();
        // O = O * scale(row) + P . L: warp w's 8 n-tiles of both m-tiles, 2 k-steps of 16 cells
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float sa = s_sc[mt * 16 + g], sb = s_sc[mt * 16 + g + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[mt][nt][0] *= sa;
                acc[mt][nt][1] *= sa;
                acc[mt][nt][2] *= sb;
                acc[mt][nt][3] *= sb;
            }
        }
#pragma unroll
        for (int ks = 0; ks < MT_C / 16; ++ks) {
            uint32_t pa[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                mt_ldsm_x4(pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3],
                           sP + (mt * 16 + (lane & 15)) * (MT_C + 8) + ks * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t b0, b1;
                mt_ldsm_x2_t(b0, b1, sL + (ks * 16 + (lane & 15)) * MT_LD + warp * 64 + nt * 8);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) mt_mma(acc[mt][nt], pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], b0, b1);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int ra = mt * 16 + g, rb = ra + 8;
        const float ia = s_l[ra] > 0.f ? 1.f / s_l[ra] : 0.f, ib = s_l[rb] > 0.f ? 1.f / s_l[rb] : 0.f;
        float* oa = ctx + ((size_t) t * n_head + h0 + ra) * MT_KV;
        float* ob = ctx + ((size_t) t * n_head + h0 + rb) * MT_KV;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c = warp * 64 + nt * 8 + q2;
            *(float2*) (oa + c) = make_float2(acc[mt][nt][0] * ia, acc[mt][nt][1] * ia);
            *(float2*) (ob + c) = make_float2(acc[mt][nt][2] * ib, acc[mt][nt][3] * ib);
        }
    }
}
#endif

#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
// mla_attn_tc_kernel on RDNA3 WMMA (rocWMMA).  RDNA allows 64 KiB of LDS a workgroup, the CUDA kernel takes 91,
// so Q (FP16, from the q_abs product) stays in registers - each warp holds its 64-wide K slice of the 16 heads as four
// A fragments - and the cells go in chunks of 16: O 32 KiB (F32) + L 16 KiB + score partials 8 KiB + P 0.5 KiB.
// Same arithmetic as the CUDA kernel: FP16 operands, F32 accumulation, the online softmax in F32.
constexpr int HW_HG = 16, HW_CH = 16;
constexpr size_t kHwSmem = (size_t) HW_HG * 512 * 4 + (size_t) HW_CH * 512 * 2 + (size_t) 8 * HW_HG * HW_CH * 4 +
                           (size_t) HW_HG * HW_CH * 2;
__global__ void __launch_bounds__(256) mla_attn_wmma_kernel(const _Float16* __restrict__ q16,
                                                            const uint16_t* __restrict__ lat,
                                                            const int* __restrict__ cells_all,
                                                            const int* __restrict__ n_sel_arr, int n_sel_max,
                                                            int n_head, float scale, float* __restrict__ ctx, bool q8) {
#if !STRATA_ROCWMMA
    #if defined(STRATA_USE_MUSA)
        __trap();   // (MUSA cannot select the abort call that __builtin_trap lowers to)
    #else
    __builtin_trap();   // (a device pass without rocWMMA: never launched there)
    #endif
#else
    namespace wm = rocwmma;
    constexpr int KV = 512;
    extern __shared__ __align__(128) unsigned char hw_sm[];
    float* sO = (float*) hw_sm;                              // HW_HG x KV, F32
    _Float16* sL = (_Float16*) (sO + HW_HG * KV);            // HW_CH x KV
    float* sPart = (float*) (sL + HW_CH * KV);               // 8 x HW_HG x HW_CH: the scores' K eighths
    _Float16* sP = (_Float16*) (sPart + 8 * HW_HG * HW_CH);  // HW_HG x HW_CH: exp(s - m)
    __shared__ float s_m[HW_HG], s_l[HW_HG], s_sc[HW_HG];
    __shared__ int s_cell[HW_CH];
    const int t = blockIdx.x, h0 = blockIdx.y * HW_HG, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const _Float16* qa = q16 + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < HW_HG * KV; i += blockDim.x) sO[i] = 0.0f;
    if (tid < HW_HG) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    wm::fragment<wm::matrix_a, 16, 16, 16, _Float16, wm::row_major> qf[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) wm::load_matrix_sync(qf[k], qa + warp * 64 + k * 16, KV);
    constexpr int PRE = HW_CH * (KV / 8) / 256;
    uint4 pre[PRE];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            const int cell = c0 + s < ns ? cl[c0 + s] : -1;
            pre[k] = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                     : q8 ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                          : ((const uint4*) (lat + (size_t) KV * cell))[c8];
        }
    };
    issue(0);
    for (int s0 = 0; s0 < ns; s0 += HW_CH) {
        __syncthreads();   // the previous chunk's product has read sL and sP
        if (tid < HW_CH) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            ((uint4*) (sL + s * KV))[c8] = pre[k];
        }
        if (s0 + HW_CH < ns) issue(s0 + HW_CH);
        __syncthreads();
        {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                wm::fragment<wm::matrix_b, 16, 16, 16, _Float16, wm::col_major> b;
                wm::load_matrix_sync(b, sL + warp * 64 + k * 16, KV);
                wm::mma_sync(acc, qf[k], b, acc);
            }
            wm::store_matrix_sync(sPart + warp * HW_HG * HW_CH, acc, HW_CH, wm::mem_row_major);
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * warp + hh;
            float v = -INFINITY;
            if (lane < HW_CH) {
                float a = 0.0f;
#pragma unroll
                for (int q = 0; q < 8; ++q) a += sPart[q * HW_HG * HW_CH + h * HW_CH + lane];
                v = s_cell[lane] >= 0 ? a * scale : -INFINITY;
            }
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, warp_max(v));
            const float e = (v == -INFINITY) ? 0.0f : expf(v - m_new);
            const float l = warp_sum(e);
            if (lane < HW_CH) sP[h * HW_CH + lane] = (_Float16) e;
            if (lane == 0) {
                const float sc = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                s_sc[h] = sc;
                s_l[h] = s_l[h] * sc + l;
                s_m[h] = m_new;
            }
        }
        __syncthreads();
        for (int i = tid; i < HW_HG * KV; i += blockDim.x) sO[i] *= s_sc[i / KV];
        __syncthreads();
        {
            wm::fragment<wm::matrix_a, 16, 16, 16, _Float16, wm::row_major> a;
            wm::load_matrix_sync(a, sP, HW_CH);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = (warp * 4 + j) * 16;
                wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
                wm::fragment<wm::matrix_b, 16, 16, 16, _Float16, wm::row_major> b;
                wm::load_matrix_sync(acc, sO + c0, KV, wm::mem_row_major);
                wm::load_matrix_sync(b, sL + c0, KV);
                wm::mma_sync(acc, a, b, acc);
                wm::store_matrix_sync(sO + c0, acc, KV, wm::mem_row_major);
            }
        }
    }
    __syncthreads();
    float* o = ctx + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < HW_HG * KV; i += blockDim.x) {
        const float L = s_l[i / KV];
        o[i] = L > 0.0f ? sO[i] / L : 0.0f;
    }
#endif
}

using mla2_h16 = _Float16 __attribute__((ext_vector_type(16)));
using mla2_f8 = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ mla2_f8 mla2_wmma(mla2_h16 a, mla2_h16 b, mla2_f8 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__gfx1200__) || defined(__gfx1201__)
    using h8 = _Float16 __attribute__((ext_vector_type(8)));
    const int k0 = (threadIdx.x & 31) / 16 * 8;
    h8 aa, bb;
#pragma unroll
    for (int i = 0; i < 8; ++i) { aa[i] = a[k0 + i]; bb[i] = b[k0 + i]; }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aa, bb, c);
#else
    #if defined(STRATA_USE_MUSA)
        __trap();   // (MUSA cannot select the abort call that __builtin_trap lowers to)
    #else
    __builtin_trap();
    #endif
    return c;
#endif
}
__device__ __forceinline__ int mla2_wmma_row(int i, int hi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}

// One token, 16 heads, 16 selected cells per step. Eight waves split QK's
// 512 columns and own 64 output columns apiece. The FP32 query and softmax
// probability are each split into FP16 high + residual: both products go
// through WMMA with FP32 accumulation, retaining substantially more precision
// than a single FP16 attention product. FP16 latents are loaded directly;
// INT8 records are expanded to the same FP16 tile, shared by QK and PV.
__global__ void __launch_bounds__(256) mla_attn_wmma2_kernel(
        const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
        const int* __restrict__ cells_all, const int* __restrict__ n_sel_arr,
        int n_sel_max, int n_head, float scale, float* __restrict__ ctx, bool q8) {
    __shared__ __align__(16) _Float16 sl[16][512];
    __shared__ __align__(16) _Float16 ph[16][16], pl[16][16];
    __shared__ float scores[8][16][16], qi[8][16];
    __shared__ float sm[16], denom[16], rescale[16];
    __shared__ int cells[16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int t = blockIdx.x, h0 = blockIdx.y * 16, ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t)t * n_sel_max;
    const float* qr = q_abs + ((size_t)t * n_head + h0 + l16) * 512 + wave * 64;
    float mx = 0;
#pragma unroll
    for (int k = 0; k < 64; ++k) mx = fmaxf(mx, fabsf(qr[k]));
    int ex = 0;
    if (mx > 0) { frexpf(mx, &ex); ex = max(-60, min(60, 14 - ex)); }
    const float f = ldexpf(1.0f, ex);
    if (hi == 0) qi[wave][l16] = ldexpf(1.0f, -ex);
    mla2_h16 qh[4], ql[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = qr[16 * k + j] * f;
            qh[k][j] = (_Float16)v;
            ql[k][j] = (_Float16)(v - (float)qh[k][j]);
        }
    mla2_f8 acc[4] = {};
    if (tid < 16) { sm[tid] = -INFINITY; denom[tid] = 0; }
    for (int s0 = 0; s0 < ns; s0 += 16) {
        __syncthreads();
        if (tid < 16) cells[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        __syncthreads();
        for (int i = tid; i < 16 * 512 / 8; i += 256) {
            const int r = i / 64, col = (i % 64) * 8, cell = cells[r];
            *(uint4*)(&sl[r][col]) = cell < 0 ? make_uint4(0, 0, 0, 0)
                : q8 ? lat8_h8(lat8_rec(lat, 512, cell), 512, col / 8)
                     : *(const uint4*)(lat + (size_t)cell * 512 + col);
        }
        __syncthreads();
        mla2_f8 dot = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const mla2_h16 b = *(const mla2_h16*)(&sl[l16][wave * 64 + 16 * k]);
            dot = mla2_wmma(qh[k], b, dot);
            dot = mla2_wmma(ql[k], b, dot);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = mla2_wmma_row(i, hi);
            scores[wave][row][l16] = dot[i] * qi[wave][row];
        }
        __syncthreads();
        const int r = tid >> 4, col = tid & 15;
        float v = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += scores[w][r][col];
        v = cells[col] < 0 ? -INFINITY : v * scale;
        float m = v;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float old_m = sm[r], new_m = fmaxf(old_m, m);
        const float p = v == -INFINITY ? 0 : expf(v - new_m);
        float sum = p;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        ph[r][col] = (_Float16)p;
        pl[r][col] = (_Float16)(p - (float)ph[r][col]);
        if (col == 0) {
            const float sc = old_m == -INFINITY ? 0 : expf(old_m - new_m);
            rescale[r] = sc; denom[r] = denom[r] * sc + sum; sm[r] = new_m;
        }
        __syncthreads();
        const mla2_h16 a_hi = *(const mla2_h16*)ph[l16], a_lo = *(const mla2_h16*)pl[l16];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[nt][i] *= rescale[mla2_wmma_row(i, hi)];
            mla2_h16 b;
#pragma unroll
            for (int k = 0; k < 16; ++k) b[k] = sl[k][wave * 64 + nt * 16 + l16];
            acc[nt] = mla2_wmma(a_hi, b, acc[nt]);
            acc[nt] = mla2_wmma(a_lo, b, acc[nt]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // Keep all matrix lanes live before the output mask/normalization.
#if defined(STRATA_USE_MUSA)
            (void) acc[nt][i];   // (no vector constraint here: the value stays live either way)
#else
            asm volatile("" :: "v"(acc[nt][i]));
#endif
            const int r = mla2_wmma_row(i, hi);
            const float inv = denom[r] > 0 ? 1 / denom[r] : 0;
            ctx[((size_t)t * n_head + h0 + r) * 512 + wave * 64 + nt * 16 + l16] = acc[nt][i] * inv;
        }
}

// Per device, the wave32 WMMA path: 0 not probed yet, 1 gfx12, 2 other gfx11 (gfx1100/1101/1102/1150),
// 4 gfx1151 (Strix Halo), 3 anything else (unsupported).
// Default wmma2 on gfx12 and gfx1151; other gfx11 stay on f16q.
int mla_wmma2_arch() {
    static std::atomic<int> cache[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 3;
    int c = cache[dev].load(std::memory_order_relaxed);
    if (!c) {
        cudaDeviceProp prop{};
        c = 3;
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            const char* arch = prop.gcnArchName;
            if (std::strncmp(arch, "gfx1200", 7) == 0 || std::strncmp(arch, "gfx1201", 7) == 0)
                c = 1;
            else if (std::strncmp(arch, "gfx1151", 7) == 0)
                c = 4;
            else if (std::strncmp(arch, "gfx1100", 7) == 0 || std::strncmp(arch, "gfx1101", 7) == 0 ||
                     std::strncmp(arch, "gfx1102", 7) == 0 || std::strncmp(arch, "gfx1150", 7) == 0)
                c = 2;
        }
        cache[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}
#endif

// ---------------------------------------------------------------- the NextN block's caches over a prompt
// NV values a thread: 16 (n_embd <= 4096, glm5-next) or 32 (up to kMaxEmbd 8192); the same sums for n_embd <= 4096
// h[t] = rms(mean_s R[t][s]) * w (the final hidden state the draft block reads; head_prep's arithmetic)
template<int NV>
__global__ void __launch_bounds__(256) head_rows_kernel(const float* __restrict__ R, const float* __restrict__ w,
                                                        float eps, int E, float* __restrict__ h) {
    __shared__ float sred[32];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* Rt = R + (size_t) t * 4 * E;
    float v[NV];
    float ss = 0.0f;
    const int per = E / (int) blockDim.x;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        float acc = 0.0f;
        for (int s = 0; s < 4; ++s) acc += Rt[e + (size_t) E * s];
        acc = acc / 4.0f;
        v[i] = acc;
        ss += acc * acc;
    }
    ss = block_sum(ss, sred);
    const float inv = rsqrtf(ss / (float) E + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        h[(size_t) t * E + e] = v[i] * inv * w[e];
    }
}
// out16[t] = [rms(emb[t]) * enorm, rms(h[t]) * hnorm] (FP16, 2E per row)
template<int NV>
__global__ void __launch_bounds__(256) mtp_in_rows_kernel(const float* __restrict__ emb, const float* __restrict__ h,
                                                          const float* __restrict__ enorm,
                                                          const float* __restrict__ hnorm, float eps, int E,
                                                          __half* __restrict__ out) {
    __shared__ float sred[32];
    const int t = blockIdx.x, tid = threadIdx.x;
    float a[NV], b[NV];
    float sa = 0.0f, sb = 0.0f;
    const int per = E / (int) blockDim.x;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        a[i] = emb[(size_t) t * E + e];
        b[i] = h[(size_t) t * E + e];
        sa += a[i] * a[i];
        sb += b[i] * b[i];
    }
    sa = block_sum(sa, sred);
    sb = block_sum(sb, sred);
    const float ia = rsqrtf(sa / (float) E + eps), ib = rsqrtf(sb / (float) E + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        out[(size_t) t * 2 * E + e] = __float2half(a[i] * ia * enorm[e]);
        out[(size_t) t * 2 * E + E + e] = __float2half(b[i] * ib * hnorm[e]);
    }
}
// x[t] = rms(in[t]) * w, F32 and FP16
template<int NV>
__global__ void __launch_bounds__(256) rms_rows_kernel(const float* __restrict__ in, const float* __restrict__ w, float eps,
                                                       int E, float* __restrict__ x, __half* __restrict__ x16) {
    __shared__ float sred[32];
    const int t = blockIdx.x, tid = threadIdx.x;
    float v[NV];
    float ss = 0.0f;
    const int per = E / (int) blockDim.x;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        v[i] = in[(size_t) t * E + e];
        ss += v[i] * v[i];
    }
    ss = block_sum(ss, sred);
    const float inv = rsqrtf(ss / (float) E + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        const float xv = v[i] * inv * w[e];
        x[(size_t) t * E + e] = xv;
        x16[(size_t) t * E + e] = __float2half(xv);
    }
}

// ---------------------------------------------------------------- the routed experts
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

__global__ void __launch_bounds__(256) route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                    int E, int k, float w_scale, int norm_w, int* __restrict__ ids,
                                                    float* __restrict__ w) {
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ float s_p[512], s_sel[512];
    __shared__ int s_ids[8];
    __shared__ float s_bv[32];
    __shared__ int s_bi[32];
    __shared__ int bad;
    if (tid == 0) bad = 0;
    __syncthreads();
    for (int e = tid; e < E; e += blockDim.x) {
        const float p = 1.0f / (1.0f + expf(-logits[(size_t) t * E + e]));
        s_p[e] = p;
        s_sel[e] = bias ? p + bias[e] : p;
        if (!isfinite(logits[(size_t) t * E + e]) || !isfinite(s_sel[e])) atomicExch(&bad, 1);
    }
    __syncthreads();
    topk_argmax(s_sel, E, k, s_ids, s_bv, s_bi);
    if (tid == 0) {
        for (int i = 0; i < k; ++i) bad |= s_ids[i] < 0 || s_ids[i] >= E;
        if (bad) {
            // Invalid rows contribute no counts. The host rejects them before planning/scattering.
            for (int i = 0; i < k; ++i) {
                ids[(size_t) t * k + i] = -1;
                w[(size_t) t * k + i] = 0.0f;
            }
            return;
        }
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += (double) s_p[s_ids[i]];
        const float inv = (float) (norm_w ? 1.0 / fmax(sum, 6.103515625e-5) : 1.0);
        for (int i = 0; i < k; ++i) {
            ids[(size_t) t * k + i] = s_ids[i];
            w[(size_t) t * k + i] = (float) ((double) s_p[s_ids[i]] * inv * w_scale);
        }
    }
}

#ifdef STRATA_USE_MUSA
// Wave 14: 1-warp/token route (T/8 x 256, bias in smem, 0 intra-warp sync, 1.95x).
__global__ void __launch_bounds__(256)
route_warp_musa_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                       int T, int E, int k, float w_scale, int norm_w,
                       int* __restrict__ ids, float* __restrict__ w) {
    __shared__ float s_bias[288];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int e = tid; e < E; e += 256) s_bias[e] = bias ? bias[e] : 0.0f;
    __syncthreads();
    const int t = (int) blockIdx.x * 8 + warp;
    if (t >= T) return;
    const float* lg = logits + (size_t) t * E;
    float p[9], sel[9];
    int bad = 0;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        const int e = lane + 32 * j;
        if (e < E) {
            const float x = lg[e];
            const float pv = 1.0f / (1.0f + expf(-x));
            const float sv = bias ? pv + s_bias[e] : pv;
            p[j] = pv; sel[j] = sv;
            if (!isfinite(x) || !isfinite(sv)) bad = 1;
        } else { p[j] = 0.0f; sel[j] = -INFINITY; }
    }
    bad = __any_sync(0xffffffffu, bad != 0);
    if (bad) {
        if (lane < k) { ids[(size_t) t * k + lane] = -1; w[(size_t) t * k + lane] = 0.0f; }
        return;
    }
    int top_i[8]; float top_p[8];
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY, bp = 0.0f; int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int e = lane + 32 * j;
            if (sel[j] > bv || (sel[j] == bv && e < bi)) { bv = sel[j]; bi = e; bp = p[j]; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const float op = __shfl_xor_sync(0xffffffffu, bp, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        top_i[r] = bi; top_p[r] = bp;
        if (bi < 0 || bi >= E) bad = 1;
#pragma unroll
        for (int j = 0; j < 9; ++j) if (lane + 32 * j == bi) sel[j] = -INFINITY;
    }
    if (bad) {
        if (lane < k) { ids[(size_t) t * k + lane] = -1; w[(size_t) t * k + lane] = 0.0f; }
        return;
    }
    if (lane < k) {
        double sum = 0.0;
        for (int r = 0; r < k; ++r) sum += (double) top_p[r];
        const float inv = (float) (norm_w ? 1.0 / fmax(sum, 6.103515625e-5) : 1.0);
        ids[(size_t) t * k + lane] = top_i[lane];
        w[(size_t) t * k + lane] = (float) ((double) top_p[lane] * inv * w_scale);
    }
}

// Wave 14: 100% deterministic int4 vectorized expert_count (4x fewer loop iters, 2.46x, bit-exact).
__global__ void __launch_bounds__(256)
expert_count_vec4_musa_kernel(const int* __restrict__ ids, int n, int* __restrict__ counts,
                              int* __restrict__ rank) {
    const int e = (int) blockIdx.x, tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ int s_wc[8];
    const int n4 = n >> 2;
    const int4* ids4 = (const int4*) ids;
    int base = 0;
    for (int c0 = 0; c0 < n4; c0 += 256) {
        const int i4 = c0 + tid;
        int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        if (i4 < n4) {
            const int4 v = ids4[i4];
            m0 = (v.x == e); m1 = (v.y == e); m2 = (v.z == e); m3 = (v.w == e);
        }
        const int mc = m0 + m1 + m2 + m3;
        int scan = mc;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, scan, o);
            if (lane >= o) scan += x;
        }
        if (lane == 31) s_wc[warp] = scan;
        __syncthreads();
        int woff = base;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) woff += s_wc[w2];
        int p = woff + scan - mc;
        if (m0) rank[i4 * 4 + 0] = p++;
        if (m1) rank[i4 * 4 + 1] = p++;
        if (m2) rank[i4 * 4 + 2] = p++;
        if (m3) rank[i4 * 4 + 3] = p++;
        int tot = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) tot += s_wc[w2];
        base += tot;
        __syncthreads();
    }
    if (tid == 0) counts[e] = base;
}
#endif

__global__ void __launch_bounds__(256) expert_count_kernel(const int* __restrict__ ids, int n, int* __restrict__ counts,
                                                           int* __restrict__ rank) {
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ int s_wc[8];
    int base = 0;
    for (int c0 = 0; c0 < n; c0 += 256) {
        const int i = c0 + tid;
        const bool m = i < n && ids[i] == e;
        const unsigned ballot = __ballot_sync(0xffffffffu, m);
        if (lane == 0) s_wc[warp] = __popc(ballot);
        __syncthreads();
        int off = base;
        for (int w2 = 0; w2 < warp; ++w2) off += s_wc[w2];
        if (m) rank[i] = off + __popc(ballot & ((1u << lane) - 1u));
        int tot = 0;
        for (int w2 = 0; w2 < 8; ++w2) tot += s_wc[w2];
        base += tot;
        __syncthreads();
    }
    if (tid == 0) counts[e] = base;
}

__global__ void expert_scatter_kernel(const int* __restrict__ ids, const int* __restrict__ rank,
                                      const int* __restrict__ base, int n, int k, int* __restrict__ row_tok,
                                      int* __restrict__ pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = base[ids[i]] + rank[i];
    row_tok[row] = i / k;
    pos[i] = row;
}

// (h may be gu: each thread reads its gate and up values before it writes the one place they came from)
__global__ void swiglu_rows_kernel(const float* gu, float* h, int rows, int n_ff, int ld_h, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) rows * n_ff) return;
    const int64_t r = i / n_ff;
    const int c = (int) (i - r * n_ff);
    const float* row = gu + r * 2 * n_ff;
    const float g = fminf(row[c], limit);
    const float u = fminf(fmaxf(row[n_ff + c], -limit), limit);
    h[r * ld_h + c] = (g / (1.0f + expf(-g))) * u;
}

// the same rows, FP16 out with its own stride (the Volta grouped-WMMA down product reads its activations as FP16)
__global__ void swiglu_rows_h16_kernel(const float* gu, uint16_t* h, int rows, int n_ff, int ld_h, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) rows * n_ff) return;
    const int64_t r = i / n_ff;
    const int c = (int) (i - r * n_ff);
    const float* row = gu + r * 2 * n_ff;
    const float g = fminf(row[c], limit);
    const float u = fminf(fmaxf(row[n_ff + c], -limit), limit);
    h[r * ld_h + c] = __half_as_ushort(__float2half_rn((g / (1.0f + expf(-g))) * u));
}

__global__ void swiglu_f16_kernel(const float* __restrict__ gate, const float* __restrict__ up, __half* __restrict__ h,
                                  int64_t n, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = fminf(gate[i], limit);
    const float u = fminf(fmaxf(up[i], -limit), limit);
    h[i] = __float2half((g / (1.0f + expf(-g))) * u);
}
#ifdef STRATA_USE_MUSA
__global__ void swiglu_f16_vec4_kernel(const float4* __restrict__ gate, const float4* __restrict__ up, uint2* __restrict__ h,
                                       int64_t n4, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 gv = gate[i], uv = up[i];
    auto op = [&](float g, float u) -> float {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
        return (g / (1.0f + __expf(-g))) * u;
    };
    __half2 h0 = __floats2half2_rn(op(gv.x, uv.x), op(gv.y, uv.y));
    __half2 h1 = __floats2half2_rn(op(gv.z, uv.z), op(gv.w, uv.w));
    h[i] = make_uint2(*(const uint32_t*) &h0, *(const uint32_t*) &h1);
}
#endif

// ffn[t] += sum over t's routes j whose sorted row is in [lo, hi) of w[j] * out[row - base] (in route order)
__global__ void moe_combine_add_kernel(const float* __restrict__ out, int base, int lo, int hi,
                                       const int* __restrict__ pos, const float* __restrict__ w, int k, int E,
                                       float* __restrict__ ffn) {
    const int t = blockIdx.x;
    __shared__ int s_pos[8];
    __shared__ float s_w[8];
    __shared__ int s_n;
    if (threadIdx.x == 0) {
        int n = 0;
        for (int j = 0; j < k; ++j) {
            const int p = pos[t * k + j];
            if (p >= lo && p < hi) {
                s_pos[n] = p - base;
                s_w[n] = w[t * k + j];
                ++n;
            }
        }
        s_n = n;
    }
    __syncthreads();
    const int n = s_n;
    if (n == 0) return;
#ifdef STRATA_USE_MUSA
    if ((E & 3) == 0 && (((uintptr_t) out) & 15u) == 0 && (((uintptr_t) ffn) & 15u) == 0) {
        const int E4 = E >> 2;
        const float4* o4 = (const float4*) out;
        float4* f4 = (float4*) (ffn + (size_t) t * E);
        for (int e4 = threadIdx.x; e4 < E4; e4 += blockDim.x) {
            float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int j = 0; j < n; ++j) {
                const float wj = s_w[j];
                const float4 v = o4[(size_t) s_pos[j] * E4 + e4];
                m.x += wj * v.x; m.y += wj * v.y; m.z += wj * v.z; m.w += wj * v.w;
            }
            float4 cur = f4[e4];
            cur.x += m.x; cur.y += m.y; cur.z += m.z; cur.w += m.w;
            f4[e4] = cur;
        }
        return;
    }
#endif
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float m = 0.0f;
        for (int j = 0; j < n; ++j) m += s_w[j] * out[(size_t) s_pos[j] * E + e];
        ffn[(size_t) t * E + e] += m;
    }
}

__global__ void moe_combine_kernel(const float* __restrict__ out, const int* __restrict__ pos, const float* __restrict__ w,
                                   const float* __restrict__ sh, int k, int E, float* __restrict__ ffn) {
    const int t = blockIdx.x;
    __shared__ int s_pos[8];
    __shared__ float s_w[8];
    if (threadIdx.x < k) {
        s_pos[threadIdx.x] = pos[t * k + threadIdx.x];
        s_w[threadIdx.x] = w[t * k + threadIdx.x];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float m = 0.0f;
        for (int j = 0; j < k; ++j) m += s_w[j] * out[(size_t) s_pos[j] * E + e];
        ffn[(size_t) t * E + e] = m + (sh ? sh[(size_t) t * E + e] : 0.0f);
    }
}

}  // namespace

int launch_errors() { return g_errors.load(std::memory_order_relaxed); }

void bf16_to_f32(const uint16_t* src, float* dst, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<nblk(n), 256, 0, s>>>(src, dst, n);
    check("bf16_to_f32");
}

void bf16_to_f16(const uint16_t* src, void* dst, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
#ifdef STRATA_USE_MUSA
    if ((n & 7) == 0 && (((uintptr_t) src) & 15u) == 0 && (((uintptr_t) dst) & 15u) == 0) {
        bf16_to_f16_vec8_kernel<<<nblk(n >> 3), 256, 0, s>>>((const uint4*) src, (uint4*) dst, n >> 3);
        check("bf16_to_f16");
        return;
    }
#endif
    bf16_to_f16_kernel<<<nblk(n), 256, 0, s>>>(src, (__half*) dst, n);
    check("bf16_to_f16");
}

void f32_to_f16(const float* src, void* dst, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
#ifdef STRATA_USE_MUSA
    if ((n & 3) == 0 && (((uintptr_t) src) & 15u) == 0 && (((uintptr_t) dst) & 7u) == 0) {
        f32_to_f16_vec4_kernel<<<nblk(n >> 2), 256, 0, s>>>((const float4*) src, (uint2*) dst, n >> 2);
        check("f32_to_f16");
        return;
    }
#endif
    f32_to_f16_kernel<<<nblk(n), 256, 0, s>>>(src, (__half*) dst, n);
    check("f32_to_f16");
}

void embed_rows(const float* emb, float* R, int T, int n_embd, cudaStream_t s) {
    if (T <= 0) return;
    embed_rows_kernel<<<nblk((int64_t) T * 4 * n_embd), 256, 0, s>>>(emb, R, T, n_embd);
    check("embed_rows");
}

#ifdef STRATA_USE_MUSA
__global__ void __launch_bounds__(256)
hc_update_fast_musa_kernel(const float* __restrict__ block_out, float* __restrict__ R,
                           const float* __restrict__ post, const float* __restrict__ comb,
                           float* __restrict__ ss) {
    constexpr int E = 4096, E4 = 1024;
    const int t = (int) blockIdx.x, tid = (int) threadIdx.x;
    float4* R4 = (float4*) (R + (size_t) t * 4 * E);
    __shared__ float sp[4], sc[16], sred[8];
    if (tid < 4) sp[tid] = post[t * 4 + tid];
    if (tid < 16) sc[tid] = comb[t * 16 + tid];
    __syncthreads();
    const float p0 = sp[0], p1 = sp[1], p2 = sp[2], p3 = sp[3];
    const float c0 = sc[0], c1 = sc[1], c2 = sc[2], c3 = sc[3];
    const float c4 = sc[4], c5 = sc[5], c6 = sc[6], c7 = sc[7];
    const float c8 = sc[8], c9 = sc[9], c10 = sc[10], c11 = sc[11];
    const float c12 = sc[12], c13 = sc[13], c14 = sc[14], c15 = sc[15];
    const float4* B4 = (const float4*) (block_out + (size_t) t * E);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const float4 r0 = R4[idx], r1 = R4[E4 + idx], r2 = R4[2 * E4 + idx], r3 = R4[3 * E4 + idx];
        const float4 b = B4[idx];
        const float4 n0 = make_float4(b.x * p0 + c0 * r0.x + c1 * r1.x + c2 * r2.x + c3 * r3.x,
                                      b.y * p0 + c0 * r0.y + c1 * r1.y + c2 * r2.y + c3 * r3.y,
                                      b.z * p0 + c0 * r0.z + c1 * r1.z + c2 * r2.z + c3 * r3.z,
                                      b.w * p0 + c0 * r0.w + c1 * r1.w + c2 * r2.w + c3 * r3.w);
        const float4 n1 = make_float4(b.x * p1 + c4 * r0.x + c5 * r1.x + c6 * r2.x + c7 * r3.x,
                                      b.y * p1 + c4 * r0.y + c5 * r1.y + c6 * r2.y + c7 * r3.y,
                                      b.z * p1 + c4 * r0.z + c5 * r1.z + c6 * r2.z + c7 * r3.z,
                                      b.w * p1 + c4 * r0.w + c5 * r1.w + c6 * r2.w + c7 * r3.w);
        const float4 n2 = make_float4(b.x * p2 + c8 * r0.x + c9 * r1.x + c10 * r2.x + c11 * r3.x,
                                      b.y * p2 + c8 * r0.y + c9 * r1.y + c10 * r2.y + c11 * r3.y,
                                      b.z * p2 + c8 * r0.z + c9 * r1.z + c10 * r2.z + c11 * r3.z,
                                      b.w * p2 + c8 * r0.w + c9 * r1.w + c10 * r2.w + c11 * r3.w);
        const float4 n3 = make_float4(b.x * p3 + c12 * r0.x + c13 * r1.x + c14 * r2.x + c15 * r3.x,
                                      b.y * p3 + c12 * r0.y + c13 * r1.y + c14 * r2.y + c15 * r3.y,
                                      b.z * p3 + c12 * r0.z + c13 * r1.z + c14 * r2.z + c15 * r3.z,
                                      b.w * p3 + c12 * r0.w + c13 * r1.w + c14 * r2.w + c15 * r3.w);
        R4[idx] = n0;
        R4[E4 + idx] = n1;
        R4[2 * E4 + idx] = n2;
        R4[3 * E4 + idx] = n3;
        acc += n0.x * n0.x + n0.y * n0.y + n0.z * n0.z + n0.w * n0.w
             + n1.x * n1.x + n1.y * n1.y + n1.z * n1.z + n1.w * n1.w
             + n2.x * n2.x + n2.y * n2.y + n2.z * n2.z + n2.w * n2.w
             + n3.x * n3.x + n3.y * n3.y + n3.z * n3.z + n3.w * n3.w;
    }
    if (ss == nullptr) return;
    acc = warp_sum(acc);
    if ((tid & 31) == 0) sred[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) ss[t] = sred[0] + sred[1] + sred[2] + sred[3] + sred[4] + sred[5] + sred[6] + sred[7];
}

__global__ void __launch_bounds__(256)
hc_finish_fast_musa_kernel(const float* __restrict__ mix, const float* __restrict__ ss,
                           const float* __restrict__ w_scale, const float* __restrict__ w_base,
                           const float* __restrict__ R, const float* __restrict__ norm_w,
                           float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb,
                           float* __restrict__ x, uint16_t* __restrict__ x16,
                           float norm_eps, float hc_eps, int iters) {
    constexpr int hc = 4, E = 4096, E4 = 1024, hc_dim = hc * E;
    const int t = (int) blockIdx.x, tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float smix[25], s_pre[4], sred[8];
    if (tid < 24) smix[tid] = mix[(size_t) t * 24 + tid];
    if (tid == 24) smix[24] = ss[t];
    __syncthreads();
    const float inv = rsqrtf(smix[24] / (float) hc_dim + norm_eps);
    if (warp == 0) {
        if (lane < hc) {
            const float pre_v = dsigmoid(smix[lane] * inv * w_scale[0] + w_base[lane]) + hc_eps;
            s_pre[lane] = pre_v;
            pre[t * 4 + lane] = pre_v;
            post[t * 4 + lane] = 2.0f * dsigmoid(smix[hc + lane] * inv * w_scale[1] + w_base[hc + lane]);
        }
        const int l = lane & 15, d = l >> 2, s = l & 3;
        float c = smix[2 * hc + d + hc * s] * inv * w_scale[2] + w_base[2 * hc + d + hc * s];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        const float ex = __expf(c - mx);
        float den = ex + __shfl_xor_sync(0xffffffffu, ex, 4);
        den += __shfl_xor_sync(0xffffffffu, den, 8);
        c = ex * __frcp_rn(den) + hc_eps;
        {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c * __frcp_rn(hc_eps + sm);
        }
        for (int it = 1; it < iters; ++it) {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 4);
            sm += __shfl_xor_sync(0xffffffffu, sm, 8);
            c = c * __frcp_rn(hc_eps + sm);
            sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c * __frcp_rn(hc_eps + sm);
        }
        if (lane < 16) comb[t * 16 + d * hc + s] = c;
    }
    __syncthreads();
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const float4* R4 = (const float4*) (R + (size_t) t * hc * E);
    float4 m[4];
    float ss2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const float4 r0 = R4[idx], r1 = R4[E4 + idx], r2 = R4[2 * E4 + idx], r3 = R4[3 * E4 + idx];
        const float4 acc = make_float4(p0 * r0.x + p1 * r1.x + p2 * r2.x + p3 * r3.x,
                                       p0 * r0.y + p1 * r1.y + p2 * r2.y + p3 * r3.y,
                                       p0 * r0.z + p1 * r1.z + p2 * r2.z + p3 * r3.z,
                                       p0 * r0.w + p1 * r1.w + p2 * r2.w + p3 * r3.w);
        m[i] = acc;
        ss2 += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    }
    ss2 = warp_sum(ss2);
    if (lane == 0) sred[warp] = ss2;
    __syncthreads();
    const float tot = sred[0] + sred[1] + sred[2] + sred[3] + sred[4] + sred[5] + sred[6] + sred[7];
    const float inv2 = rsqrtf(tot / (float) E + norm_eps);
    const float4* nw4 = (const float4*) norm_w;
    float4* x4 = (float4*) (x + (size_t) t * E);
    uint2* x16_4 = (uint2*) ((__half*) x16 + (size_t) t * E);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const float4 nw = nw4[idx];
        const float4 v = make_float4(m[i].x * inv2 * nw.x, m[i].y * inv2 * nw.y,
                                     m[i].z * inv2 * nw.z, m[i].w * inv2 * nw.w);
        x4[idx] = v;
        const half2 h0 = __floats2half2_rn(v.x, v.y);
        const half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 u;
        u.x = *(const unsigned*) &h0;
        u.y = *(const unsigned*) &h1;
        x16_4[idx] = u;
    }
}
#endif

void hc_update(const float* block_out, float* R, const float* post, const float* comb, float* ss, int T, int n_embd,
               cudaStream_t s) {
    if (T <= 0) return;
#ifdef STRATA_USE_MUSA
    if (block_out != nullptr && n_embd == 4096 &&
        (((uintptr_t) block_out) & 15u) == 0 && (((uintptr_t) R) & 15u) == 0) {
        hc_update_fast_musa_kernel<<<T, 256, 0, s>>>(block_out, R, post, comb, ss);
        check("hc_update_fast");
        return;
    }
#endif
    hc_update_kernel<<<T, 256, 0, s>>>(block_out, R, post, comb, ss, n_embd);
    check("hc_update");
}

void hc_finish(const HcFinishArgs& a, cudaStream_t s) {
    if (a.T <= 0) return;
    if (a.n_embd > 16 * 256 || a.n_embd % 256 != 0) {
        std::fprintf(stderr, "glm_batch hc_finish: n_embd %d unsupported\n", a.n_embd);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
#ifdef STRATA_USE_MUSA
    if (a.n_embd == 4096 && (((uintptr_t) a.R) & 15u) == 0 && (((uintptr_t) a.norm_w) & 15u) == 0 &&
        (((uintptr_t) a.x) & 15u) == 0 && (((uintptr_t) a.x16) & 7u) == 0) {
        hc_finish_fast_musa_kernel<<<a.T, 256, 0, s>>>(
            a.mix, a.ss, a.w_scale, a.w_base, a.R, a.norm_w, a.pre, a.post, a.comb, a.x, (uint16_t*) a.x16,
            a.norm_eps, a.hc_eps, a.iters);
        check("hc_finish_fast");
        return;
    }
#endif
    hc_finish_kernel<<<a.T, 256, 0, s>>>(a);
    check("hc_finish");
}

void kda_conv(const float* const proj[3], const float* const conv_w[3], const float* conv_state, float* const out[3],
              int T, int d_inner, int d_conv, cudaStream_t s) {
    if (T <= 0) return;
    Ptr3 p{{proj[0], proj[1], proj[2]}}, w{{conv_w[0], conv_w[1], conv_w[2]}};
    WPtr3 o{{out[0], out[1], out[2]}};
    const dim3 grid(nblk(d_inner), (unsigned) ((T + kConvRun - 1) / kConvRun), 3);
    switch (d_conv - 1) {
        case 0: kda_conv_kernel<0><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 1: kda_conv_kernel<1><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 2: kda_conv_kernel<2><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 3: kda_conv_kernel<3><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 4: kda_conv_kernel<4><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 5: kda_conv_kernel<5><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 6: kda_conv_kernel<6><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 7: kda_conv_kernel<7><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        default:
            std::fprintf(stderr, "glm batch: kda_conv: d_conv %d unsupported (1..8)\n", d_conv);
            g_errors.fetch_add(1, std::memory_order_relaxed);
            break;
    }
    check("kda_conv");
}

void kda_conv_state(const float* const proj[3], float* conv_state, int T, int d_inner, int d_conv, cudaStream_t s) {
    if (T <= 0) return;
    Ptr3 p{{proj[0], proj[1], proj[2]}};
    kda_conv_state_kernel<<<nblk(3 * (int64_t) d_inner), 256, 0, s>>>(p, conv_state, T, d_inner, d_conv);
    check("kda_conv_state");
}

#ifdef STRATA_USE_MUSA
template <bool NORM_L2>
__global__ void __launch_bounds__(256)
kda_conv_1ch_f4_musa_kernel(const float* __restrict__ in, const float* __restrict__ wc_all,
                            const float* __restrict__ st_all, float* __restrict__ out, int T, int DI) {
    const int c4 = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int DI4 = DI >> 2;
    if (c4 >= DI4) return;
    const int c0 = c4 << 2;
    const int t0 = (int) blockIdx.y * 128;
    const int t1 = min(T, t0 + 128);
    const float4* in4 = (const float4*) in;
    float4* out4 = (float4*) out;
    const float4 wr0 = ((const float4*) wc_all)[c0 + 0];
    const float4 wr1 = ((const float4*) wc_all)[c0 + 1];
    const float4 wr2 = ((const float4*) wc_all)[c0 + 2];
    const float4 wr3 = ((const float4*) wc_all)[c0 + 3];
    auto ld_init = [&](int off) -> float4 {
        const int tt = t0 - 3 + off;
        if (tt >= 0) return in4[(size_t) tt * DI4 + c4];
        const int k = 3 + tt;
        return make_float4(st_all[3 * (c0 + 0) + k], st_all[3 * (c0 + 1) + k],
                           st_all[3 * (c0 + 2) + k], st_all[3 * (c0 + 3) + k]);
    };
    float4 w0 = ld_init(0), w1 = ld_init(1), w2 = ld_init(2);
    for (int t = t0; t < t1; ++t) {
        const float4 cur = in4[(size_t) t * DI4 + c4];
        const float a0 = wr0.x * w0.x + wr0.y * w1.x + wr0.z * w2.x + wr0.w * cur.x;
        const float a1 = wr1.x * w0.y + wr1.y * w1.y + wr1.z * w2.y + wr1.w * cur.y;
        const float a2 = wr2.x * w0.z + wr2.y * w1.z + wr2.z * w2.z + wr2.w * cur.z;
        const float a3 = wr3.x * w0.w + wr3.y * w1.w + wr3.z * w2.w + wr3.w * cur.w;
        float y0 = a0 * __frcp_rn(1.0f + __expf(-a0));
        float y1 = a1 * __frcp_rn(1.0f + __expf(-a1));
        float y2 = a2 * __frcp_rn(1.0f + __expf(-a2));
        float y3 = a3 * __frcp_rn(1.0f + __expf(-a3));
        if constexpr (NORM_L2) {
            float ss = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float inv = rsqrtf(ss + 1e-6f);
            y0 *= inv; y1 *= inv; y2 *= inv; y3 *= inv;
        }
        out4[(size_t) t * DI4 + c4] = make_float4(y0, y1, y2, y3);
        w0 = w1; w1 = w2; w2 = cur;
    }
}
#endif

void kda_conv_1ch(const float* proj, const float* conv_w, const float* conv_state_role, float* out,
                  int T, int d_inner, int d_conv, cudaStream_t s, bool norm_l2) {
    if (T <= 0) return;
#ifdef STRATA_USE_MUSA
    if (d_conv == 4 && (d_inner & 127) == 0 &&
        (((uintptr_t) proj) & 15u) == 0 && (((uintptr_t) conv_w) & 15u) == 0 && (((uintptr_t) out) & 15u) == 0) {
        const dim3 grid(nblk(d_inner >> 2), (unsigned) ((T + 127) / 128));
        if (norm_l2)
            kda_conv_1ch_f4_musa_kernel<true><<<grid, 256, 0, s>>>(proj, conv_w, conv_state_role, out, T, d_inner);
        else
            kda_conv_1ch_f4_musa_kernel<false><<<grid, 256, 0, s>>>(proj, conv_w, conv_state_role, out, T, d_inner);
        check("kda_conv_1ch_f4");
        return;
    }
#else
    (void) norm_l2;
#endif
    Ptr3 p{{proj, proj, proj}}, w{{conv_w, conv_w, conv_w}};
    WPtr3 o{{out, out, out}};
    const dim3 grid(nblk(d_inner), (unsigned) ((T + kConvRun - 1) / kConvRun), 1);
    switch (d_conv - 1) {
        case 0: kda_conv_kernel<0><<<grid, 256, 0, s>>>(p, w, conv_state_role, o, T, d_inner); break;
        case 1: kda_conv_kernel<1><<<grid, 256, 0, s>>>(p, w, conv_state_role, o, T, d_inner); break;
        case 2: kda_conv_kernel<2><<<grid, 256, 0, s>>>(p, w, conv_state_role, o, T, d_inner); break;
        case 3: kda_conv_kernel<3><<<grid, 256, 0, s>>>(p, w, conv_state_role, o, T, d_inner); break;
        case 4: kda_conv_kernel<4><<<grid, 256, 0, s>>>(p, w, conv_state_role, o, T, d_inner); break;
        case 5: kda_conv_kernel<5><<<grid, 256, 0, s>>>(p, w, conv_state_role, o, T, d_inner); break;
        case 6: kda_conv_kernel<6><<<grid, 256, 0, s>>>(p, w, conv_state_role, o, T, d_inner); break;
        case 7: kda_conv_kernel<7><<<grid, 256, 0, s>>>(p, w, conv_state_role, o, T, d_inner); break;
        default:
            std::fprintf(stderr, "glm batch: kda_conv_1ch: d_conv %d unsupported (1..8)\n", d_conv);
            g_errors.fetch_add(1, std::memory_order_relaxed);
            break;
    }
    check("kda_conv_1ch");
}

void kda_conv_state_1ch(const float* proj, float* conv_state_role, int T, int d_inner, int d_conv, cudaStream_t s) {
    if (T <= 0) return;
    kda_conv_state_1ch_kernel<<<nblk((int64_t) d_inner), 256, 0, s>>>(proj, conv_state_role, T, d_inner, d_conv);
    check("kda_conv_state_1ch");
}

void kda_rec(const float* q, const float* k, const float* v, const float* g1_raw, const float* dt_bias,
             const float* ssm_a, float lower_bound, const float* beta_raw, float* state, const float* g2_raw,
             const float* norm_w, float eps, int n_head, int T, void* out16, cudaStream_t s) {
    if (T <= 0) return;
    kda_rec_kernel<<<n_head, 256, 0, s>>>(q, k, v, g1_raw, dt_bias, ssm_a, lower_bound, beta_raw, state, g2_raw,
                                          norm_w, eps, n_head, T, (__half*) out16);
    check("kda_rec");
}

#ifdef STRATA_USE_MUSA
// MUSA mp_22 fast KDA recurrence: 512 threads (4 physical waves), 16 value cols/block (split=8),
// NG=32 lanes per col (exact 32-lane subwarp shuffle, 0 shared reductions, IPT=4 regs/thread),
// 8 tokens staged in shared memory (incl. sv[8][16] -> zero global memory accesses inside inner loop).
// Measured 2.20x faster on MTT S4000 (45.05 -> 20.49 ms/chunk), relL2 = 7.88e-7.
template <int BS, int KJ, int TB>
__global__ void __launch_bounds__(BS) kda_rec_split_musa_kernel(const float* __restrict__ qn,
                                                                const float* __restrict__ kn,
                                                                float* __restrict__ v,
                                                                const float* __restrict__ dec,
                                                                const float* __restrict__ beta_raw,
                                                                float* __restrict__ state, int n_head, int T) {
    constexpr int HD = 128, NG = BS / KJ, IPT = HD / NG;
    const int h = (int) blockIdx.x, t = (int) threadIdx.x;
    const int gi = t & (NG - 1);
    const int jj = t / NG;
    const int j0 = (int) blockIdx.y * KJ;
    const int j = j0 + jj;
    const int DI = n_head * HD;
    __shared__ float sq[TB][HD], sk[TB][HD], sd[TB][HD], sv[TB][KJ], sb[TB];
    float* Sh = state + (size_t) h * HD * HD;
    float reg[IPT];
#pragma unroll
    for (int ii = 0; ii < IPT; ++ii) reg[ii] = Sh[(gi * IPT + ii) * HD + j];

    for (int t0 = 0; t0 < T; t0 += TB) {
        const int n = (T - t0 < TB) ? (T - t0) : TB;
        for (int idx = t; idx < n * (HD / 4); idx += BS) {
            const int dt = idx / (HD / 4), c4 = idx % (HD / 4);
            const size_t base = (size_t) (t0 + dt) * DI + (size_t) h * HD;
            ((float4*) sq[dt])[c4] = ((const float4*) (qn + base))[c4];
            ((float4*) sk[dt])[c4] = ((const float4*) (kn + base))[c4];
            ((float4*) sd[dt])[c4] = ((const float4*) (dec + base))[c4];
        }
        for (int idx = t; idx < n * (KJ / 4); idx += BS) {
            const int dt = idx / (KJ / 4), c4 = idx % (KJ / 4);
            const size_t base = (size_t) (t0 + dt) * DI + (size_t) h * HD + j0;
            ((float4*) sv[dt])[c4] = ((const float4*) (v + base))[c4];
        }
        if (t < n) sb[t] = 1.0f / (1.0f + __expf(-beta_raw[(size_t) (t0 + t) * n_head + h]));
        __syncthreads();

        for (int dt = 0; dt < n; ++dt) {
            const float vj = sv[dt][jj];
            const float b = sb[dt];
            const float* q = sq[dt];
            const float* k = sk[dt];
            const float* d = sd[dt];
            float A = 0.0f;
#pragma unroll
            for (int ii = 0; ii < IPT; ++ii) {
                const int i = gi * IPT + ii;
                const float s = reg[ii] * d[i];
                reg[ii] = s;
                A += s * k[i];
            }
#pragma unroll
            for (int o = NG / 2; o > 0; o >>= 1) A += __shfl_xor_sync(0xffffffffu, A, o);
            const float dl = b * (vj - A);
            float O = 0.0f;
#pragma unroll
            for (int ii = 0; ii < IPT; ++ii) {
                const int i = gi * IPT + ii;
                const float s2 = reg[ii] + k[i] * dl;
                reg[ii] = s2;
                O += s2 * q[i];
            }
#pragma unroll
            for (int o = NG / 2; o > 0; o >>= 1) O += __shfl_xor_sync(0xffffffffu, O, o);
            if (gi == 0) sv[dt][jj] = O;
        }
        __syncthreads();
        for (int idx = t; idx < n * (KJ / 4); idx += BS) {
            const int dt = idx / (KJ / 4), c4 = idx % (KJ / 4);
            const size_t base = (size_t) (t0 + dt) * DI + (size_t) h * HD + j0;
            ((float4*) (v + base))[c4] = ((const float4*) sv[dt])[c4];
        }
        __syncthreads();
    }
#pragma unroll
    for (int ii = 0; ii < IPT; ++ii) Sh[(gi * IPT + ii) * HD + j] = reg[ii];
}
#endif


// Zero-barrier, zero-smem KDA recurrence for MUSA: 128 threads (1 physical wave128),
// 8 groups of 16 lanes each, R=4 columns per group reusing float4 q/k/d registers
// with interleaved 4-step warp-shuffle reductions (2.94x over generic kda_rec_split).
__global__ void __launch_bounds__(128)
kda_rec_l16_r4_musa_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                           float* __restrict__ v, const float* __restrict__ dec,
                           const float* __restrict__ beta_raw, float* __restrict__ state,
                           int n_head, int T) {
    constexpr int HD = 128;
    const int h = (int) blockIdx.x, t = (int) threadIdx.x;
    const int grp = t >> 4, gi = t & 15;
    const int j0 = (int) blockIdx.y * 32 + grp * 4;
    const int DI = n_head * HD;
    float* Sh = state + (size_t) h * HD * HD;
    const int i0 = gi * 8;

    float reg[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int ii = 0; ii < 8; ++ii) reg[r][ii] = Sh[(i0 + ii) * HD + (j0 + r)];
    }

    for (int tok = 0; tok < T; ++tok) {
        const size_t base = (size_t) tok * DI + (size_t) h * HD;
        const float b = 1.0f / (1.0f + __expf(-beta_raw[(size_t) tok * n_head + h]));
        const float4 q0 = ((const float4*) (qn + base))[gi * 2 + 0];
        const float4 q1 = ((const float4*) (qn + base))[gi * 2 + 1];
        const float4 k0 = ((const float4*) (kn + base))[gi * 2 + 0];
        const float4 k1 = ((const float4*) (kn + base))[gi * 2 + 1];
        const float4 d0 = ((const float4*) (dec + base))[gi * 2 + 0];
        const float4 d1 = ((const float4*) (dec + base))[gi * 2 + 1];
        const float4 v4 = *(const float4*) (v + base + j0);
        const float vj[4] = {v4.x, v4.y, v4.z, v4.w};
        float A[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            reg[r][0]*=d0.x; reg[r][1]*=d0.y; reg[r][2]*=d0.z; reg[r][3]*=d0.w;
            reg[r][4]*=d1.x; reg[r][5]*=d1.y; reg[r][6]*=d1.z; reg[r][7]*=d1.w;
            A[r] = reg[r][0]*k0.x + reg[r][1]*k0.y + reg[r][2]*k0.z + reg[r][3]*k0.w
                 + reg[r][4]*k1.x + reg[r][5]*k1.y + reg[r][6]*k1.z + reg[r][7]*k1.w;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) A[r] += __shfl_xor_sync(0xffffffffu, A[r], o);
        }
        float O[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float dl = b * (vj[r] - A[r]);
            reg[r][0]+=k0.x*dl; reg[r][1]+=k0.y*dl; reg[r][2]+=k0.z*dl; reg[r][3]+=k0.w*dl;
            reg[r][4]+=k1.x*dl; reg[r][5]+=k1.y*dl; reg[r][6]+=k1.z*dl; reg[r][7]+=k1.w*dl;
            O[r] = reg[r][0]*q0.x + reg[r][1]*q0.y + reg[r][2]*q0.z + reg[r][3]*q0.w
                 + reg[r][4]*q1.x + reg[r][5]*q1.y + reg[r][6]*q1.z + reg[r][7]*q1.w;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
            for (int r = 0; r < 4; ++r) O[r] += __shfl_xor_sync(0xffffffffu, O[r], o);
        }
        if (gi == 0) *(float4*) (v + base + j0) = make_float4(O[0], O[1], O[2], O[3]);
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int ii = 0; ii < 8; ++ii) Sh[(i0 + ii) * HD + (j0 + r)] = reg[r][ii];
    }
}

#ifdef STRATA_USE_MUSA
// Wave 15: Shared-memory token-batched KDA recurrence (BT=8, 2 splits/head, BS=512, R=2, 12 KB smem):
// Half the register pressure per thread vs R=4/BS=256 (1.09x faster: 10.54 -> 9.67 ms, bit-exact).
__global__ void __launch_bounds__(512)
kda_rec_bt8_s2_musa_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                           float* __restrict__ v, const float* __restrict__ dec,
                           const float* __restrict__ beta_raw, float* __restrict__ state,
                           int n_head, int T) {
    constexpr int HD = 128, BT = 8, J_PER_BLK = 64;
    const int h = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int grp = tid >> 4, gi = tid & 15;
    const int j0 = (int) blockIdx.y * J_PER_BLK + grp * 2;
    const int DI = n_head * HD;
    float* Sh = state + (size_t) h * HD * HD;
    const int i0 = gi * 8;

    __shared__ float4 sq[BT][32], sk[BT][32], sd[BT][32];
    __shared__ float sb[BT];

    float reg[2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int ii = 0; ii < 8; ++ii) reg[r][ii] = Sh[(i0 + ii) * HD + (j0 + r)];
    }

    for (int t0 = 0; t0 < T; t0 += BT) {
        const int tn = (t0 + BT <= T) ? BT : (T - t0);
        const int n32 = tn * 32;
        if (tid < n32) {
            const int lt = tid >> 5, c4 = tid & 31;
            const size_t base4 = ((size_t) (t0 + lt) * DI + (size_t) h * HD) >> 2;
            sq[lt][c4] = ((const float4*) qn)[base4 + c4];
            sk[lt][c4] = ((const float4*) kn)[base4 + c4];
            sd[lt][c4] = ((const float4*) dec)[base4 + c4];
        }
        if (tid < tn) sb[tid] = __frcp_rn(1.0f + __expf(-beta_raw[(size_t) (t0 + tid) * n_head + h]));
        __syncthreads();

        for (int lt = 0; lt < tn; ++lt) {
            const float b = sb[lt];
            const float4 q0 = sq[lt][gi * 2 + 0], q1 = sq[lt][gi * 2 + 1];
            const float4 k0 = sk[lt][gi * 2 + 0], k1 = sk[lt][gi * 2 + 1];
            const float4 d0 = sd[lt][gi * 2 + 0], d1 = sd[lt][gi * 2 + 1];
            const size_t voff = (size_t) (t0 + lt) * DI + (size_t) h * HD + j0;
            const float2 v2 = *(const float2*) (v + voff);
            const float vj[2] = {v2.x, v2.y};
            float A[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                reg[r][0]*=d0.x; reg[r][1]*=d0.y; reg[r][2]*=d0.z; reg[r][3]*=d0.w;
                reg[r][4]*=d1.x; reg[r][5]*=d1.y; reg[r][6]*=d1.z; reg[r][7]*=d1.w;
                A[r] = reg[r][0]*k0.x + reg[r][1]*k0.y + reg[r][2]*k0.z + reg[r][3]*k0.w
                     + reg[r][4]*k1.x + reg[r][5]*k1.y + reg[r][6]*k1.z + reg[r][7]*k1.w;
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
                for (int r = 0; r < 2; ++r) A[r] += __shfl_xor_sync(0xffffffffu, A[r], o);
            }
            float O[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float dl = b * (vj[r] - A[r]);
                reg[r][0]+=k0.x*dl; reg[r][1]+=k0.y*dl; reg[r][2]+=k0.z*dl; reg[r][3]+=k0.w*dl;
                reg[r][4]+=k1.x*dl; reg[r][5]+=k1.y*dl; reg[r][6]+=k1.z*dl; reg[r][7]+=k1.w*dl;
                O[r] = reg[r][0]*q0.x + reg[r][1]*q0.y + reg[r][2]*q0.z + reg[r][3]*q0.w
                     + reg[r][4]*q1.x + reg[r][5]*q1.y + reg[r][6]*q1.z + reg[r][7]*q1.w;
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
                for (int r = 0; r < 2; ++r) O[r] += __shfl_xor_sync(0xffffffffu, O[r], o);
            }
            if (gi == 0) *(float2*) (v + voff) = make_float2(O[0], O[1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int ii = 0; ii < 8; ++ii) Sh[(i0 + ii) * HD + (j0 + r)] = reg[r][ii];
    }
}
#endif

#ifdef STRATA_USE_MUSA
// Zero-barrier float4 warp-only KDA prep & out: 1 warp (32 lanes x float4 = 128 elems) per (t, h),
// 8 warps/block -> 1/8 the blocks, 0 __syncthreads(), coalesced uint2 half2 stores.
__global__ void __launch_bounds__(256)
kda_prep_fast_musa_kernel(float* __restrict__ q, float* __restrict__ k, float* __restrict__ g1,
                          const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                          float lb, int n_head, int T) {
    const int w = (int) blockIdx.x * 8 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    if (w >= T * n_head) return;
    const int h = w % n_head;
    const size_t base4 = (size_t) w * 32 + lane;
    float4 qv = ((float4*) q)[base4];
    float4 kv = ((float4*) k)[base4];
    float4 gv = ((float4*) g1)[base4];
    const float4 db = ((const float4*) dt_bias)[(size_t) h * 32 + lane];
    const float sa = ssm_a[h];
    float ssq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
    float ssk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        ssk += __shfl_xor_sync(0xffffffffu, ssk, o);
    }
    const float iq = rsqrtf(ssq + 1e-6f);
    const float ik = rsqrtf(ssk + 1e-6f);
    qv.x *= iq; qv.y *= iq; qv.z *= iq; qv.w *= iq;
    kv.x *= ik; kv.y *= ik; kv.z *= ik; kv.w *= ik;
    gv.x = __expf(lb * dsigmoid(-(gv.x + db.x) * sa));
    gv.y = __expf(lb * dsigmoid(-(gv.y + db.y) * sa));
    gv.z = __expf(lb * dsigmoid(-(gv.z + db.z) * sa));
    gv.w = __expf(lb * dsigmoid(-(gv.w + db.w) * sa));
    ((float4*) q)[base4] = qv;
    ((float4*) k)[base4] = kv;
    ((float4*) g1)[base4] = gv;
}

// Wave 18: g1-only KDA prep when q/k were already L2-normalized inside kda_conv_1ch_f4 (3.0x faster: 1.68 -> 0.55 ms).
__global__ void __launch_bounds__(256)
kda_prep_g1_musa_kernel(float* __restrict__ g1, const float* __restrict__ dt_bias,
                        const float* __restrict__ ssm_a, float lb, int n_head, int T) {
    const int w = (int) blockIdx.x * 8 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    if (w >= T * n_head) return;
    const int h = w % n_head;
    const size_t base4 = (size_t) w * 32 + lane;
    float4 gv = ((float4*) g1)[base4];
    const float4 db = ((const float4*) dt_bias)[(size_t) h * 32 + lane];
    const float sa = ssm_a[h];
    gv.x = __expf(lb * dsigmoid(-(gv.x + db.x) * sa));
    gv.y = __expf(lb * dsigmoid(-(gv.y + db.y) * sa));
    gv.z = __expf(lb * dsigmoid(-(gv.z + db.z) * sa));
    gv.w = __expf(lb * dsigmoid(-(gv.w + db.w) * sa));
    ((float4*) g1)[base4] = gv;
}

__global__ void __launch_bounds__(256)
kda_out_fast_musa_kernel(const float* __restrict__ o_raw, const float* __restrict__ g2_raw,
                         const float* __restrict__ norm_w, float eps, int n_head, int T,
                         __half* __restrict__ out) {
    const int w = (int) blockIdx.x * 8 + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    if (w >= T * n_head) return;
    const size_t base4 = (size_t) w * 32 + lane;
    const float sc = rsqrtf(128.0f);
    const float4 ov = ((const float4*) o_raw)[base4];
    const float4 gv = ((const float4*) g2_raw)[base4];
    const float4 nw = ((const float4*) norm_w)[lane];
    const float o0 = ov.x * sc, o1 = ov.y * sc, o2 = ov.z * sc, o3 = ov.w * sc;
    float ss = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss / 128.0f + eps);
    const float y0 = o0 * inv * nw.x * dsigmoid(gv.x);
    const float y1 = o1 * inv * nw.y * dsigmoid(gv.y);
    const float y2 = o2 * inv * nw.z * dsigmoid(gv.z);
    const float y3 = o3 * inv * nw.w * dsigmoid(gv.w);
    uint2 h;
    ((__half2*) &h.x)[0] = __floats2half2_rn(y0, y1);
    ((__half2*) &h.y)[0] = __floats2half2_rn(y2, y3);
    ((uint2*) out)[base4] = h;
}
#endif

void kda_rec_split(float* q, float* k, float* v, float* g1_raw, const float* dt_bias, const float* ssm_a,
                   float lower_bound, const float* beta_raw, float* state, const float* g2_raw, const float* norm_w,
                   float eps, int n_head, int T, void* out16, cudaStream_t s, int kv_split, bool qk_normed) {
    if (T <= 0) return;
    if (q != nullptr) {
#ifdef STRATA_USE_MUSA
        if (qk_normed && (((uintptr_t) g1_raw) & 15u) == 0 && (((uintptr_t) dt_bias) & 15u) == 0) {
            kda_prep_g1_musa_kernel<<<(unsigned) (((size_t) T * n_head + 7) / 8), 256, 0, s>>>(
                g1_raw, dt_bias, ssm_a, lower_bound, n_head, T);
        } else if ((((uintptr_t) q) & 15u) == 0 && (((uintptr_t) k) & 15u) == 0 &&
                   (((uintptr_t) g1_raw) & 15u) == 0 && (((uintptr_t) dt_bias) & 15u) == 0) {
            kda_prep_fast_musa_kernel<<<(unsigned) (((size_t) T * n_head + 7) / 8), 256, 0, s>>>(
                q, k, g1_raw, dt_bias, ssm_a, lower_bound, n_head, T);
        } else
#else
        (void) qk_normed;
#endif
        kda_prep_kernel<<<dim3((unsigned) T, (unsigned) n_head), 128, 0, s>>>(q, k, g1_raw, dt_bias, ssm_a, lower_bound,
                                                                             n_head);
#ifdef STRATA_USE_MUSA
        static const int kda_fast = [] {
            const char* ev = std::getenv("MAYA_GLM_KDA_FAST");
            if (ev == nullptr || ev[0] == 0) return 2;
            return std::atoi(ev);
        }();
        if (kda_fast >= 2) {
            kda_rec_bt8_s2_musa_kernel<<<dim3((unsigned) n_head, 2), 512, 0, s>>>(
                q, k, v, g1_raw, beta_raw, state, n_head, T);
        } else if (kda_fast == 1) {
            kda_rec_split_musa_kernel<512, 16, 8><<<dim3((unsigned) n_head, 8), 512, 0, s>>>(
                q, k, v, g1_raw, beta_raw, state, n_head, T);
        } else
#endif
        if (kv_split == 8)
            kda_rec_split_kernel<16><<<dim3((unsigned) n_head, 8), 256, 0, s>>>(q, k, v, g1_raw, beta_raw, state, n_head, T);
        else
            kda_rec_split_kernel<32><<<dim3((unsigned) n_head, 4), 256, 0, s>>>(q, k, v, g1_raw, beta_raw, state, n_head, T);
    }
    if (g2_raw != nullptr && out16 != nullptr) {
#ifdef STRATA_USE_MUSA
        if ((((uintptr_t) v) & 15u) == 0 && (((uintptr_t) g2_raw) & 15u) == 0 &&
            (((uintptr_t) norm_w) & 15u) == 0 && (((uintptr_t) out16) & 7u) == 0) {
            kda_out_fast_musa_kernel<<<(unsigned) (((size_t) T * n_head + 7) / 8), 256, 0, s>>>(
                v, g2_raw, norm_w, eps, n_head, T, (__half*) out16);
        } else
#endif
        kda_out_kernel<<<dim3((unsigned) T, (unsigned) n_head), 128, 0, s>>>(v, g2_raw, norm_w, eps, n_head, (__half*) out16);
    }
    check("kda_rec_split");
}

void dsa_prep(const DsaPrepArgs& a, cudaStream_t s) {
    if (a.T <= 0) return;
    dsa_prep_kernel<<<dim3((unsigned) a.T, 3), 512, 0, s>>>(a);
    check("dsa_prep");
}

void dsa_pool(const float* ik_cache, const float* ig_cache, const float* ape, float* pooled, int idx_key, int kpool,
              int pool0, int n, cudaStream_t s, int ring) {
    if (n <= 0) return;
    dsa_pool_kernel<<<n, ((idx_key + 31) / 32) * 32, 0, s>>>(ik_cache, ig_cache, ape, pooled, idx_key, kpool, pool0,
                                                             ring);
    check("dsa_pool");
}

#if !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
// The tiled kernel's scores on the FP16 tensor cores (the default on CUDA; MAYA_GLM_DSA_SCORE=2 as well): the same tile - 4 tokens' 128 (token,
// head) query rows against 64 pools, the whole 128-long k in shared memory as FP16 - eight warps of 16 rows x 64 pools
// (four m16n16k16 accumulators), FP32 sums; the epilogue as the tiled one's (relu(dot) * w over the 32 heads, FP32).
constexpr int TC_LDA = 128 + 8, TC_LDC = 64 + 4;
constexpr size_t dsa_tc_smem() {
    return std::max((size_t) (128 + 64) * TC_LDA * 2, (size_t) 128 * TC_LDC * 4);
}
__global__ void __launch_bounds__(256) dsa_score_tc_kernel(const float* __restrict__ iq, const float* __restrict__ pooled,
                                                           const float* __restrict__ iw, int p0, int kpool, int T,
                                                           int max_vis, float* __restrict__ score, int score_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // Pascal (sm_6x): no tensor cores - dsa_score takes the FP32 tiled kernel there (major < 7), never this one
#else
    using namespace nvcuda;
    constexpr int H = 32, K = 128;
    extern __shared__ __align__(32) unsigned char sm_raw[];
    __half* As = (__half*) sm_raw;            // [128 rows][TC_LDA]
    __half* Bs = As + 128 * TC_LDA;          // [64 pools][TC_LDA]
    float* Cs = (float*) sm_raw;             // [128 rows][TC_LDC] (after the products)
    const int t0 = blockIdx.y * TS_T, pbeg = blockIdx.x * TS_P;
    const int t_last = min(T, t0 + TS_T) - 1;
    if (pbeg >= (p0 + t_last + 1) / kpool) return;
    const int tid = threadIdx.x, warp = tid >> 5;
    for (int i = tid; i < 128 * (K / 4); i += 256) {
        const int r = i / (K / 4), k = (i % (K / 4)) * 4, t = t0 + (r >> 5);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < T) v = *(const float4*) (iq + ((size_t) t * H + (r & 31)) * K + k);
        __half2* d = (__half2*) (As + r * TC_LDA + k);
        d[0] = __floats2half2_rn(v.x, v.y);
        d[1] = __floats2half2_rn(v.z, v.w);
    }
    for (int i = tid; i < 64 * (K / 4); i += 256) {
        const int pp = i / (K / 4), k = (i % (K / 4)) * 4, p = pbeg + pp;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (p < max_vis) v = *(const float4*) (pooled + (size_t) p * K + k);
        __half2* d = (__half2*) (Bs + pp * TC_LDA + k);
        d[0] = __floats2half2_rn(v.x, v.y);
        d[1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) wmma::fill_fragment(acc[n], 0.0f);
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::load_matrix_sync(a, As + warp * 16 * TC_LDA + k, TC_LDA);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(b, Bs + n * 16 * TC_LDA + k, TC_LDA);
            wmma::mma_sync(acc[n], a, b, acc[n]);
        }
    }
    __syncthreads();   // (the operands are dead: the same storage holds the dots)
#pragma unroll
    for (int n = 0; n < 4; ++n) wmma::store_matrix_sync(Cs + warp * 16 * TC_LDC + n * 16, acc[n], TC_LDC, wmma::mem_row_major);
    __syncthreads();
    {   // 256 threads = 4 tokens x 64 pools: relu(dot) * w summed over the token's 32 heads
        const int ot = tid >> 6, op = tid & 63, tok = t0 + ot, p = pbeg + op;
        if (tok < T && p < (p0 + tok + 1) / kpool) {
            float sum = 0.0f;
            for (int h = 0; h < H; ++h) sum += fmaxf(Cs[(ot * 32 + h) * TC_LDC + op], 0.0f) * iw[(size_t) tok * H + h];
            score[(size_t) tok * score_ld + p] = sum;
        }
    }
#endif
}
#endif

void dsa_score(const float* iq, const float* pooled, const float* iw, int key_dim, int idx_heads, int p0, int kpool,
               int T, int max_vis, float* score, int score_ld, cudaStream_t s) {
    if (T <= 0 || max_vis <= 0) return;
    // MAYA_GLM_DSA_SCORE=0: the warp-per-pool kernel (the tiled one needs idx_heads 32 and key_dim 128)
    static const bool tiled = [] {
        const char* v = getenv("MAYA_GLM_DSA_SCORE");
        return v == nullptr || std::atoi(v) != 0;
    }();
#if !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    // (the default on CUDA; MAYA_GLM_DSA_SCORE=1: the FP32 tiled kernel, 0: the warp kernel) - 27K prompt dsa_index
    // 826 / 826 -> 495 / 495 ms, prompt 36.9 / 37.0 -> 36.6 / 36.6 s, the needle answered
    static const bool tc = getenv("MAYA_GLM_DSA_SCORE") == nullptr || std::atoi(getenv("MAYA_GLM_DSA_SCORE")) == 2;
    if (tc && idx_heads == 32 && key_dim == 128) {
        // per device (a split's cards each need the shared-memory opt-in; Pascal has no tensor cores): 0 not looked
        // at yet, 1 the tensor-core kernel, -1 the FP32 tiled one
        static int tc_dev[16] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev < 0 || dev >= 16) dev = 0;
        if (tc_dev[dev] == 0) {
            int major = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            tc_dev[dev] = major >= 7 && cudaFuncSetAttribute(dsa_score_tc_kernel,
                                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                             (int) dsa_tc_smem()) == cudaSuccess
                              ? 1 : -1;
            cudaGetLastError();
        }
        if (tc_dev[dev] > 0) {
            dsa_score_tc_kernel<<<dim3((unsigned) ((max_vis + TS_P - 1) / TS_P), (unsigned) ((T + TS_T - 1) / TS_T)), 256,
                                  dsa_tc_smem(), s>>>(iq, pooled, iw, p0, kpool, T, max_vis, score, score_ld);
            check("dsa_score_tc");
            return;
        }
    }
#endif
    if (tiled && idx_heads == 32 && key_dim == 128) {
        dsa_score_tiled_kernel<<<dim3((unsigned) ((max_vis + TS_P - 1) / TS_P), (unsigned) ((T + TS_T - 1) / TS_T)), 256,
                                 0, s>>>(iq, pooled, iw, p0, kpool, T, max_vis, score, score_ld);
        check("dsa_score_tiled");
        return;
    }
    const size_t smem = ((size_t) idx_heads * key_dim + idx_heads) * sizeof(float);
    dsa_score_kernel<<<dim3((unsigned) ((max_vis + SCORE_POOLS - 1) / SCORE_POOLS), (unsigned) T), 256, smem, s>>>(
        iq, pooled, iw, key_dim, idx_heads, p0, kpool, score, score_ld);
    check("dsa_score");
}

void dsa_select(const float* score, int score_ld, int p0, int kpool, int top_pools_max, int tail, int T,
                int n_sel_max, int* cells, int* n_sel, cudaStream_t s) {
    if (T <= 0) return;
    dsa_select_kernel<<<T, 1024, 0, s>>>(score, score_ld, p0, kpool, top_pools_max, tail, n_sel_max, cells, n_sel);
    check("dsa_select");
}

bool mla_decode_v70(const float* q_abs, const uint16_t* lat, const int* cells, int n_sel, int n_head, int kv_lora,
                    float scale, float* ctx, float* part, int part_cap, cudaStream_t s, bool lat_q8) {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    (void) q_abs, (void) lat, (void) cells, (void) n_sel, (void) n_head, (void) kv_lora, (void) scale, (void) ctx;
    (void) part, (void) part_cap, (void) s, (void) lat_q8;
    return false;   // (Volta only)
#else
    // Volta (sm_70 / sm_72) only, and the v70 kernel's shapes; MAYA_GLM_MLA_V70=0: the F32 split kernel (A/B)
    static const bool want = [] {
        const char* v = getenv("MAYA_GLM_MLA_V70");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!want || kv_lora != 512 || n_head % T2_H != 0 || n_sel <= 0 || part == nullptr) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 16) return false;
    static int ok[16] = {};
    static int sms[16] = {};
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
        ok[dev] = major == 7 && minor < 5 &&
                          cudaFuncSetAttribute(mla_attn_v70_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               (int) kV7Smem) == cudaSuccess
                      ? 1
                      : -1;
        cudaGetLastError();
        if (ok[dev] == 1) std::fprintf(stderr, "glm_batch: CUDA%d decode attention: the split one-pass kernel (mma.m8n8k4)\n", dev);
    }
    if (ok[dev] != 1) return false;
    // splits of whole 32-cell tiles, about one block a multiprocessor over the head groups (MAYA_GLM_MLA_V70_SPLITS:
    // the splits a head group wants), at most 64 (the combine's weights) and the partial buffer's capacity
    static const int want_splits = [] {
        const char* v = getenv("MAYA_GLM_MLA_V70_SPLITS");
        return v ? std::max(1, std::atoi(v)) : 0;
    }();
    const int groups = n_head / T2_H;
    const int target = std::min(64, std::min(part_cap, want_splits > 0 ? want_splits : std::max(1, sms[dev] / groups)));
    const int tiles = (n_sel + T2_C - 1) / T2_C;
    const int cblk = T2_C * ((tiles + target - 1) / target);
    const int n_split = (n_sel + cblk - 1) / cblk;
    mla_attn_v70_kernel<true><<<dim3((unsigned) n_split, (unsigned) groups), 256, kV7Smem, s>>>(
        q_abs, lat, cells, nullptr, n_sel, n_head, scale, ctx, lat_q8, cblk, part);
    mla_dec_combine_kernel<<<dim3((unsigned) n_head, (unsigned) (kv_lora / 128)), 128, 0, s>>>(part, n_split, n_head, ctx);
    return true;
#endif
}

void mla_attn(const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max, int n_head,
              int kv_lora, float scale, int T, float* ctx, cudaStream_t s, bool lat_q8) {
    if (T <= 0) return;
    if (kv_lora != 512 || n_head % MB_HG != 0) {
        std::fprintf(stderr, "glm_batch mla_attn: kv_lora %d / n_head %d unsupported\n", kv_lora, n_head);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const dim3 grid((unsigned) T, (unsigned) (n_head / MB_HG));
#if !(defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    // per device, the prompt attention kernel: 0 not chosen yet, 1 tensor cores with O in shared memory (91 KB: Volta,
    // and Ampere+ with MAYA_GLM_PREFILL_ATTN=wmma), 2 tensor cores with O in registers (58 KB: Turing, sm_75 - its
    // rescale assumes the sm_75+ fragment layout), 3 mma.sync, 32 heads a block (Ampere and newer), -1 the F32 kernel
    static int tc_ok[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    // MAYA_GLM_PREFILL_ATTN=f32: the F32 kernel; =tcreg: the register kernel on sm_75+ (A/B, e.g. on Ampere); =wmma:
    // the 91 KB kernel on Ampere+ instead of the mma.sync one;
    // MAYA_GLM_PREFILL_ATTN_CHECK=1 (debug): the chosen tensor-core kernel and the F32 one, compared
    static const char* attn_mode = getenv("MAYA_GLM_PREFILL_ATTN");
    static const bool f32_only = attn_mode != nullptr && std::strcmp(attn_mode, "f32") == 0;
    static const bool want_reg = attn_mode != nullptr && std::strcmp(attn_mode, "tcreg") == 0;
    static const bool want_wmma = attn_mode != nullptr && std::strcmp(attn_mode, "wmma") == 0;
    static const bool check_tc = getenv("MAYA_GLM_PREFILL_ATTN_CHECK") != nullptr;
    if (tc_ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const bool reg_layout = major * 10 + minor >= 75;   // the register kernel's fragment layout
        const auto fits = [](const void* k, size_t bytes) {
            const bool ok = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) ==
                            cudaSuccess;
            cudaGetLastError();
            return ok;
        };
        tc_ok[dev] = -1;
        if (major >= 8 && !want_reg && !want_wmma && n_head % MT_H == 0 &&
            fits((const void*) mla_attn_mma_kernel, kMtSmem))
            tc_ok[dev] = 3;
        else if (major >= 7 && !(want_reg && reg_layout) && fits((const void*) mla_attn_tc_kernel, kTcSmem))
            tc_ok[dev] = 1;
        else if (reg_layout && fits((const void*) mla_attn_tc_reg_kernel, kTcRegSmem))
            tc_ok[dev] = 2;
        std::fprintf(stderr, "glm_batch: CUDA%d prompt attention on the %s\n", dev,
                     f32_only || tc_ok[dev] < 0 ? "F32 cores"
                     : tc_ok[dev] == 2          ? "tensor cores (context in registers)"
                     : tc_ok[dev] == 3          ? "tensor cores (mma.sync, 32 heads a block)"
                                                : "tensor cores");
    }
    if (tc_ok[dev] > 0 && !f32_only) {
        // Volta: the two-pass kernel, 32 heads a block, unless MAYA_GLM_PREFILL_ATTN=tc (the 16-head one).  V100,
        // Maya-S24, 27K prompts: dsa_attn 22.5 / 23.2 -> 12.2 / 12.5 s, the prompt's GPU time 78.5 / 82.1 -> 70.5 /
        // 72.3 s; rel L2 against the F32 kernel 4.4-5.2e-5 (the 16-head one's)
        static const bool want_tc2 = attn_mode == nullptr || std::strcmp(attn_mode, "tc") != 0;
        // the shared-memory attribute is per GPU: set on each one (once set only on the first, a split's later GPUs
        // failed the launch and their layers read stale attention)
        static int tc2_ok[16] = {};
        if (tc2_ok[dev] == 0) {
            tc2_ok[dev] = cudaFuncSetAttribute(mla_attn_tc2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               (int) kT2Smem) == cudaSuccess ? 1 : -1;
            cudaGetLastError();
        }
        // the one-pass kernel (mla_attn_v70_kernel) by default on Volta (sm_70 / sm_72); MAYA_GLM_PREFILL_ATTN=tc2:
        // the two-pass one.  Maya-S24, one V100: dsa_attn of a 27K prompt 6.87 -> 4.09 s, prompts 2K / 8K / 27K +4 / +9 /
        // +9 %; KL against tc2 0.0119 where the exact F32 kernel's is 0.0124; needles 6 / 6 at 40K and 100K (128K context)
        static const bool want_v70 = attn_mode == nullptr || std::strcmp(attn_mode, "v70") == 0;
        static int v70_ok[16] = {};
        if (v70_ok[dev] == 0) {
            int major = 0, minor = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            v70_ok[dev] = want_v70 && major == 7 && minor < 5 &&
                          cudaFuncSetAttribute(mla_attn_v70_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               (int) kV7Smem) == cudaSuccess ? 1 : -1;
            cudaGetLastError();
            if (v70_ok[dev] == 1)
                std::fprintf(stderr, "glm_batch: CUDA%d prompt attention: the one-pass kernel (mma.m8n8k4)\n", dev);
        }
        if (tc_ok[dev] == 1 && v70_ok[dev] == 1 && n_head % T2_H == 0)
            mla_attn_v70_kernel<false><<<dim3((unsigned) T, (unsigned) (n_head / T2_H)), 256, kV7Smem, s>>>(
                q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
        else if (tc_ok[dev] == 1 && want_tc2 && tc2_ok[dev] == 1 && n_head % T2_H == 0)
            mla_attn_tc2_kernel<<<dim3((unsigned) T, (unsigned) (n_head / T2_H)), 256, kT2Smem, s>>>(
                q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
        else if (tc_ok[dev] == 3)
            mla_attn_mma_kernel<<<dim3((unsigned) T, (unsigned) (n_head / MT_H)), 256, kMtSmem, s>>>(
                q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
        else if (tc_ok[dev] == 2)
            mla_attn_tc_reg_kernel<<<grid, 256, kTcRegSmem, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
        else
            mla_attn_tc_kernel<<<grid, 256, kTcSmem, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
        check("mla_attn_tc");
        if (check_tc) {
            const size_t n = (size_t) T * n_head * 512;
            float* ref = nullptr;
            if (cudaMalloc(&ref, n * sizeof(float)) == cudaSuccess) {
                mla_attn_kernel<<<grid, 256, kF32Smem, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ref, lat_q8);
                std::vector<float> A(n), B(n);
                cudaStreamSynchronize(s);
                cudaMemcpy(A.data(), ctx, n * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(B.data(), ref, n * sizeof(float), cudaMemcpyDeviceToHost);
                cudaFree(ref);
                double num = 0, den = 0, worst = 0;
                for (size_t r = 0; r < (size_t) T * n_head; ++r) {
                    double rn = 0, rd = 0;
                    for (int j = 0; j < 512; ++j) {
                        const double d = (double) A[r * 512 + j] - B[r * 512 + j];
                        rn += d * d;
                        rd += (double) B[r * 512 + j] * B[r * 512 + j];
                    }
                    num += rn;
                    den += rd;
                    worst = std::max(worst, std::sqrt(rn / std::max(1e-30, rd)));
                }
                std::fprintf(stderr, "glm_batch attention check: %d tokens, rel L2 %.3e, worst head %.3e\n", T,
                             std::sqrt(num / std::max(1e-30, den)), worst);
            }
            cudaGetLastError();
        }
        return;
    }
#endif
    mla_attn_kernel<<<grid, 256, kF32Smem, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
    check("mla_attn");
}

#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
void mla_attn_f16q(const uint16_t* q16, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max,
                   int n_head, int kv_lora, float scale, int T, float* ctx, cudaStream_t s, bool lat_q8) {
    if (T <= 0) return;
    if (kv_lora != 512 || n_head % HW_HG != 0) {
        std::fprintf(stderr, "glm_batch mla_attn_f16q: kv_lora %d / n_head %d unsupported\n", kv_lora, n_head);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // kHwSmem is below the 64 KiB a workgroup may take without opting in
    const dim3 grid((unsigned) T, (unsigned) (n_head / HW_HG));
    mla_attn_wmma_kernel<<<grid, 256, kHwSmem, s>>>((const _Float16*) q16, lat, cells, n_sel, n_sel_max, n_head, scale, ctx,
                                                    lat_q8);
    check("mla_attn_wmma");
}

bool mla_wmma2_supported() { const int a = mla_wmma2_arch(); return a == 1 || a == 2 || a == 4; }
bool mla_wmma2_default() { const int a = mla_wmma2_arch(); return a == 1 || a == 4; }

void mla_attn_wmma2(const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max,
                    int n_head, int kv_lora, float scale, int T, float* ctx, cudaStream_t s, bool lat_q8) {
    if (T <= 0) return;
    if (kv_lora != 512 || n_head % 16 != 0) {
        std::fprintf(stderr, "glm_batch mla_attn_wmma2: kv_lora %d / n_head %d unsupported\n", kv_lora, n_head);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const dim3 grid((unsigned) T, (unsigned) (n_head / 16));
    mla_attn_wmma2_kernel<<<grid, 256, 0, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
    check("mla_attn_wmma2");
}
#endif

// the row norms take n_embd a multiple of 256 up to 32 x 256 = 8192 (kMaxEmbd); anything else is refused and counted
bool rows_shape_ok(const char* what, int n_embd) {
    if (n_embd > 0 && n_embd <= 32 * 256 && n_embd % 256 == 0) return true;
    refused(what, n_embd);
    return false;
}

void head_rows(const float* R, const float* w, float eps, int T, int n_embd, float* h, cudaStream_t s) {
    if (T <= 0) return;
    if (!rows_shape_ok("head_rows", n_embd)) return;
    if (n_embd <= 16 * 256) head_rows_kernel<16><<<T, 256, 0, s>>>(R, w, eps, n_embd, h);
    else head_rows_kernel<32><<<T, 256, 0, s>>>(R, w, eps, n_embd, h);
    check("head_rows");
}

void mtp_in_rows(const float* emb, const float* h, const float* enorm, const float* hnorm, float eps, int T, int n_embd,
                 void* out16, cudaStream_t s) {
    if (T <= 0) return;
    if (!rows_shape_ok("mtp_in_rows", n_embd)) return;
    if (n_embd <= 16 * 256) mtp_in_rows_kernel<16><<<T, 256, 0, s>>>(emb, h, enorm, hnorm, eps, n_embd, (__half*) out16);
    else mtp_in_rows_kernel<32><<<T, 256, 0, s>>>(emb, h, enorm, hnorm, eps, n_embd, (__half*) out16);
    check("mtp_in_rows");
}

void rms_rows(const float* in, const float* w, float eps, int T, int n_embd, float* x, void* x16, cudaStream_t s) {
    if (T <= 0) return;
    if (!rows_shape_ok("rms_rows", n_embd)) return;
    if (n_embd <= 16 * 256) rms_rows_kernel<16><<<T, 256, 0, s>>>(in, w, eps, n_embd, x, (__half*) x16);
    else rms_rows_kernel<32><<<T, 256, 0, s>>>(in, w, eps, n_embd, x, (__half*) x16);
    check("rms_rows");
}

void route(const float* logits, const float* bias, int n_expert, int k, float w_scale, bool norm_w, int T, int* ids,
           float* w, cudaStream_t s) {
    if (T <= 0) return;
#ifdef STRATA_USE_MUSA
    if (n_expert <= 288 && k >= 1 && k <= 8) {
        route_warp_musa_kernel<<<(unsigned) ((T + 7) / 8), 256, 0, s>>>(
            logits, bias, T, n_expert, k, w_scale, norm_w ? 1 : 0, ids, w);
    } else
#endif
    route_kernel<<<T, 256, 0, s>>>(logits, bias, n_expert, k, w_scale, norm_w ? 1 : 0, ids, w);
    check("route");
}

__global__ void copy_i32_kernel(const int* __restrict__ src, int* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

void copy_i32(const int* src, int* dst, int n, cudaStream_t s) {
    if (n <= 0) return;
    copy_i32_kernel<<<nblk(n), 256, 0, s>>>(src, dst, n);
    check("copy_i32");
}

void expert_count(const int* ids, int n, int n_expert, int* counts, int* rank, cudaStream_t s) {
#ifdef STRATA_USE_MUSA
    if (n > 0 && (n & 3) == 0 && (((uintptr_t) ids) & 15u) == 0) {
        expert_count_vec4_musa_kernel<<<n_expert, 256, 0, s>>>(ids, n, counts, rank);
    } else
#endif
    expert_count_kernel<<<n_expert, 256, 0, s>>>(ids, n, counts, rank);
    check("expert_count");
}

void expert_scatter(const int* ids, const int* rank, const int* base, int n, int k, int* row_tok, int* pos,
                    cudaStream_t s) {
    if (n <= 0) return;
    expert_scatter_kernel<<<nblk(n), 256, 0, s>>>(ids, rank, base, n, k, row_tok, pos);
    check("expert_scatter");
}

void swiglu_rows(const float* gu, float* h, int rows, int n_ff, float limit, cudaStream_t s, int ld_h) {
    if (rows <= 0) return;
    swiglu_rows_kernel<<<nblk((int64_t) rows * n_ff), 256, 0, s>>>(gu, h, rows, n_ff, ld_h > 0 ? ld_h : n_ff, limit);
    check("swiglu_rows");
}

void swiglu_rows_h16(const float* gu, void* h16, int rows, int n_ff, float limit, cudaStream_t s, int ld_h) {
    if (rows <= 0) return;
    swiglu_rows_h16_kernel<<<nblk((int64_t) rows * n_ff), 256, 0, s>>>(gu, (uint16_t*) h16, rows, n_ff,
                                                                       ld_h > 0 ? ld_h : n_ff, limit);
    check("swiglu_rows_h16");
}

void swiglu_f16(const float* gate, const float* up, void* h16, int64_t n, float limit, cudaStream_t s) {
    if (n <= 0) return;
#ifdef STRATA_USE_MUSA
    if ((n & 3) == 0 && (((uintptr_t) gate) & 15u) == 0 && (((uintptr_t) up) & 15u) == 0 && (((uintptr_t) h16) & 7u) == 0) {
        swiglu_f16_vec4_kernel<<<nblk(n >> 2), 256, 0, s>>>((const float4*) gate, (const float4*) up, (uint2*) h16, n >> 2, limit);
        check("swiglu_f16");
        return;
    }
#endif
    swiglu_f16_kernel<<<nblk(n), 256, 0, s>>>(gate, up, (__half*) h16, n, limit);
    check("swiglu_f16");
}

void moe_combine_add(const float* out, int base, int lo, int hi, const int* pos, const float* w, int T, int k, int n_embd,
                     float* ffn, cudaStream_t s) {
    if (T <= 0 || hi <= lo) return;
    moe_combine_add_kernel<<<T, 256, 0, s>>>(out, base, lo, hi, pos, w, k, n_embd, ffn);
    check("moe_combine_add");
}

void moe_combine(const float* out, const int* pos, const float* w, const float* sh, int T, int k, int n_embd,
                 float* ffn, cudaStream_t s) {
    if (T <= 0) return;
    moe_combine_kernel<<<T, 256, 0, s>>>(out, pos, w, sh, k, n_embd, ffn);
    check("moe_combine");
}

}  // namespace strata::kernels::glmb
