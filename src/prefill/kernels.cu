// src/prefill/kernels.cu - see include/strata/prefill/kernels.hpp.
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/prefill/failure.hpp"
#include "strata/prefill/gemm.hpp"
#if defined(STRATA_USE_MUSA)
#include <mma.h>
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill {
namespace {

constexpr int N = 2560, HC = 4, D = N * HC, LR = 320;
constexpr int S = 128, HK = 16, HV = 48, C = 10240;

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
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
// block-wide sum for blockDim.x <= 1024, result broadcast
__device__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
// A failed launch (an allocation, most of the time) ends this request, not the process: the reason is thrown and
// the caller turns it into an error for the request (include/strata/prefill/failure.hpp).
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill %s: %s\n", what, cudaGetErrorString(e));
        strata::prefill::fail(std::string("prefill ") + what + ": " + cudaGetErrorString(e));
    }
}
unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

// ---------------------------------------------------------------- hyper-connection
__global__ void gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                               float* __restrict__ xn, uint16_t* __restrict__ xn16) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        xn[row * N + d] = v;
        xn16[row * N + d] = bf(v);
    }
}
// F-1: the row scale only (and the BF16 image); gr_mix_r_kernel recomputes r * rs * w itself, in the same order,
// so the FP32 copy of the normalized rows (T x 10240 floats) is neither written nor read
__global__ void gr_norm_rs_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                                  float* __restrict__ rs_out, uint16_t* __restrict__ xn16) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    for (int d = threadIdx.x; d < N; d += blockDim.x) xn16[row * N + d] = bf(r[d] * rs * w[c * N + d]);
}
__global__ void __launch_bounds__(256) gr_mix_r_kernel(const float* __restrict__ R, const float* __restrict__ rs,
                                                       const float* __restrict__ w, const float* __restrict__ g,
                                                       float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                                       int64_t T, uint16_t* __restrict__ mixed_h) {
    // Vectorized: 4 consecutive d per thread, float4 loads of R / gated / w and packed uint2 stores of the bf16 and
    // half images.  The arithmetic per element is unchanged ((R * rs) * w, then fmaf(x, sigm(g), s), then / HC and
    // the same bf / __float2half_rn conversions), so the outputs are bit-identical to the scalar kernel.
    const int64_t i4 = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i4 >= T * N) return;
    const int64_t t = i4 / N, d = i4 % N;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float rsc = rs[t * HC + c];
        const float4 rr = *reinterpret_cast<const float4*>(R + j);
        const float4 gg = *reinterpret_cast<const float4*>(g + j);
        const float4 ww = *reinterpret_cast<const float4*>(w + c * N + d);
        s.x = fmaf(rr.x * rsc * ww.x, sigm(gg.x), s.x);
        s.y = fmaf(rr.y * rsc * ww.y, sigm(gg.y), s.y);
        s.z = fmaf(rr.z * rsc * ww.z, sigm(gg.z), s.z);
        s.w = fmaf(rr.w * rsc * ww.w, sigm(gg.w), s.w);
    }
    s.x /= (float) HC;
    s.y /= (float) HC;
    s.z /= (float) HC;
    s.w /= (float) HC;
    if (mixed) *reinterpret_cast<float4*>(mixed + i4) = s;
    if (mixed16) {
        const uint32_t a = (uint32_t) bf(s.x) | ((uint32_t) bf(s.y) << 16);
        const uint32_t b = (uint32_t) bf(s.z) | ((uint32_t) bf(s.w) << 16);
        *reinterpret_cast<uint2*>(mixed16 + i4) = make_uint2(a, b);
    }
    if (mixed_h) {
        const __half2 h0 = __floats2half2_rn(s.x, s.y);
        const __half2 h1 = __floats2half2_rn(s.z, s.w);
        *reinterpret_cast<uint2*>(mixed_h + i4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}
// F-2: gr_write_kernel for one row (t, c), then gr_norm_rs_kernel's reduction over it with the next half's norm
// weights - the same thread-to-element mapping (256 threads, stride 256) and block_sum, so rs and the BF16 image are
// the same bits, and R is not read back
constexpr int GRW_PER = (N + 255) / 256;
__global__ void __launch_bounds__(256) gr_write_norm_rs_kernel(float* __restrict__ R, const float* __restrict__ bo,
                                                               const float* __restrict__ inj, int64_t inj_ld,
                                                               const float* __restrict__ w, float eps,
                                                               float* __restrict__ rs_out, uint16_t* __restrict__ xn16) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    float* r = R + row * N;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    float v[GRW_PER];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float x = fmaf(bo[t * N + d], sc, r[d]);
        r[d] = x;
        v[k] = x;
        ss += x * x;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) xn16[row * N + d] = bf(v[k] * rs * w[c * N + d]);
}
__global__ void gr_silu_kernel(const float* __restrict__ lo, uint16_t* __restrict__ lo16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] / (float) HC;
    lo16[i] = bf(x / (1.0f + __expf(-x)));
}
__global__ void gr_mix_kernel(const float* __restrict__ xn, const float* __restrict__ g, float* __restrict__ mixed,
                              uint16_t* __restrict__ mixed16, int64_t T, uint16_t* __restrict__ mixed_h) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        s = fmaf(xn[j], sigm(g[j]), s);
    }
    s /= (float) HC;
    mixed[i] = s;
    if (mixed16) mixed16[i] = bf(s);
    if (mixed_h) mixed_h[i] = hf(s);
}
__global__ void gr_write_kernel(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                                int64_t inj_ld, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    R[i] = fmaf(bo[t * N + d], 2.0f * sigm(inj[t * inj_ld + c] / (float) HC), R[i]);
}
__global__ void gr_broadcast_kernel(const float* __restrict__ e, float* __restrict__ R, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % N;
    R[i] = e[t * N + d];
}

// ---------------------------------------------------------------- GDN
__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                 int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = sigm(ab[t * 2 * HV + HV + h]);
}
// one thread per channel, walks the chunk; then a second kernel normalises
__global__ void gdn_conv_kernel(float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                                float* __restrict__ h, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    hist[c * 3] = v0; hist[c * 3 + 1] = v1; hist[c * 3 + 2] = v2;
}
// C-3: the same 4-tap causal conv, tiled over tokens: thread (c, tile) reads its tile's 3 predecessors from the
// chunk (or the history before it) instead of carrying them - the conv reads inputs, not its own outputs, so the
// tiles are independent. The same expression per element (so the same bits); the history is written afterwards.
constexpr int CONV_TILE = 64;
__global__ void gdn_conv_tiled_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                      const float* __restrict__ w, float* __restrict__ h, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}
__global__ void gdn_l2_kernel(float* __restrict__ h, float eps) {
    // block (t, head) over the 32 q/k heads, 128 threads
    const int64_t t = blockIdx.y;
    const int head = blockIdx.x;
    float* x = h + t * C + head * S;
    const float v = x[threadIdx.x];
    float sq = warp_sum(v * v);
    __shared__ float part[4];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    x[threadIdx.x] = v * rsqrtf(ss + eps);
}
constexpr int RG = 4, RPG = S / RG;
__global__ void __launch_bounds__(S * RG) gdn_rec_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                         const float* __restrict__ gate,
                                                         const float* __restrict__ beta, const float* __restrict__ z,
                                                         const float* __restrict__ gamma, float eps,
                                                         float* __restrict__ y, uint16_t* __restrict__ y16, int64_t T) {
    (void) T;
    __shared__ float sk[S], sq[S], red[RG][S], wsum[16];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    const float g_col = gamma[col];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sp = 0.0f;
        if (rg == 0) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
            sp = oc * oc;
        }
        sp = warp_sum(sp);
        if ((tid & 31) == 0) wsum[tid >> 5] = sp;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float v = oc * rsqrtf(ss / (float) S + eps) * g_col * sigm(z[t * HV * S + head * S + col]);
            y[t * HV * S + head * S + col] = v;
            y16[t * HV * S + head * S + col] = hf(v);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

// D-2: the recurrence with the value columns split over 4 blocks per head (4x the blocks of the kernel above, a
// quarter of its threads per __syncthreads), and the output norm - the only step that couples the head's columns -
// in its own kernel. Per column the same arithmetic in the same order (the 4 row-group partial sums added as
// red[0] + red[1] + red[2] + red[3]; the norm's warp sums over the same 32-column warps): the same bits.
constexpr int CB = 32, NCB = S / CB;
__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                const float* __restrict__ gate,
                                                                const float* __restrict__ beta,
                                                                float* __restrict__ oc_out, int64_t T) {
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[t * HV * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}
__global__ void __launch_bounds__(S) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                         float eps, float* __restrict__ y, uint16_t* __restrict__ y16) {
    __shared__ float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * HV * S + (size_t) head * S + col;
    const float oc = y[at];
    float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float v = oc * rsqrtf(ss / (float) S + eps) * gamma[col] * sigm(z[t * HV * S + head * S + col]);
    y[at] = v;
    y16[at] = hf(v);
}

// ---------------------------------------------------------------- MoE
template <int REG>
__global__ void route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wout,
                             int64_t T) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * (REG * 32);
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) mx = fmaxf(mx, v[i]);
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float rcp = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] *= rcp; if (isnan(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31) == lane) { v[ex / 32] = -INFINITY; selected_sum += best; }
        if (lane == 0) ids[t * 10 + rank] = ex;
        if (rank == lane) selected = best;
    }
    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < 10) wout[t * 10 + lane] = selected / selected_sum;
}
// Strata blob: gate/up codes [1280][640 B], down codes [2560][160 B], gate/up scales [1280][40] f16, down scales [2560][10] f16
template <bool HALF>
__global__ void blob_dequant_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu16,
                                    uint16_t* __restrict__ d16) {
    constexpr size_t O_D_CODES = (size_t) 1280 * 640, O_GU_SC = O_D_CODES + (size_t) 2560 * 160,
                     O_D_SC = O_GU_SC + (size_t) 1280 * 40 * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one thread per 4 weights (one code byte)
    const int64_t n_gu = 1280LL * 640, n_d = 2560LL * 160;
    if (i < n_gu) {
        const int64_t row = i / 640, byte = i % 640;
        const uint8_t c = blob[row * 640 + byte];
        const uint8_t* sp = blob + O_GU_SC + (size_t) (row * 40 + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = gu16 + row * 2560 + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / 160, byte = j % 160;
        const uint8_t c = blob[O_D_CODES + row * 160 + byte];
        const uint8_t* sp = blob + O_D_SC + (size_t) (row * 10 + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = d16 + row * 640 + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    }
}
__global__ void swiglu_il_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 640) return;
    const int64_t r = i / 640, k = i % 640;
    const float g = gu[r * 1280 + 2 * k], u = gu[r * 1280 + 2 * k + 1];
    h16[i] = hf(g / (1.0f + __expf(-g)) * u);
}
__global__ void moe_pad_f16_kernel(const uint4* __restrict__ X, uint4* __restrict__ Xpad, MoeBatchSpan span,
                                   int max_ne, int K_vec) {
    const int b = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ne = span.cnt[b];
    if (idx >= ne * K_vec) return;
    const int r = idx / K_vec;
    const int c = idx - r * K_vec;
    const int o0 = span.off[b];
    Xpad[((size_t) b * max_ne + r) * K_vec + c] = X[(size_t) (o0 + r) * K_vec + c];
}
__global__ void __launch_bounds__(256) moe_gather_pad_f16_kernel(
    const uint4* __restrict__ X_tok, const int32_t* __restrict__ src_dev, uint4* __restrict__ Xpad,
    MoeBatchSpan span, int max_ne, int K_vec) {
    const int r = blockIdx.x, b = blockIdx.y;
    if (r >= span.cnt[b]) return;
    const int tok = __ldg(src_dev + span.off[b] + r);
    const uint4* src = X_tok + (size_t) tok * K_vec;
    uint4* dst = Xpad + ((size_t) b * max_ne + r) * K_vec;
    for (int c = threadIdx.x; c < K_vec; c += 256) dst[c] = __ldg(src + c);
}
__global__ void __launch_bounds__(256) moe_swiglu_il_batched_kernel(
    const float4* __restrict__ gu4, __half2* __restrict__ h2, MoeBatchSpan span, int max_ne) {
    const int r = blockIdx.x, b = blockIdx.y;
    if (r >= span.cnt[b]) return;
    const size_t row = (size_t) b * max_ne + r;
    const float4* src = gu4 + row * 320;
    __half2* dst = h2 + row * 320;
    for (int c = threadIdx.x; c < 320; c += 256) {
        const float4 v = __ldg(src + c);
        const float o0 = (v.x / (1.0f + __expf(-v.x))) * v.y;
        const float o1 = (v.z / (1.0f + __expf(-v.z))) * v.w;
        dst[c] = __floats2half2_rn(o0, o1);
    }
}
__global__ void __launch_bounds__(256) moe_unpad_f32_kernel(
    const float4* __restrict__ Dpad, float4* __restrict__ D, MoeBatchSpan span, int max_ne, int N_vec) {
    const int r = blockIdx.x, b = blockIdx.y;
    if (r >= span.cnt[b]) return;
    const float4* src = Dpad + ((size_t) b * max_ne + r) * N_vec;
    float4* dst = D + (size_t) (span.off[b] + r) * N_vec;
    for (int c = threadIdx.x; c < N_vec; c += 256) dst[c] = __ldg(src + c);
}
__global__ void swiglu_split_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 640) return;
    const int64_t r = i / 640, k = i % 640;
    const float g = gu[r * 1280 + k], u = gu[r * 1280 + 640 + k];
    h16[i] = hf(g / (1.0f + __expf(-g)) * u);
}
__global__ void swiglu_pair_kernel(const float* __restrict__ g, const float* __restrict__ u, uint16_t* __restrict__ h16,
                                   int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 640) return;
    const float a = g[i];
    h16[i] = hf(a / (1.0f + __expf(-a)) * u[i]);
}
__global__ void gather_rows16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src,
                                     uint16_t* __restrict__ dst, int64_t n, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one uint4 (8 bf16)
    const int64_t per = width / 8;
    if (i >= n * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<uint4*>(dst)[r * per + j] = reinterpret_cast<const uint4*>(x)[(int64_t) src[r] * per + j];
}
__global__ void __launch_bounds__(256) moe_combine_kernel(
    const float4* __restrict__ Dm4, const int32_t* __restrict__ slot, const float* __restrict__ w,
    const float4* __restrict__ shared4, const float* __restrict__ sg, float4* __restrict__ bo4, int64_t T) {
    const int64_t t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    __shared__ int32_t s_slot[10];
    __shared__ float s_w[10];
    __shared__ float s_sg;
    if (tid < 10) {
        s_slot[tid] = __ldg(slot + t * 10 + tid);
        s_w[tid] = __ldg(w + t * 10 + tid);
    }
    if (tid == 0) s_sg = sigm(__ldg(sg + t));
    __syncthreads();
    constexpr int64_t N4 = N / 4;
    const float sgv = s_sg;
    for (int d = tid; d < N4; d += 256) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < 10; ++k) {
            const float wk = s_w[k];
            const float4 v = __ldg(Dm4 + (int64_t) s_slot[k] * N4 + d);
            acc.x = fmaf(wk, v.x, acc.x);
            acc.y = fmaf(wk, v.y, acc.y);
            acc.z = fmaf(wk, v.z, acc.z);
            acc.w = fmaf(wk, v.w, acc.w);
        }
        const float4 sh = __ldg(shared4 + t * N4 + d);
        acc.x = fmaf(sgv, sh.x, acc.x);
        acc.y = fmaf(sgv, sh.y, acc.y);
        acc.z = fmaf(sgv, sh.z, acc.z);
        acc.w = fmaf(sgv, sh.w, acc.w);
        bo4[t * N4 + d] = acc;
    }
}

// ---------------------------------------------------------------- QSA helpers
__global__ void rms_rows_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t cols, int64_t ld, float eps) {
    __shared__ float sh[32];
    float* r = x + (int64_t) blockIdx.x * ld;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss += r[c] * r[c];
    const float s = rsqrtf(block_sum(ss, sh) / (float) cols + eps);
    __syncthreads();
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) r[c] = s * r[c] * w[c];
}
// 8 rows (one warp each) per 256-thread block: a 32-thread block per row ran 122,880 blocks at 32 warps/SM (74 GB/s);
// this is the same arithmetic and the same address per lane, with 8x the rows in flight per block.
__global__ void rope_kernel(float* __restrict__ x, int64_t nrows, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
                            float theta_scale, const int32_t* __restrict__ mtab) {
    const int64_t row = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);   // t * heads + h
    const int pair = threadIdx.x & 31;                                     // 0..31
    if (row >= nrows) return;
    const int64_t t = row / heads, h = row - t * heads;
    float* p = x + t * ld + h * dim;
    const float theta = (float) strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
    const float c = cosf(theta), s = sinf(theta);
    const float a = p[pair], b = p[pair + 32];
    p[pair] = a * c - b * s;
    p[pair + 32] = a * s + b * c;
}
__global__ void split_q_kernel(const float* __restrict__ qf, float* __restrict__ q, int64_t T) {
    const int d = threadIdx.x;
    for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
        const int64_t h = blockIdx.y;
        q[t * 6144 + h * 256 + d] = qf[t * 12288 + h * 512 + d];
    }
}
__global__ void gate_attn_kernel(const float* __restrict__ a, const float* __restrict__ qf, uint16_t* __restrict__ o16,
                                 int64_t T) {
    const int d = threadIdx.x;
    for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
        const int64_t h = blockIdx.y;
        const int64_t i = t * 6144 + h * 256 + d;
        o16[i] = hf(a[i] * (1.0f / (1.0f + expf(-qf[t * 12288 + h * 512 + 256 + d]))));
    }
}

// one block per (token, kv head, 64-value group); 64 threads. KV streaming: the pool page only if the block is
// resident (table >= 0), and the host copy and the prompt path's staging pool (both identity layout) when given.
__global__ void kv_append_kernel(const float* __restrict__ K, const float* __restrict__ V, int64_t pos0,
                                 const int32_t* __restrict__ table, int64_t page_size, uint16_t* k_pool,
                                 uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                 strata::kernels::KvHostPools host, strata::kernels::KvHostPools stage) {
    const int64_t t = blockIdx.x;
    const int kvh = blockIdx.y, g = blockIdx.z >> 1;
    const bool is_v = (blockIdx.z & 1) != 0;
    const int d = g * 64 + threadIdx.x;
    const float x = (is_v ? V : K)[t * 512 + kvh * 256 + d];
    const int64_t pos = pos0 + t;
    const int64_t page = table[pos / page_size];
    const int64_t row = (page * 2 + kvh) * page_size + pos % page_size;
    const int64_t row_id = ((pos / page_size) * 2 + kvh) * page_size + pos % page_size;
    if (k_pool != nullptr) {
        const uint16_t h = hf(x);
        if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = h;
        if (host.k_pool != nullptr) (is_v ? host.v_pool : host.k_pool)[row_id * 256 + d] = h;
        if (stage.k_pool != nullptr) (is_v ? stage.v_pool : stage.k_pool)[row_id * 256 + d] = h;
        return;
    }
    float a = warp_max(fabsf(x));
    __shared__ float wm[2];
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(wm[0], wm[1]);
    const uint16_t sb = hf(amax / 127.0f);
    const float sf = __half2float(__ushort_as_half(sb));
    int q = 0;
    if (sf > 0.0f) { q = __float2int_rn(x / sf); q = q < -127 ? -127 : (q > 127 ? 127 : q); }
    if (page >= 0) {
        (is_v ? v_q : k_q)[row * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = sb;
    }
    if (host.k_q != nullptr) {
        (is_v ? host.v_q : host.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? host.v_scale : host.k_scale)[row_id * 4 + g] = sb;
    }
    if (stage.k_q != nullptr) {
        (is_v ? stage.v_q : stage.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? stage.v_scale : stage.k_scale)[row_id * 4 + g] = sb;
    }
}
__global__ void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = hf(x[i]);
}
__global__ void round_f16_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __half2float(__float2half_rn(x[i]));
}
__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = bf(x[i]);
}


#if defined(STRATA_USE_MUSA)
constexpr int WY_L = 32;

__global__ void __launch_bounds__(128) wy_pack_qk32_kernel(
    const float* __restrict__ h, __half* __restrict__ Q_pk, __half* __restrict__ K_pk, int64_t T, int NC) {
    const int ci = blockIdx.x, qh = blockIdx.y, tid = threadIdx.x;
    const int64_t t0 = (int64_t) ci * WY_L;
    const int nt = (T - t0) < WY_L ? (int) (T - t0) : WY_L;
    const int r_in = tid >> 4, c_vec = tid & 15;
    const size_t base = ((size_t) qh * NC + ci) * WY_L * S;
    for (int r0 = 0; r0 < WY_L; r0 += 8) {
        const int r = r0 + r_in;
        uint4 qv = make_uint4(0, 0, 0, 0), kv = make_uint4(0, 0, 0, 0);
        if (r < nt) {
            const float* ht = h + (t0 + r) * C;
            const float4 q0 = __ldg(reinterpret_cast<const float4*>(ht + qh * S + c_vec * 8));
            const float4 q1 = __ldg(reinterpret_cast<const float4*>(ht + qh * S + c_vec * 8 + 4));
            const float4 k0 = __ldg(reinterpret_cast<const float4*>(ht + HK * S + qh * S + c_vec * 8));
            const float4 k1 = __ldg(reinterpret_cast<const float4*>(ht + HK * S + qh * S + c_vec * 8 + 4));
            __half2* qh2 = reinterpret_cast<__half2*>(&qv);
            qh2[0] = __floats2half2_rn(q0.x, q0.y); qh2[1] = __floats2half2_rn(q0.z, q0.w);
            qh2[2] = __floats2half2_rn(q1.x, q1.y); qh2[3] = __floats2half2_rn(q1.z, q1.w);
            __half2* kh2 = reinterpret_cast<__half2*>(&kv);
            kh2[0] = __floats2half2_rn(k0.x, k0.y); kh2[1] = __floats2half2_rn(k0.z, k0.w);
            kh2[2] = __floats2half2_rn(k1.x, k1.y); kh2[3] = __floats2half2_rn(k1.z, k1.w);
        }
        *reinterpret_cast<uint4*>(Q_pk + base + (r * S + c_vec * 8)) = qv;
        *reinterpret_cast<uint4*>(K_pk + base + (r * S + c_vec * 8)) = kv;
    }
}

__global__ void __launch_bounds__(128) wy_prep32_kernel(
    const float* __restrict__ h, const float* __restrict__ gate, const float* __restrict__ beta,
    const float* __restrict__ M_raw, const float* __restrict__ A_raw,
    __half* __restrict__ T_out, __half* __restrict__ A_out,
    __half* __restrict__ Kb_out, __half* __restrict__ Vb_out,
    __half* __restrict__ Qs_out, __half* __restrict__ Ks_out,
    float* __restrict__ dec_end, int64_t T, int NC) {
    const int ci = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
    const int subw = tid >> 5, lane = tid & 31;
    const int qh = head % HK;
    const int64_t t0 = (int64_t) ci * WY_L;
    const int nt = (T - t0) < WY_L ? (int) (T - t0) : WY_L;

    __shared__ float sM[32][33], sT[32][33], sG[32], sB[32];
    if (tid < 32) {
        sG[tid] = (tid < nt) ? __ldg(gate + (t0 + tid) * HV + head) : 0.0f;
        sB[tid] = (tid < nt) ? __ldg(beta + (t0 + tid) * HV + head) : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < WY_L; ++i) { acc += sG[i]; sG[i] = acc; }
        dec_end[(size_t) ci * HV + head] = __expf(sG[nt - 1]);
    }
    __syncthreads();

    const size_t qk_off = ((size_t) qh * NC + ci) * 32 * 32;
    const size_t hv_ll_off = ((size_t) ci * HV + head) * 32 * 32;
    {
        const int r = tid >> 2, c0 = (tid & 3) * 8;
        const float4 m0 = __ldg(reinterpret_cast<const float4*>(M_raw + qk_off + r * 32 + c0));
        const float4 m1 = __ldg(reinterpret_cast<const float4*>(M_raw + qk_off + r * 32 + c0 + 4));
        const float4 a0 = __ldg(reinterpret_cast<const float4*>(A_raw + qk_off + r * 32 + c0));
        const float4 a1 = __ldg(reinterpret_cast<const float4*>(A_raw + qk_off + r * 32 + c0 + 4));
        const float mv[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
        const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float gr = sG[r], br = sB[r];
        uint4 aout_u; __half2* ah2 = reinterpret_cast<__half2*>(&aout_u); float af[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = c0 + j;
            const float dec = (r >= c && r < nt && c < nt) ? __expf(gr - sG[c]) : 0.0f;
            af[j] = (r >= c && r < nt && c < nt) ? (av[j] * dec) : 0.0f;
            sM[r][c] = (r > c && r < nt && c < nt) ? (mv[j] * br * dec) : 0.0f;
            sT[r][c] = (r == c) ? 1.0f : 0.0f;
        }
        ah2[0] = __floats2half2_rn(af[0], af[1]); ah2[1] = __floats2half2_rn(af[2], af[3]);
        ah2[2] = __floats2half2_rn(af[4], af[5]); ah2[3] = __floats2half2_rn(af[6], af[7]);
        *reinterpret_cast<uint4*>(A_out + hv_ll_off + r * 32 + c0) = aout_u;
    }
    __syncthreads();

    for (int r = 1; r < 16; ++r) {
        if (subw < 2 && lane < r) {
            const int off = subw * 16, c = off + lane;
            float sum = 0.0f;
            for (int k = lane; k < r; ++k) sum = fmaf(sM[off + r][off + k], sT[off + k][c], sum);
            sT[off + r][c] = -sum;
        }
        __syncthreads();
    }
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = pass * 128 + tid, r = idx >> 4, c = idx & 15;
        float sum = 0.0f;
        for (int k = c; k < 16; ++k) sum = fmaf(sM[16 + r][k], sT[k][c], sum);
        sM[r][16 + c] = sum;
    }
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = pass * 128 + tid, r = idx >> 4, c = idx & 15;
        float sum = 0.0f;
        for (int k = 0; k <= r; ++k) sum = fmaf(sT[16 + r][16 + k], sM[k][16 + c], sum);
        sT[16 + r][c] = -sum;
    }
    __syncthreads();

    {
        const int r = tid >> 2, c0 = (tid & 3) * 8;
        uint4 tout_u; __half2* th2 = reinterpret_cast<__half2*>(&tout_u);
        th2[0] = __floats2half2_rn(sT[r][c0 + 0], sT[r][c0 + 1]);
        th2[1] = __floats2half2_rn(sT[r][c0 + 2], sT[r][c0 + 3]);
        th2[2] = __floats2half2_rn(sT[r][c0 + 4], sT[r][c0 + 5]);
        th2[3] = __floats2half2_rn(sT[r][c0 + 6], sT[r][c0 + 7]);
        *reinterpret_cast<uint4*>(T_out + hv_ll_off + r * 32 + c0) = tout_u;
    }

    const float g_end = sG[nt - 1];
    const size_t kv_off = ((size_t) ci * HV + head) * WY_L * S;
    const int r_in = tid >> 4, c_vec = tid & 15;
    for (int r0 = 0; r0 < WY_L; r0 += 8) {
        const int r = r0 + r_in;
        uint4 u_kb = make_uint4(0,0,0,0), u_vb = make_uint4(0,0,0,0), u_qs = make_uint4(0,0,0,0), u_ks = make_uint4(0,0,0,0);
        if (r < nt) {
            const float* ht = h + (t0 + r) * C;
            const float br = sB[r], eg = __expf(sG[r]), ek = __expf(g_end - sG[r]);
            const float4 k0 = __ldg(reinterpret_cast<const float4*>(ht + HK * S + qh * S + c_vec * 8));
            const float4 k1 = __ldg(reinterpret_cast<const float4*>(ht + HK * S + qh * S + c_vec * 8 + 4));
            const float4 q0 = __ldg(reinterpret_cast<const float4*>(ht + qh * S + c_vec * 8));
            const float4 q1 = __ldg(reinterpret_cast<const float4*>(ht + qh * S + c_vec * 8 + 4));
            const float4 v0 = __ldg(reinterpret_cast<const float4*>(ht + 2 * HK * S + head * S + c_vec * 8));
            const float4 v1 = __ldg(reinterpret_cast<const float4*>(ht + 2 * HK * S + head * S + c_vec * 8 + 4));
            const float b_eg = br * eg;
            __half2* pkb = reinterpret_cast<__half2*>(&u_kb);
            pkb[0] = __floats2half2_rn(k0.x * b_eg, k0.y * b_eg); pkb[1] = __floats2half2_rn(k0.z * b_eg, k0.w * b_eg);
            pkb[2] = __floats2half2_rn(k1.x * b_eg, k1.y * b_eg); pkb[3] = __floats2half2_rn(k1.z * b_eg, k1.w * b_eg);
            __half2* pvb = reinterpret_cast<__half2*>(&u_vb);
            pvb[0] = __floats2half2_rn(v0.x * br, v0.y * br); pvb[1] = __floats2half2_rn(v0.z * br, v0.w * br);
            pvb[2] = __floats2half2_rn(v1.x * br, v1.y * br); pvb[3] = __floats2half2_rn(v1.z * br, v1.w * br);
            __half2* pqs = reinterpret_cast<__half2*>(&u_qs);
            pqs[0] = __floats2half2_rn(q0.x * eg, q0.y * eg); pqs[1] = __floats2half2_rn(q0.z * eg, q0.w * eg);
            pqs[2] = __floats2half2_rn(q1.x * eg, q1.y * eg); pqs[3] = __floats2half2_rn(q1.z * eg, q1.w * eg);
            __half2* pks = reinterpret_cast<__half2*>(&u_ks);
            pks[0] = __floats2half2_rn(k0.x * ek, k0.y * ek); pks[1] = __floats2half2_rn(k0.z * ek, k0.w * ek);
            pks[2] = __floats2half2_rn(k1.x * ek, k1.y * ek); pks[3] = __floats2half2_rn(k1.z * ek, k1.w * ek);
        }
        const size_t dst = kv_off + r * S + c_vec * 8;
        *reinterpret_cast<uint4*>(Kb_out + dst) = u_kb;
        *reinterpret_cast<uint4*>(Vb_out + dst) = u_vb;
        *reinterpret_cast<uint4*>(Qs_out + dst) = u_qs;
        *reinterpret_cast<uint4*>(Ks_out + dst) = u_ks;
    }
}

__global__ void __launch_bounds__(512, 2) wy_scan_32x32_kernel(
    float* __restrict__ state,
    const __half* __restrict__ W, const __half* __restrict__ U,
    const __half* __restrict__ Qs, const __half* __restrict__ Ks,
    const float* __restrict__ dec_end,
    __half* __restrict__ Delta_out, float* __restrict__ O_inter,
    int64_t T, int NC) {
    using namespace mtmusa::wmma;
    const int head = blockIdx.x, cb = blockIdx.y, tid = threadIdx.x;
    const int wave = tid >> 7, tw = tid & 127;
    const int c0 = cb * 32, r0 = wave * 32;

    __shared__ __half sS[128][32];
    __shared__ __half sW[32][128];
    __shared__ __half sDelta[32][32];
    __shared__ float sPart[4][32][32];

    fragment<accumulator, 32, 32, 16, float> accS;
    const size_t rs = (size_t) HV * S;
    for (int idx = tw; idx < 1024; idx += 128) {
        const int rr = idx >> 5, cc = idx & 31;
        sPart[wave][rr][cc] = state[(size_t) (r0 + rr) * rs + head * S + c0 + cc];
    }
    __syncthreads();
    load_matrix_sync(accS, &sPart[wave][0][0], 32, mem_row_major);

    for (int ci = 0; ci < NC; ++ci) {
        const size_t chunk_off = ((size_t) ci * HV + head) * WY_L * S;
        store_matrix_sync(&sPart[wave][0][0], accS, 32, mem_row_major);
        {
            const uint4* gW = reinterpret_cast<const uint4*>(W + chunk_off);
            uint4* lW = reinterpret_cast<uint4*>(&sW[0][0]);
            lW[tid] = __ldg(gW + tid);
        }
        __syncthreads();
        for (int idx = tw; idx < 512; idx += 128) {
            const int rr = idx >> 4, cc = (idx & 15) * 2;
            *reinterpret_cast<__half2*>(&sS[r0 + rr][cc]) =
                __floats2half2_rn(sPart[wave][rr][cc], sPart[wave][rr][cc + 1]);
        }
        __syncthreads();

        {
            fragment<accumulator, 32, 32, 16, float> fP;
            fill_fragment(fP, 0.0f);
            for (int k = 0; k < 2; ++k) {
                fragment<matrix_a, 32, 32, 16, __half, row_major> fw;
                fragment<matrix_b, 32, 32, 16, __half, row_major> fs;
                load_matrix_sync(fw, &sW[0][r0 + k * 16], 128);
                load_matrix_sync(fs, &sS[r0 + k * 16][0], 32);
                mma_sync(fP, fw, fs, fP);
            }
            store_matrix_sync(&sPart[wave][0][0], fP, 32, mem_row_major);
        }
        __syncthreads();
        {
            const uint4* gQ = reinterpret_cast<const uint4*>(Qs + chunk_off);
            uint4* lQ = reinterpret_cast<uint4*>(&sW[0][0]);
            lQ[tid] = __ldg(gQ + tid);
        }
        {
            const int rr = tid >> 4, cc = (tid & 15) * 2;
            const float p0 = sPart[0][rr][cc] + sPart[1][rr][cc] + sPart[2][rr][cc] + sPart[3][rr][cc];
            const float p1 = sPart[0][rr][cc + 1] + sPart[1][rr][cc + 1] + sPart[2][rr][cc + 1] + sPart[3][rr][cc + 1];
            const __half2 uh2 = __ldg(reinterpret_cast<const __half2*>(U + chunk_off + rr * S + c0 + cc));
            const float2 uf = __half22float2(uh2);
            const __half2 dh2 = __floats2half2_rn(uf.x - p0, uf.y - p1);
            *reinterpret_cast<__half2*>(&sDelta[rr][cc]) = dh2;
            *reinterpret_cast<__half2*>(Delta_out + chunk_off + rr * S + c0 + cc) = dh2;
        }
        __syncthreads();

        {
            fragment<accumulator, 32, 32, 16, float> fO;
            fill_fragment(fO, 0.0f);
            for (int k = 0; k < 2; ++k) {
                fragment<matrix_a, 32, 32, 16, __half, row_major> fq;
                fragment<matrix_b, 32, 32, 16, __half, row_major> fs;
                load_matrix_sync(fq, &sW[0][r0 + k * 16], 128);
                load_matrix_sync(fs, &sS[r0 + k * 16][0], 32);
                mma_sync(fO, fq, fs, fO);
            }
            store_matrix_sync(&sPart[wave][0][0], fO, 32, mem_row_major);
        }
        __syncthreads();
        {
            const uint4* gK = reinterpret_cast<const uint4*>(Ks + chunk_off);
            uint4* lK = reinterpret_cast<uint4*>(&sW[0][0]);
            lK[tid] = __ldg(gK + tid);
        }
        for (int idx = tid; idx < 1024; idx += 512) {
            const int rr = idx >> 5, cc = idx & 31;
            const int64_t t = (int64_t) ci * WY_L + rr;
            if (t < T) {
                O_inter[(t * HV + head) * S + c0 + cc] =
                    sPart[0][rr][cc] + sPart[1][rr][cc] + sPart[2][rr][cc] + sPart[3][rr][cc];
            }
        }
        const float dec = __ldg(dec_end + (size_t) ci * HV + head);
        __syncthreads();

#pragma unroll
        for (int j = 0; j < 8; ++j) accS.x[j] *= dec;
        for (int k = 0; k < 2; ++k) {
            fragment<matrix_a, 32, 32, 16, __half, col_major> fk;
            fragment<matrix_b, 32, 32, 16, __half, row_major> fd;
            load_matrix_sync(fk, &sW[k * 16][r0], 128);
            load_matrix_sync(fd, &sDelta[k * 16][0], 32);
            mma_sync(accS, fk, fd, accS);
        }
        __syncthreads();
    }

    store_matrix_sync(&sPart[wave][0][0], accS, 32, mem_row_major);
    __syncthreads();
    for (int idx = tw; idx < 1024; idx += 128) {
        const int rr = idx >> 5, cc = idx & 31;
        state[(size_t) (r0 + rr) * rs + head * S + c0 + cc] = sPart[wave][rr][cc];
    }
}

__global__ void __launch_bounds__(S) wy_add_out_norm32_kernel(
    const float* __restrict__ O_inter, const float* __restrict__ O_intra,
    const float* __restrict__ z, const float* __restrict__ gamma, float eps,
    float* __restrict__ y, uint16_t* __restrict__ y16, int64_t T) {
    (void) T;
    __shared__ float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const int ci = (int) (t / WY_L), r = (int) (t - (int64_t) ci * WY_L);
    const size_t oi = (t * HV + head) * S + col;
    const size_t oa = (((size_t) ci * HV + head) * WY_L + r) * S + col;
    const float oc = (O_inter[oi] + O_intra[oa]) * rsqrtf((float) S);
    float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float v = oc * rsqrtf(ss / (float) S + eps) * gamma[col] * sigm(z[oi]);
    y[oi] = v;
    y16[oi] = hf(v);
}
#endif  // defined(STRATA_USE_MUSA)

}  // namespace

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host, const strata::kernels::KvHostPools* stage) {
    if (T <= 0) return;
    kv_append_kernel<<<dim3((unsigned) T, 2, 8), 64, 0, (cudaStream_t) stream>>>(
        K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale,
        host ? *host : strata::kernels::KvHostPools{}, stage ? *stage : strata::kernels::KvHostPools{});
    check("kv_append");
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("to_f16");
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    round_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("round_f16");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_bf16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("to_bf16");
}

// Hyper-connection inject: Y[t][c] = sum_d bf16(X[t][d]) * bf16(W[c][d]) for c = 0..3 (D = 10240).
// The BF16 GEMM (T x 4 x 10240) is memory-bound on X (105 MB) and runs at ~0.5 TF in cublas; this one-pass kernel
// reads each X row once (each thread 5 x uint4 = 40 bf16 values), keeps W's 80 KB in L2 and reduces 4 dots per
// token.  The accumulation order differs from cublas, so it is opt-in (MAYA_HC_INJECT_CUSTOM) and needs the token
// stream / ppl check.
__global__ void __launch_bounds__(256) gr_inject_bf16_kernel(const uint16_t* __restrict__ X,
                                                             const uint16_t* __restrict__ W,
                                                             float* __restrict__ Y, int64_t T) {
    const int64_t t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const uint16_t* xr = X + t * D;
    float acc[HC] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < D / (256 * 8); ++k) {   // 5 steps of 8 dims per thread
        const int d = (k * 256 + tid) * 8;
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xr + d));
        const uint32_t xb[4] = {xv.x, xv.y, xv.z, xv.w};
        float xf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xf[2 * i] = __uint_as_float((xb[i] & 0xffffu) << 16);
            xf[2 * i + 1] = __uint_as_float((xb[i] & 0xffff0000u));
        }
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W + c * D + d));
            const uint32_t wb[4] = {wv.x, wv.y, wv.z, wv.w};
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot += xf[2 * i] * __uint_as_float((wb[i] & 0xffffu) << 16);
                dot += xf[2 * i + 1] * __uint_as_float((wb[i] & 0xffff0000u));
            }
            acc[c] += dot;
        }
    }
    __shared__ float sh[8][HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        float v = acc[c];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if ((tid & 31) == 0) sh[tid >> 5][c] = v;
    }
    __syncthreads();
    if (tid == 0) {
        for (int c = 0; c < HC; ++c) {
            float v = 0.f;
            for (int w = 0; w < 8; ++w) v += sh[w][c];
            Y[t * HC + c] = v;
        }
    }
}

void gr_inject_bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, void* stream) {
    if (T <= 0) return;
    gr_inject_bf16_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(X, W, Y, T);
    check("gr_inject_bf16");
}
void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream) {
    gr_norm_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, xn, xn16);
    check("gr_norm");
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream) {
    gr_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, rs, xn16);
    check("gr_norm_rs");
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h) {
    gr_mix_r_kernel<<<blocks_for((T * N + 3) / 4), 256, 0, (cudaStream_t) stream>>>(R, rs, w_norm, gated, mixed,
                                                                                   mixed16, T, mixed_h);
    check("gr_mix_r");
}
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream) {
    gr_write_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, w_norm_next, eps,
                                                                                      rs, xn16);
    check("gr_write_norm_rs");
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream) {
    gr_silu_kernel<<<blocks_for(T * LR), 256, 0, (cudaStream_t) stream>>>(lo, lo16, T * LR);
    check("gr_silu");
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h) {
    gr_mix_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(xn, gated, mixed, mixed16, T, mixed_h);
    check("gr_mix");
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    gr_write_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, T);
    check("gr_write");
}
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    gr_broadcast_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(e, R, T);
    check("gr_broadcast");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    gdn_gates_kernel<<<blocks_for(T * HV), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    static const bool serial = std::getenv("MAYA_GDN_CONV_SERIAL") != nullptr;   // the old walk (A/B)
    if (serial || T <= CONV_TILE) {
        gdn_conv_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, T);
    } else {
        gdn_conv_tiled_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0,
                                (cudaStream_t) stream>>>(history, qkv, conv_w, h, T);
        gdn_conv_hist_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
    }
    gdn_l2_kernel<<<dim3(2 * HK, (unsigned) T), S, 0, (cudaStream_t) stream>>>(h, eps);
    check("gdn_conv");
}
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream) {
    static const bool serial = std::getenv("MAYA_GDN_REC_HEADS") != nullptr;   // the one-block-per-head kernel (A/B)
    if (serial || T <= 0) {
        gdn_rec_kernel<<<HV, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, z, gamma, eps, y, y16, T);
    } else {
        gdn_rec_cols_kernel<<<HV * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16);
    }
    check("gdn_recurrence");
}
namespace {
constexpr size_t wy_align256(size_t x) { return (x + 255) & ~(size_t) 255; }
}  // namespace
size_t gdn_wy_ws_bytes(size_t T) {
#if defined(STRATA_USE_MUSA)
    if (T < 128) return 0;
    const size_t NC = (T + 31) / 32;
    const size_t persist = wy_align256(NC * HV * 4) + wy_align256(NC * HV * 32 * 32 * 2) +
                           wy_align256(NC * HV * 32 * S * 2) + wy_align256(NC * HV * 32 * S * 2);
    const size_t s1 = wy_align256((size_t) HK * NC * 32 * 32 * 4) + wy_align256((size_t) HK * NC * 32 * 32 * 4);
    const size_t s2 = wy_align256(NC * HV * 32 * 32 * 2) + wy_align256(NC * HV * 32 * S * 2) +
                      wy_align256(NC * HV * 32 * S * 2);
    const size_t s3 = wy_align256(NC * HV * 32 * S * 4);
    return persist + s1 + s2 + s3;
#else
    (void) T;
    return 0;
#endif
}
void gdn_recurrence_wy(float* state, const float* h, const float* gate, const float* beta, const float* z,
                       const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, Gemm* gemm,
                       void* wy_ws, size_t wy_ws_bytes, void* stream) {
#if defined(STRATA_USE_MUSA)
    static const bool wy_on = [] {
        const char* v = std::getenv("MAYA_GDN_WY");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (wy_on && T >= 128 && gemm != nullptr && wy_ws != nullptr && wy_ws_bytes >= gdn_wy_ws_bytes((size_t) T)) {
        const int NC = (int) ((T + WY_L - 1) / WY_L);
        uint8_t* p = static_cast<uint8_t*>(wy_ws);
        auto take = [&](size_t bytes) -> uint8_t* {
            uint8_t* r = p;
            p += wy_align256(bytes);
            return r;
        };
        float* dec_end = reinterpret_cast<float*>(take((size_t) NC * HV * 4));
        __half* A_mat = reinterpret_cast<__half*>(take((size_t) NC * HV * 32 * 32 * 2));
        __half* Qs = reinterpret_cast<__half*>(take((size_t) NC * HV * 32 * S * 2));
        __half* Ks = reinterpret_cast<__half*>(take((size_t) NC * HV * 32 * S * 2));
        float* M_raw = reinterpret_cast<float*>(take((size_t) HK * NC * 32 * 32 * 4));
        float* A_raw = reinterpret_cast<float*>(take((size_t) HK * NC * 32 * 32 * 4));

        uint8_t* s1_ptr = p;
        __half* Q_pk = reinterpret_cast<__half*>(s1_ptr);
        __half* K_pk = reinterpret_cast<__half*>(s1_ptr + wy_align256((size_t) HK * NC * 32 * S * 2));

        __half* T_mat = reinterpret_cast<__half*>(s1_ptr);
        __half* Kb = reinterpret_cast<__half*>(s1_ptr + wy_align256((size_t) NC * HV * 32 * 32 * 2));
        __half* Vb = reinterpret_cast<__half*>(s1_ptr + wy_align256((size_t) NC * HV * 32 * 32 * 2) +
                                               wy_align256((size_t) NC * HV * 32 * S * 2));
        __half* Delta_h = reinterpret_cast<__half*>(s1_ptr);

        uint8_t* s2_ptr = s1_ptr + wy_align256((size_t) NC * HV * 32 * 32 * 2) +
                          wy_align256((size_t) NC * HV * 32 * S * 2) +
                          wy_align256((size_t) NC * HV * 32 * S * 2);
        __half* W_h = reinterpret_cast<__half*>(s2_ptr);
        __half* U_h = reinterpret_cast<__half*>(s2_ptr + wy_align256((size_t) NC * HV * 32 * S * 2));
        float* O_intra = reinterpret_cast<float*>(s2_ptr);

        const cudaStream_t cs = (cudaStream_t) stream;
        wy_pack_qk32_kernel<<<dim3((unsigned) NC, (unsigned) HK), 128, 0, cs>>>(h, Q_pk, K_pk, T, NC);
        gemm->strided_batched_f16_gemm(true, false, WY_L, WY_L, S, K_pk, S, (int64_t) WY_L * S,
                                       K_pk, S, (int64_t) WY_L * S, M_raw, WY_L, (int64_t) WY_L * WY_L,
                                       false, HK * NC);
        gemm->strided_batched_f16_gemm(true, false, WY_L, WY_L, S, K_pk, S, (int64_t) WY_L * S,
                                       Q_pk, S, (int64_t) WY_L * S, A_raw, WY_L, (int64_t) WY_L * WY_L,
                                       false, HK * NC);
        wy_prep32_kernel<<<dim3((unsigned) NC, (unsigned) HV), 128, 0, cs>>>(
            h, gate, beta, M_raw, A_raw, T_mat, A_mat, Kb, Vb, Qs, Ks, dec_end, T, NC);
        gemm->strided_batched_f16_gemm(false, false, S, WY_L, WY_L, Kb, S, (int64_t) WY_L * S,
                                       T_mat, WY_L, (int64_t) WY_L * WY_L, W_h, S, (int64_t) WY_L * S,
                                       true, NC * HV);
        gemm->strided_batched_f16_gemm(false, false, S, WY_L, WY_L, Vb, S, (int64_t) WY_L * S,
                                       T_mat, WY_L, (int64_t) WY_L * WY_L, U_h, S, (int64_t) WY_L * S,
                                       true, NC * HV);
        wy_scan_32x32_kernel<<<dim3((unsigned) HV, 4), 512, 0, cs>>>(
            state, W_h, U_h, Qs, Ks, dec_end, Delta_h, y, T, NC);
        gemm->strided_batched_f16_gemm(false, false, S, WY_L, WY_L, Delta_h, S, (int64_t) WY_L * S,
                                       A_mat, WY_L, (int64_t) WY_L * WY_L, O_intra, S, (int64_t) WY_L * S,
                                       false, NC * HV);
        wy_add_out_norm32_kernel<<<dim3((unsigned) T, (unsigned) HV), S, 0, cs>>>(
            y, O_intra, z, gamma, eps, y, y16, T);
        check("gdn_recurrence_wy");
        return;
    }
#endif
    (void) gemm;
    (void) wy_ws;
    (void) wy_ws_bytes;
    gdn_recurrence(state, h, gate, beta, z, gamma, eps, y, y16, T, stream);
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream) {
    if (n_expert == 512)
        route_kernel<16><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 256)
        route_kernel<8><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else
        strata::kernels::router_top10(logits, (int) T, (int) n_expert, 10, ids, weights, stream);
    check("route");
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    blob_dequant_kernel<false><<<blocks_for(1280LL * 640 + 2560LL * 160), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant");
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    blob_dequant_kernel<true><<<blocks_for(1280LL * 640 + 2560LL * 160), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant_f16");
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    swiglu_il_kernel<<<blocks_for(n * 640), 256, 0, (cudaStream_t) stream>>>(gu, h16, n);
    check("swiglu_interleaved");
}
void moe_pad_f16(const uint16_t* X, uint16_t* Xpad, const MoeBatchSpan& span, int B, int max_ne, int K, void* stream) {
    if (B <= 0 || max_ne <= 0) return;
    const int kv = K / 8;
    const unsigned gx = (unsigned) ((max_ne * kv + 255) / 256);
    moe_pad_f16_kernel<<<dim3(gx, (unsigned) B), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint4*>(X), reinterpret_cast<uint4*>(Xpad), span, max_ne, kv);
    check("moe_pad_f16");
}
void moe_gather_pad_f16(const uint16_t* X_tok, const int32_t* src_dev, uint16_t* Xpad, const MoeBatchSpan& span,
                        int B, int max_ne, int K, void* stream) {
    if (B <= 0 || max_ne <= 0) return;
    moe_gather_pad_f16_kernel<<<dim3((unsigned) max_ne, (unsigned) B), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint4*>(X_tok), src_dev, reinterpret_cast<uint4*>(Xpad), span, max_ne, K / 8);
    check("moe_gather_pad_f16");
}
void moe_swiglu_il_batched(const float* gu, uint16_t* h16, const MoeBatchSpan& span, int B, int max_ne, void* stream) {
    if (B <= 0 || max_ne <= 0) return;
    moe_swiglu_il_batched_kernel<<<dim3((unsigned) max_ne, (unsigned) B), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(gu), reinterpret_cast<__half2*>(h16), span, max_ne);
    check("moe_swiglu_il_batched");
}
void moe_unpad_f32(const float* Dpad, float* D, const MoeBatchSpan& span, int B, int max_ne, int N_dim, void* stream) {
    if (B <= 0 || max_ne <= 0) return;
    moe_unpad_f32_kernel<<<dim3((unsigned) max_ne, (unsigned) B), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(Dpad), reinterpret_cast<float4*>(D), span, max_ne, N_dim / 4);
    check("moe_unpad_f32");
}
void swiglu_split(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    swiglu_split_kernel<<<blocks_for(n * 640), 256, 0, (cudaStream_t) stream>>>(gu, h16, n);
    check("swiglu_split");
}
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream) {
    swiglu_pair_kernel<<<blocks_for(n * 640), 256, 0, (cudaStream_t) stream>>>(g, u, h16, n);
    check("swiglu_pair");
}
namespace {
__global__ void copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 255) / 256;
    copy_i32_kernel<<<(unsigned) (b < 256 ? b : 256), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("copy_i32");
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    gather_rows16_kernel<<<blocks_for(n * (width / 8)), 256, 0, (cudaStream_t) stream>>>(x16, src, dst16, n, width);
    check("gather_rows16");
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream) {
    if (T <= 0) return;
    moe_combine_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(Dm), slot, w, reinterpret_cast<const float4*>(shared), sg,
        reinterpret_cast<float4*>(bo), T);
    check("moe_combine");
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0) return;
    rms_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, w, cols, ld, eps);
    check("rms_rows");
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, float freq_base, void* stream) {
    const float theta_scale = powf(freq_base, -2.0f / 64.0f);
    rope_kernel<<<(unsigned) ((T * heads + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, T * heads, heads, dim, ld, pos0,
                                                                                  theta_scale, strata::kernels::mrope_table());
    check("rope");
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    split_q_kernel<<<dim3((unsigned) (T < 32768 ? T : 32768), 24), 256, 0, (cudaStream_t) stream>>>(q_full, q, T);
    check("split_q");
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream) {
    gate_attn_kernel<<<dim3((unsigned) (T < 32768 ? T : 32768), 24), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out16, T);
    check("gate_attn");
}

}  // namespace strata::prefill
