// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int N = 2560;         // n_embd
constexpr int HC = 4;           // streams
constexpr int D = N * HC;       // 10240
constexpr int LR = 320;         // hc_lr
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int DOWN_BLOCKS = LR / WARPS;          // 40 blocks of 8 rows; one more for the inject rows
constexpr int UP_COLS = 32;                      // columns d per `up` block (x 4 streams = 128 rows)
constexpr int UP_BLOCKS = N / UP_COLS;           // 80

// The width argument is not optional on MUSA: its physical warp is 128 lanes, so a shuffle without one
// crosses the four 32-lane sub-warps this 256-thread block is laid out over, and every warp's partial sum
// comes back mixed with three other warps'.  (The GDN and flash-attention kernels pass 32 for this reason.)
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// 8 bf16 packed in a uint4 against 8 floats.
__device__ __forceinline__ float dot8(const uint4 w, const float* x) {
    float acc = 0.0f;
    const uint32_t v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc = fmaf(__uint_as_float(v[j] << 16), x[2 * j], acc);
        acc = fmaf(__uint_as_float(v[j] & 0xffff0000u), x[2 * j + 1], acc);
    }
    return acc;
}

__global__ void __launch_bounds__(THREADS) gr_down_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float xn[D];
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // 1. R' * w_norm into shared memory, and the per-stream sums of squares of R'.
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        if (blockIdx.x == 0) a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
    __syncthreads();
    // 2. one warp per output row: 10240 bf16 = 1280 chunks of 8, 40 per lane.
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    if (inject_block && (a.w_inject == nullptr || warp >= HC)) return;
    const uint16_t* wrow = (inject_block ? a.w_inject : a.w_down) + (size_t) row * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float acc = 0.0f;
#pragma unroll 4
    for (int j = lane; j < D / 8; j += 32) acc += dot8(__ldg(w4 + j), xn + j * 8);
    acc = warp_sum(acc);
    if (lane != 0) return;
    if (inject_block) {
        a.inject_out[row] = acc;
    } else {
        const float x = acc / (float) HC;
        a.lo[row] = x / (1.0f + __expf(-x));
    }
}

__global__ void __launch_bounds__(THREADS) gr_up_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float lo[LR];
    __shared__ float g[HC][UP_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP_COLS;
    for (int k = t; k < LR; k += THREADS) lo[k] = a.lo[k];
    __syncthreads();
    // 128 rows (4 streams x 32 columns), 16 per warp: 320 bf16 = 40 chunks of 8.
    for (int r = warp; r < HC * UP_COLS; r += WARPS) {
        const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(a.w_up + (size_t) i * LR);
        float acc = dot8(__ldg(w4 + lane), lo + lane * 8);
        if (lane < LR / 8 - 32) acc += dot8(__ldg(w4 + 32 + lane), lo + (32 + lane) * 8);
        acc = warp_sum(acc);
        if (lane == 0) {
            float rv = a.R[i];
            if (a.apply) {
                rv = fmaf(a.bo_prev[d0 + dd], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;                       // this block owns column d0+dd of every stream
            }
            const float x = rv * a.w_norm[i] * a.rs[c];
            g[c][dd] = x * sigmoidf_(acc);
        }
    }
    __syncthreads();
    if (t < UP_COLS) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[c][t];
        a.mixed[d0 + t] = s / (float) HC;
    }
}

// ================================ plan v0.3 P6: T tokens, one weight read ================================
struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
};

// Step 1 of `gr_down_kernel`, one block per token, same threads and reduction order: rs[t] and xn[t] to global.
__global__ void __launch_bounds__(THREADS) gr_norm_multi_kernel(GrMulti m) {
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    // R'*w_norm stays in registers until rs is known: one pass over the 40 KB stream instead of a write + a read
    // + a write (the same products, then the same multiply by s_rs, so xn is bitwise the two-pass value).
    constexpr int QN = D / (THREADS * 4);   // 10 float4 a thread
    float4 vn[QN];
    for (int q = 0; q < QN; ++q) {
        const int i = t * 4 + q * THREADS * 4;
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        vn[q] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int q = 0; q < QN; ++q) {
        const int i = t * 4 + q * THREADS * 4;
        const float s = s_rs[i / N];
        *reinterpret_cast<float4*>(xn + i) = make_float4(vn[q].x * s, vn[q].y * s, vn[q].z * s, vn[q].w * s);
    }
}
// Same arithmetic as gr_norm_multi_kernel with NT threads per token (NT=512 or 640; QN=5 or 4 float4 a
// thread, so the 40-float vn array is 20 or 16 registers).  The warp/block reduction order changes with NT, so
// xn may differ from the 256-thread kernel by ~1 ulp; the engine token stream is checked in acceptance.
// MAYA_HC_NORM_NT=256 selects the original kernel.
template <int NT>
__global__ void __launch_bounds__(NT) gr_norm_multi_t(GrMulti m) {
    constexpr int WARPS_NT = NT / 32;
    constexpr int QN = D / (NT * 4);
    static_assert(QN * NT * 4 == D, "norm NT");
    __shared__ float part[WARPS_NT][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 vn[QN];
    for (int q = 0; q < QN; ++q) {
        const int i = t * 4 + q * NT * 4;
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        vn[q] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS_NT; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int q = 0; q < QN; ++q) {
        const int i = t * 4 + q * NT * 4;
        const float s = s_rs[i / N];
        *reinterpret_cast<float4*>(xn + i) = make_float4(vn[q].x * s, vn[q].y * s, vn[q].z * s, vn[q].w * s);
    }
}



// Single-token (T=1) per-stream RMSNorm: launches dim3(T, HC) blocks so all HC=4 streams normalize in parallel.
template <int NT>
__global__ void __launch_bounds__(NT) gr_norm_stream_t(GrMulti m) {
    constexpr int WARPS_NT = NT / 32;
    constexpr int QN = N / (NT * 4);
    static_assert(QN * NT * 4 == N, "stream norm NT");
    __shared__ float part[WARPS_NT];
    __shared__ float s_rs;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = (int) blockIdx.y;
    const int off = c * N;
    float* xn = m.xn + (size_t) blockIdx.x * D + off;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss = 0.0f;
    float4 vn[QN];
#pragma unroll
    for (int q = 0; q < QN; ++q) {
        const int d = t * 4 + q * NT * 4;
        float4 r = *reinterpret_cast<const float4*>(a.R + off + d);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + off + d);
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        vn[q] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS_NT; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    const float s = s_rs;
#pragma unroll
    for (int q = 0; q < QN; ++q) {
        const int d = t * 4 + q * NT * 4;
        *reinterpret_cast<float4*>(xn + d) = make_float4(vn[q].x * s, vn[q].y * s, vn[q].z * s, vn[q].w * s);
    }
}


#if defined(__HIPCC__) && !defined(__MUSACC__) && !defined(STRATA_USE_MUSA)
constexpr int TILE = 1280;             // eight-token tile fits gfx1100's 64 KiB LDS limit
#else
constexpr int TILE = 2560;             // xn floats per token staged at a time: 320 chunks of 8, 10 per lane
#endif
constexpr int TQ = TILE / 8 / 32;      // uint4 weight chunks per lane per tile

// Step 2 of `gr_down_kernel` for T tokens.  One warp per row (so each lane accumulates the same chunks in the
// same order as the single-token kernel); per tile the lane's 10 weight chunks are loaded BEFORE the activation
// tile is staged, so the DRAM and L2 traffic are in flight together.
// THE DOWN HALF'S GRID IS TOO SMALL: one warp a row over hc_lr rows is LR/WARPS = 40 blocks, 320 warps for the whole
// card, and no arrangement of the bytes fixes that - the warps are not there to ask for them.  Splitting the K
// dimension gives four blocks a row (D is four 2560-wide chunks) and 160 blocks; a second kernel adds the four
// partials in a fixed order (not an atomic, so the value stays deterministic and the token stream stays
// comparable).  research/mp22/hc_down_bench.mu measures the pair at 2.28x the single-block version.
constexpr int kGrChunks = D / TILE; // must cover all D=10240 floats (4 on CUDA/MUSA, 8 on HIP)
static_assert(D % TILE == 0, "TILE must divide D");
constexpr int PART_STRIDE = LR + HC; // down (LR) + inject (HC) rows reduced across all kGrChunks

// Same as gr_down_split_qouter_kernel with the two loops swapped: per token k the ten chunks are read back to
// back, so the token's 10 KB x tile stays hot in L1 across all eight warps' rows (the block reads the same x as
// the other warps).  Per (k, q) the dot8 and its place in token k's accumulation order are unchanged, so the
// partials are bitwise the same; `bench_up4` measured 73.8 us vs 102.3 us for the q-outer order (T=8).
__global__ void __launch_bounds__(THREADS) gr_down_split_kouter_kernel(GrMulti m) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const int chunk = blockIdx.y;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const int base = chunk * TILE;
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
    uint4 wv[TQ];
    if (active) {
#pragma unroll
        for (int q = 0; q < TQ; ++q) wv[q] = __ldg(w4 + base / 8 + lane + 32 * q);
    }
    if (active) {
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            const float* xk = m.xn + (size_t) k * (size_t) D + base;
#pragma unroll
            for (int q = 0; q < TQ; ++q) acc[k] += dot8(wv[q], xk + (lane + 32 * q) * 8);
        }
    }
    if (!active) return;
    const int prow = inject_block ? (LR + row) : row;
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T) continue;
        const float v = warp_sum(acc[k]);
        if (lane == k) {
            m.a[0].partial[((size_t) chunk * kFusedGrMaxT + k) * PART_STRIDE + prow] = v;
        }
    }
}

__global__ void __launch_bounds__(THREADS) gr_down_split_qouter_kernel(GrMulti m) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const int chunk = blockIdx.y;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const int base = chunk * TILE;
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
    uint4 wv[TQ];
    if (active) {
#pragma unroll
        for (int q = 0; q < TQ; ++q) wv[q] = __ldg(w4 + base / 8 + lane + 32 * q);
    }
#pragma unroll
    for (int q = 0; q < TQ; ++q) {
        const int j = lane + 32 * q;
        if (!active) continue;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k)
            if (k < T) acc[k] += dot8(wv[q], m.xn + (size_t) k * (size_t) D + base + j * 8);
    }
    if (!active) return;
    const int prow = inject_block ? (LR + row) : row;
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T) continue;
        const float v = warp_sum(acc[k]);
        if (lane == k) {
            m.a[0].partial[((size_t) chunk * kFusedGrMaxT + k) * PART_STRIDE + prow] = v;
        }
    }
}

__global__ void gr_down_reduce_kernel(GrMulti m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kFusedGrMaxT * PART_STRIDE) return;
    const int k = i / PART_STRIDE, row = i - k * PART_STRIDE;
    if (k >= m.T) return;
    if (row >= LR && m.a[0].w_inject == nullptr) return;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < kGrChunks; ++c) s += m.a[0].partial[((size_t) c * kFusedGrMaxT + k) * PART_STRIDE + row];
    if (row < LR) {
        const float x = s / (float) HC;
        m.a[k].lo[row] = x / (1.0f + __expf(-x));
    } else {
        m.a[k].inject_out[row - LR] = s;
    }
}

__global__ void __launch_bounds__(THREADS) gr_down_multi_kernel(GrMulti m) {
    extern __shared__ __align__(16) float tile[];   // [T][TILE]
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
    for (int base = 0; base < D; base += TILE) {
        uint4 wv[TQ];
        if (active) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) wv[q] = __ldg(w4 + base / 8 + lane + 32 * q);
        }
        __syncthreads();                                   // the previous tile is consumed
        const float4* src4 = reinterpret_cast<const float4*>(m.xn);
        float4* tile4 = reinterpret_cast<float4*>(tile);
        for (int i = t; i < T * (TILE / 4); i += THREADS) {
            const int k = i / (TILE / 4), off = i - k * (TILE / 4);
            tile4[i] = src4[((size_t) k * D + base) / 4 + off];
        }
        __syncthreads();
        if (!active) continue;
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < kFusedGrMaxT; ++k)
                if (k < T) acc[k] += dot8(wv[q], tile + k * TILE + j * 8);
        }
    }
    if (!active) return;
    float s[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

constexpr int UPM_COLS = 16;                      // columns per block (x 4 streams = 64 rows, 8 per warp)
constexpr int UPM_BLOCKS = N / UPM_COLS;          // 160

// `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every
// sum, and lane k runs token k's epilogue - the T epilogues in parallel instead of one after another.
__global__ void __launch_bounds__(THREADS) gr_up_multi_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const uint4 wa = __ldg(w4 + lane);
        const uint4 wb = lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            float acc = dot8(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

template<int NW, int LPR, int COLS>
__global__ void __launch_bounds__(NW * 32) gr_up_t1_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float s_lo[LR];
    __shared__ float s_g[HC][COLS];
    __shared__ float s_bo[COLS];
    __shared__ float s_gw[HC];
    __shared__ float s_rs[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * COLS;

    for (int i = t; i < LR; i += NW * 32) s_lo[i] = a.lo[i];
    if (t < COLS && a.apply) s_bo[t] = a.bo_prev[d0 + t];
    if (t < HC) {
        s_rs[t] = a.rs[t];
        s_gw[t] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[t] / (float) HC) : 0.0f;
    }
    __syncthreads();

    constexpr int RPW = 32 / LPR;
    constexpr int RPB = NW * RPW;
    constexpr int Q = (LR / 8) / LPR;
    const int r_in_w = lane / LPR, l_in_r = lane & (LPR - 1);
    const int r0 = warp * RPW + r_in_w;

    for (int r = r0; r < HC * COLS; r += RPB) {
        const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(a.w_up + (size_t) i * LR);
        float acc = 0.0f;
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const int j = l_in_r + q * LPR;
            acc += dot8(__ldg(w4 + j), s_lo + j * 8);
        }
#pragma unroll
        for (int o = LPR >> 1; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o, 32);
        if (l_in_r == 0) {
            float rv = a.R[i];
            if (a.apply) {
                rv = fmaf(s_bo[dd], s_gw[c], rv);
                a.R_out[i] = rv;
            }
            const float x = rv * a.w_norm[i] * s_rs[c];
            s_g[c][dd] = x * sigmoidf_(acc);
        }
    }
    __syncthreads();
    for (int col = t; col < COLS; col += NW * 32) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += s_g[c][col];
        a.mixed[d0 + col] = s / (float) HC;
    }
}

template <int TT>
__global__ void __launch_bounds__(THREADS) gr_up_multi_t(GrMulti m) {
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    constexpr int T = TT;
    const int d0 = blockIdx.x * UPM_COLS;
    for (int i = t; i < TT * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const uint4 wa = __ldg(w4 + lane);
        const uint4 wb = lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < TT; ++k) {
            float acc = dot8(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < TT * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

}  // namespace

void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments\n");
        std::exit(1);
    }
    GrMulti m;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !x.w_down || !x.w_up || !x.lo || !x.rs || !x.mixed || (x.w_inject && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm) {
            std::fprintf(stderr, "fused_gr_read_multi: invalid arguments for token %d\n", t);
            std::exit(1);
        }
    }
    m.xn = xn_scratch;
    m.T = n_tok;
    cudaStream_t st = (cudaStream_t) stream;
    // the stage profiler's stamps: each half owns stamp_i0 .. stamp_i0+2, but the second half is given 30, so its
    // third stamp (index 32) would land on the NEXT layer's stamp 0 - drop it instead (the host's profile read
    // ignores it; a stamp past the layer's 32-slot block corrupts the next layer's start).
    auto stamp_at = [&](int off) {
        if (stamp_buf && ((stamp_i0 & 31) + off) < 32) gpu_stamp(stamp_buf, stamp_i0 + off, stream);
    };
    // MAYA_HC_NORM_NT: 512 (default) or 640 threads per token; 256 keeps the original kernel.
    static const int norm_nt = [] { const char* v = std::getenv("MAYA_HC_NORM_NT"); return v ? std::atoi(v) : 512; }();
    // T=1 keeps the 256-thread kernel: with one block the 640-thread form measured +5..9 ms/window slower on
    // the single-token windows (only one block; 20-warp reduction), while T>1 gains ~20-24% per layer.
    if (norm_nt == 256) gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
    else if (n_tok == 1) gr_norm_stream_t<320><<<dim3(1, HC), 320, 0, st>>>(m);
    else if (norm_nt == 640) gr_norm_multi_t<640><<<n_tok, 640, 0, st>>>(m);
    else gr_norm_multi_t<512><<<n_tok, 512, 0, st>>>(m);
    stamp_at(0);
    // the shared-memory opt-in is a per-DEVICE setting: once per device, not once per process (a layer split
    // runs this kernel on two cards)
    static bool attr[64] = {};
    static int chunk[64] = {};   // Turing port: tokens the down kernel may carry in one launch on this card
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !attr[dev]) {
        // at most what the card allows (Turing: 64 KB - enough for windows of up to 6 tokens)
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        int want = (int) (kFusedGrMaxT * TILE * sizeof(float));
        if (optin > 0 && want > optin) want = optin;
        cudaFuncSetAttribute(gr_down_multi_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        cudaGetLastError();      // drop any error the attempt left behind
        // Turing port: the down kernel stages n_tok*TILE floats of dynamic shared memory - 80 KB at the full
        // 8 tokens.  A card whose opt-in is below that (Turing: 64 KB, so 7+ tokens fail to launch as
        // "invalid argument") processes the tokens in slices that fit; a card that reports no opt-in gets what
        // fits the 48 KB default (4 tokens of the CUDA tile; all 8 of HIP's smaller tile).  The down kernel's
        // outputs (lo, inject_out) are strictly per-token, so the chunk boundaries are safe, and the up kernel
        // below still sees every token of the batch in one launch.
        const int capacity = (optin > 0 ? optin : 48 * 1024) / (int) (TILE * sizeof(float));
        chunk[dev] = capacity < 1 ? 1 : (capacity > kFusedGrMaxT ? kFusedGrMaxT : capacity);
        attr[dev] = true;
    }
    const int chunk_tok = (dev >= 0 && dev < 64 && chunk[dev]) ? chunk[dev] : kFusedGrMaxT;
    if (a[0].partial != nullptr) {
        // the K split: four blocks a row, then the fixed-order reduce
        // (diagnostic) MAYA_HC_DOWN_REPS: the down pass (split + reduce) is a pure function of xn and the
        // weights - lo, partial and inject_out are overwritten, never read back - so re-issuing it prices it.
        static const int down_reps = [] { const char* v = std::getenv("MAYA_HC_DOWN_REPS"); return v && std::atoi(v) > 1 ? std::atoi(v) : 1; }();
        for (int rep = 0; rep < down_reps; ++rep) {
            // MAYA_HC_DOWN_OLD=1: the q-outer loop order (pre-2026-12-15); the k-outer order is bitwise the same.
            static const bool down_old = [] { const char* v = std::getenv("MAYA_HC_DOWN_OLD"); return v != nullptr && std::atoi(v) != 0; }();
            if (down_old) gr_down_split_qouter_kernel<<<dim3(DOWN_BLOCKS + 1, kGrChunks), THREADS, 0, st>>>(m);
            else gr_down_split_kouter_kernel<<<dim3(DOWN_BLOCKS + 1, kGrChunks), THREADS, 0, st>>>(m);
            if (rep == down_reps - 1) stamp_at(1);
            gr_down_reduce_kernel<<<(kFusedGrMaxT * PART_STRIDE + 127) / 128, 128, 0, st>>>(m);
            if (rep == down_reps - 1) stamp_at(2);
        }
        // MAYA_HC_UP_OLD=1: runtime-T kernel (pre-2026-12-15); the compile-time-T twins are bitwise the same.
        static const bool up_old = [] { const char* v = std::getenv("MAYA_HC_UP_OLD"); return v != nullptr && std::atoi(v) != 0; }();
        if (up_old) {
            gr_up_multi_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        } else {
            switch (n_tok) {
                case 1: gr_up_t1_kernel<8, 8, 8><<<N / 8, THREADS, 0, st>>>(m.a[0]); break;
                case 2: gr_up_multi_t<2><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 3: gr_up_multi_t<3><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 4: gr_up_multi_t<4><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 5: gr_up_multi_t<5><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 6: gr_up_multi_t<6><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                case 7: gr_up_multi_t<7><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
                default: gr_up_multi_t<8><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            }
        }
        const cudaError_t e2 = cudaGetLastError();
        if (e2 != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi (split): %s\n", cudaGetErrorString(e2));
            std::exit(1);
        }
        return;
    }
    if (chunk_tok >= n_tok) {
        gr_down_multi_kernel<<<DOWN_BLOCKS + 1, THREADS, (size_t) n_tok * TILE * sizeof(float), st>>>(m);
    } else {
        for (int c0 = 0; c0 < n_tok; c0 += chunk_tok) {
            const int ct = n_tok - c0 < chunk_tok ? n_tok - c0 : chunk_tok;
            GrMulti c{};
            c.xn = xn_scratch + (size_t) c0 * D;
            c.T = ct;
            for (int k = 0; k < ct; ++k) c.a[k] = a[c0 + k];
            gr_down_multi_kernel<<<DOWN_BLOCKS + 1, THREADS, (size_t) ct * TILE * sizeof(float), st>>>(c);
        }
    }
    stamp_at(1);
    gr_up_multi_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return n_embd == N && hc == HC && hc_lr == LR;
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::fprintf(stderr, "fused_gr_read: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    gr_down_kernel<<<DOWN_BLOCKS + 1, THREADS, 0, st>>>(a);
    gr_up_kernel<<<UP_BLOCKS, THREADS, 0, st>>>(a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels
