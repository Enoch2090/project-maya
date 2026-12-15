// src/kernels/cuda/qsa_prompt_attn.cu - see include/strata/kernels/qsa_prompt_attn.hpp.
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(STRATA_USE_MUSA)
#include <mma.h>
#endif
#include <cmath>

#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int HD = 256;           // head_dim
constexpr int G = 12;             // query heads per KV head
#ifndef D1_CH
#define D1_CH 32
#endif
constexpr int CH = D1_CH;         // cells per chunk
constexpr int THREADS = 128;      // 4 warps: scores by cell (8 each), p.v by dimension (64 each = one int8 scale group)
constexpr int QS = HD + 8;        // q row stride in halves (bank-conflict-free fragment loads)

// The MMA and cp.async below need sm_80. Builds for older cards (the experimental sm_75 one) compile them to a trap;
// qsa_prompt_attn_batch refuses such a device at run time, so the old kernel runs there.
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the old kernel (below)
#define STRATA_PA_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_PA_SM80 1
#else
#define STRATA_PA_SM80 0
#endif

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// Two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152.
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t*>(&h);
}

// KV_MODE 1: int8 codes + fp16 scale per 64 values. KV_MODE 0: fp16 values (scales 1).
// KV_MODE 3 (hybrid K8V4): K as mode 1, V as mode 0 - the row's q4_0 blocks are dequantized to fp16 at
// gather, so everything downstream of the load is the mode-0 V path; the caller un-rotates the output.
template <int KV_MODE>
struct Smem {
    using KElem = typename std::conditional<KV_MODE == 0, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1, int8_t, __half>::type;
    static constexpr int KROW = KV_MODE == 0 ? HD + 8 : HD + 16;   // elements; 16-byte aligned rows, banks spread
    static constexpr int VROW = KV_MODE == 1 ? HD + 16 : HD + 8;
    __half qh[16][QS];
    __half ql[16][QS];
    KElem k[CH][KROW];
    VElem v[CH][VROW];
    float ks[CH][4];
    float vs[CH][4];
    float s[16][CH + 1];
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[CH];
};

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) prompt_attn_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                              const int32_t* __restrict__ ids,
                                                              const int32_t* __restrict__ steps, int n_kv_heads,
                                                              int page_size, float scale_log2, float* __restrict__ attn,
                                                              int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem<KV_MODE>& S = *reinterpret_cast<Smem<KV_MODE>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if (t < CH) {
            long long r = -1;
            if (t < nh) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[t] = r;
        }
        __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v, s
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            for (int i = t; i < CH * KPIECES; i += THREADS) {
                const int c = i / KPIECES, pc = i % KPIECES;
                const long long r = S.row[c];
                uint4 kx = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + pc);
                    else   // modes 1 and 3: the K side is INT8
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc);
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.k[c][0]) + pc * 16) = kx;
            }
            if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
                constexpr int BLKS = HD / QK4_0;
                constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    const long long r = S.row[c];
#pragma unroll
                    for (int j = 0; j < QK4_0; ++j) S.v[c][b * QK4_0 + j] = __half(0);
                    if (r >= 0) {
                        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                        for (int j = 0; j < QK4_0 / 2; ++j) {
                            S.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                            S.v[c][b * QK4_0 + j + QK4_0 / 2] =
                                __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                        }
                    }
                }
            } else {
                constexpr int VPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::VElem) / 16;   // per V row
                for (int i = t; i < CH * VPIECES; i += THREADS) {
                    const int c = i / VPIECES, pc = i % VPIECES;
                    const long long r = S.row[c];
                    uint4 vx = make_uint4(0, 0, 0, 0);
                    if (r >= 0) {
                        if constexpr (KV_MODE == 1)
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc);
                        else
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + pc);
                    }
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.v[c][0]) + pc * 16) = vx;
                }
            }
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g]));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        __syncthreads();
        // scores: warp w takes cells 8w..8w+7 (one n-tile) over all 256 dims, per 64-dim scale group
#pragma unroll
        for (int nt = 0; nt < CH / 32; ++nt) {
            const int cb = (warp + 4 * nt) * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int k0 = (g * 4 + kk) * 16;
                    uint32_t ah[4], al[4], b[2];
                    ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                    ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                    ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                    ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                    al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                    al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                    al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                    al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                    if constexpr (KV_MODE != 0) {   // modes 1 and 3: the K side is INT8 codes
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.k[cb + gid][k0 + 2 * tig]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.k[cb + gid][k0 + 2 * tig + 8]));
                    } else {
                        b[0] = *reinterpret_cast<const uint32_t*>(&S.k[cb + gid][k0 + 2 * tig]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&S.k[cb + gid][k0 + 2 * tig + 8]);
                    }
                    mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                    mma16816(tg, al, b);
#endif
                }
                const float s0 = S.ks[cb + 2 * tig][g], s1 = S.ks[cb + 2 * tig + 1][g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                sc[2] = fmaf(tg[2], s0, sc[2]);
                sc[3] = fmaf(tg[3], s1, sc[3]);
            }
            const int c = cb + 2 * tig;
            S.s[gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) { x[j] = S.s[r][sub * PER + j]; mx = fmaxf(mx, x[j]); }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v: warp w owns dims [64w, 64w+64), which is int8 scale group w. The scale is folded into p relative to
        // the chunk's largest, times 2^14 (p' <= 2^14: its lo half stays out of FP16's subnormal range); the chunk's
        // sum is then added to the running one in FP32 with the factor taken back out
        {
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, S.vs[c][warp]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.vs[cA][warp] * vup, w1 = S.vs[cA + 1][warp] * vup, w2 = S.vs[cB][warp] * vup,
                            w3 = S.vs[cB + 1][warp] * vup;
                const float p00 = S.s[gid][cA] * w0, p01 = S.s[gid][cA + 1] * w1;
                const float p10 = S.s[gid + 8][cA] * w0, p11 = S.s[gid + 8][cA + 1] * w1;
                const float p02 = S.s[gid][cB] * w2, p03 = S.s[gid][cB + 1] * w3;
                const float p12 = S.s[gid + 8][cB] * w2, p13 = S.s[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = warp * 64 + j * 8 + gid;
                    uint32_t b[2];
                    if constexpr (KV_MODE == 1) {
                        const uint32_t x0 = (uint8_t) S.v[cA][d] | ((uint32_t) (uint8_t) S.v[cA + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.v[cB][d] | ((uint32_t) (uint8_t) S.v[cB + 1][d] << 8);
                        b[0] = i8x2_to_h2(x0);
                        b[1] = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.v[cA][d], S.v[cA + 1][d]);
                        const __half2 h1 = __halves2half2(S.v[cB][d], S.v[cB + 1][d]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                        b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
                    mma16816(tmp[j], al, b);
#endif
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

// ---- v2 (int8 KV): warp w owns dims [64w, 64w+64) for both q.k and p.v, which is also int8 scale group w. So a
// warp needs only its own 64-byte slice of each K and V row: it gathers it itself with cp.async into its own
// double-buffered stage while it computes the previous chunk, and q stays in registers. Only the q.k partial sums
// (one per dim group) cross warps, and they are added in a fixed order: the result is deterministic.
constexpr int CH2 = 32;

struct Smem2 {
    int8_t kv[2][4][2][CH2][64];   // stage, warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[2][4][2][CH2];        // stage, warp, K/V scale of the cell for the warp's group
    float part[4][16][CH2 + 1];    // q.k per dim group
    float p[16][CH2 + 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__device__ __forceinline__ int swz(int cell, int byte) {   // byte offset of (cell, byte) in a stage slice
    return cell * 64 + ((((byte >> 4) ^ (cell >> 1)) & 3) << 4) + (byte & 15);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    __trap();
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if STRATA_PA_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_async_wait1() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

__global__ void __launch_bounds__(THREADS) prompt_attn_i8_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                 const int32_t* __restrict__ ids,
                                                                 const int32_t* __restrict__ steps, int n_kv_heads,
                                                                 int page_size, float scale_log2,
                                                                 float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem2& S = *reinterpret_cast<Smem2*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;

    // q: the power-of-two prescale over all 12 heads (as v1), then this warp's 64 dims as hi/lo A fragments
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    uint32_t qh[4][4], ql[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = gid + (r & 1) * 8, col = dim0 + kk * 16 + 2 * tig + (r >> 1) * 8;
            float2 x = make_float2(0.f, 0.f);
            if (row < G) x = *reinterpret_cast<const float2*>(q + (size_t) row * HD + col);
            x.x *= qup;
            x.y *= qup;
            const __half2 hi = __floats2half2_rn(x.x, x.y);
            const float2 hf = __half22float2(hi);
            const __half2 lo = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
            qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
            ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
        }
    }

    // the chunk pipeline: cells two chunks ahead, their pool rows one chunk ahead, the data (cp.async) one ahead
    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
    auto issue = [&](long long r, int st, float& ksr, float& vsr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16(&S.kv[st][warp][0][0][0] + swz(cell, pc * 16), p.k_q + off, ok);
            cp_async16(&S.kv[st][warp][1][0][0] + swz(cell, pc * 16), p.v_q + off, ok);
        }
        ksr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
        vsr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    float ksn, vsn;
    issue(row_of(cell_of(lane)), 0, ksn, vsn);
    cp_async_commit();
    S.sc[0][warp][0][lane] = ksn;
    S.sc[0][warp][1][lane] = vsn;
    long long r_next = row_of(cell_of(CH2 + lane));
    int cell_next2 = cell_of(2 * CH2 + lane);

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, c0 = ci * CH2;
        const bool more = ci + 1 < n_chunks;
        if (more) issue(r_next, st ^ 1, ksn, vsn);
        cp_async_commit();
        r_next = row_of(cell_next2);
        cell_next2 = cell_of((ci + 3) * CH2 + lane);
        cp_async_wait1();
        __syncwarp();
        const int8_t* K = &S.kv[st][warp][0][0][0];
        const int8_t* V = &S.kv[st][warp][1][0][0];
        // q.k over this warp's 64 dims, times the cell's K scale for this group
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            float tg[4] = {0.f, 0.f, 0.f, 0.f};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b[2];
                b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig)));
                b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig + 8)));
                mma16816(tg, qh[kk], b);
                mma16816(tg, ql[kk], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[st][warp][0][c], s1 = S.sc[st][warp][0][c + 1];
            S.part[warp][gid][c] = tg[0] * s0;
            S.part[warp][gid][c + 1] = tg[1] * s1;
            S.part[warp][gid + 8][c] = tg[2] * s0;
            S.part[warp][gid + 8][c + 1] = tg[3] * s1;
        }
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v over this warp's 64 dims (as v1)
        {
            float vmax = S.sc[st][warp][1][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH2 / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.sc[st][warp][1][cA] * vup, w1 = S.sc[st][warp][1][cA + 1] * vup,
                            w2 = S.sc[st][warp][1][cB] * vup, w3 = S.sc[st][warp][1][cB + 1] * vup;
                const float p00 = S.p[gid][cA] * w0, p01 = S.p[gid][cA + 1] * w1;
                const float p10 = S.p[gid + 8][cA] * w0, p11 = S.p[gid + 8][cA + 1] * w1;
                const float p02 = S.p[gid][cB] * w2, p03 = S.p[gid][cB + 1] * w3;
                const float p12 = S.p[gid + 8][cB] * w2, p13 = S.p[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = j * 8 + gid;
                    const uint32_t x0 = (uint8_t) V[swz(cA, d)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d)] << 8);
                    const uint32_t x1 = (uint8_t) V[swz(cB, d)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d)] << 8);
                    uint32_t b[2];
                    b[0] = i8x2_to_h2(x0);
                    b[1] = i8x2_to_h2(x1);
                    mma16816(tmp[j], ah, b);
                    mma16816(tmp[j], al, b);
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
        if (more) {
            S.sc[st ^ 1][warp][0][lane] = ksn;
            S.sc[st ^ 1][warp][1][lane] = vsn;
        }
        __syncwarp();
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = dim0 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

bool launch_i8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};   // the shared-memory opt-in is per device (a layer split runs this on several)
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem2);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8_kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int KV_MODE>
bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
            const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};   // per device, as above
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem<KV_MODE>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_kernel<KV_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_kernel<KV_MODE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

#if defined(STRATA_USE_MUSA)
// ---- MUSA mp_22 prompt attention: a small Query tile over the UNION of its selected cells, mtmusa::wmma m16n16k16.
//
// Why this exists: on MUSA the tensor-core kernels above are compiled out (the compat header maps MUSA onto
// __HIPCC__: no mma.sync / cp.async), so `qsa_prompt_attn_batch` refused and the prompt fell back to the FP32
// split-K decode kernel (10.63 s of the 30.4 s card-0 GPU timeline on a 32K prompt).  Measured facts from the
// selection dump (`MAYA_QSA_DUMP`) and a WMMA microbenchmark:
//   * every query's top-2051 selection shares its first 2048 cells (block 0..511); only the last 3 cells differ
//     between neighbouring queries.  So a tile of adjacent queries reads one K/V union of ~2054 cells instead of
//     one 2051-cell set per query (the union of 4 queries is 1.0015x, of 8 queries 1.0029x, of 32 1.0117x).
//     Those cells are the same for every query of the chunk, so the gather is L2-resident after the first tile.
//   * the first version of this kernel (one 512-thread block per 4 queries, one physical warp per query with all
//     256 output dims in registers) spilled 1112 B/thread to local memory: 16 accumulator fragments (128 floats)
//     + the QK/PV fragments exceed the 248-register budget, and the local-memory round trip made it 0.26x the old
//     kernel.  This version splits the 256 output dims across two physical warps (128 dims each, 8 accumulator
//     fragments = 64 floats), so it fits in registers with no spill, and keeps the tile's Q in shared memory
//     (read once per block) instead of reloading the replicated A fragments from global memory on every chunk.
//
// One block = 2 adjacent queries x 1 KV head, 512 threads = 4 MUSA physical warps = (query, dim half):
//   * all four warps walk the union of the tile's selections chunk by chunk (a common-prefix + 3-cell-tail fast
//     path for the measured shape; a generic 4-way merge otherwise);
//   * each union cell's K and V rows are gathered ONCE into shared memory with 128-bit loads (512 B contiguous
//     per 32-lane warp);
//   * each warp computes its 128 dims of q.k (m16n16k16, M = 12 heads + 4 pad rows, N = 16 cells, K = 256) with
//     q split into FP16 hi + lo parts (two WMMA per step, ~22 bits), K exact FP16; the two dim halves are summed
//     in shared memory (fixed order: deterministic), masked by the per-cell selection bit, and go through an
//     FP32 online softmax (p scaled by 2^14, split into hi + lo FP16);
//   * each warp accumulates its 128 dims of p.v (m16n16k16, A = P, B = V row-major), and the accumulator is
//     rescaled by the online-softmax alpha each chunk (fragment layout: x[2j], x[2j+1] belong to row
//     (lane >> 3) + 4*j, as verified by the WMMA probe).
constexpr int MT_HD = 256;                      // head dim
constexpr int MT_G = 12;                        // query heads per KV head
constexpr int MT_QT = 2;                        // adjacent queries per tile
constexpr int MT_DH = MT_HD / 2;                // output dims per physical warp
constexpr int MT_DT = MT_DH / 16;               // 16-dim output tiles per warp
constexpr int MT_KS = MT_DH / 16;               // 16-dim K steps per warp for q.k
constexpr int MT_WAVES = 4;                     // (query, dim half)
constexpr int MT_THREADS = 128 * MT_WAVES;      // 512
constexpr int MT_CH = 32;                       // cells per chunk (two 16-cell WMMA N tiles)
constexpr float MT_PSCALE = 16384.0f;           // p is scaled by 2^14 so its lo half stays in FP16's normal range
constexpr float MT_PDOWN = 1.0f / 16384.0f;

struct TileSmem {
    __half qhi[MT_QT][MT_G][MT_HD];             // 12 KB: this tile's Q (hi parts), this KV head
    __half qlo[MT_QT][MT_G][MT_HD];             // 12 KB: Q lo parts
    __half k[MT_CH][MT_HD];                     // 16 KB: this chunk's union K rows
    __half v[MT_CH][MT_HD];                     // 16 KB: this chunk's union V rows
    float part[MT_QT][2][16][MT_CH];            // 8 KB: q.k partial sums of the two dim halves
    __half p_hi[MT_QT][16][MT_CH];              // 2 KB: p hi / lo parts (rows 12..15 zero)
    __half p_lo[MT_QT][16][MT_CH];              // 2 KB
    float alpha[MT_QT][16];                     // online-softmax rescale per row
    float lsum[MT_QT][16];                      // running softmax denominator
    int32_t cell[MT_CH];                        // union cell id of this chunk (-1 = padding)
    int32_t row[MT_CH];                         // pool row of that cell (-1 = padding)
    uint8_t mask[MT_CH];                        // bit q: query q of the tile selected this cell
    int32_t ip[MT_QT];                          // 4-way merge cursors (generic path)
    int32_t ucnt;                               // exact union size of the tile (generic path)
    int32_t mode;                               // 1: shared first w-3 cells + per-query 3-cell tail (common shape)
    int32_t ntail;                              // distinct tail cells of the tile
    int32_t tail_raw[3 * MT_QT];                // the queries' 3 tail cells
    int32_t tail_cell[3 * MT_QT];               // sorted distinct tail cells
    uint8_t tail_mask[3 * MT_QT];               // which queries selected each tail cell
};

__global__ void __launch_bounds__(MT_THREADS) prompt_attn_tile_kernel(
        const float* __restrict__ q, const uint16_t* __restrict__ k_pool, const uint16_t* __restrict__ v_pool,
        const int32_t* __restrict__ page_table, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
        int n_kv_heads, int page_size, float scale_log2, float* __restrict__ attn, int cap, int64_t n_q) {
    using namespace mtmusa::wmma;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    TileSmem& S = *reinterpret_cast<TileSmem*>(smem_raw);
    const int t = threadIdx.x;
    const int64_t q0 = (int64_t)blockIdx.x * MT_QT;
    const int kvh = blockIdx.y;
    const int nq = (int)((n_q - q0) < MT_QT ? (n_q - q0) : MT_QT);
    const int wave = t >> 7;          // one MUSA physical warp per (query, dim half)
    const int qq = wave >> 1;         // query in the tile: 0 or 1
    const int h = wave & 1;           // dim half: 0 = dims 0..127, 1 = 128..255
    const int tw = t & 127;
    const int lane = t & 31;
    const int r = tw >> 3;            // softmax row (0..15; rows 12..15 are the pad rows)
    const int sub = tw & 7;           // cell lane within the row's 8-lane group
    const int dim_base = h * MT_DH;

    int w[MT_QT];
#pragma unroll
    for (int q = 0; q < MT_QT; ++q)
        w[q] = (q < nq) ? (int)__ldg(steps + (q0 + q) * kStepCount + kStepWidth) : 0;

    // ---- Q -> FP16 hi/lo in shared memory (read once per block; 2 queries x 12 heads x 256 dims)
    for (int i = t; i < MT_QT * MT_G * (MT_HD / 2); i += MT_THREADS) {
        const int row = i / (MT_HD / 2), d2 = (i % (MT_HD / 2)) * 2;
        const int qi = row / MT_G, rr = row % MT_G;
        const int qsrc = (qi < nq) ? (int)(q0 + qi) : (int)q0;
        const float2 x = *reinterpret_cast<const float2*>(q + ((size_t)qsrc * 24 + kvh * MT_G + rr) * MT_HD + d2);
        const __half2 hi = __floats2half2_rn(x.x, x.y);
        const float2 f = __half22float2(hi);
        const __half2 lo = __floats2half2_rn(x.x - f.x, x.y - f.y);
        *reinterpret_cast<__half2*>(&S.qhi[qi][rr][d2]) = hi;
        *reinterpret_cast<__half2*>(&S.qlo[qi][rr][d2]) = lo;
    }
    // ---- union shape, in order of preference:
    //   (a) adjacent queries share the first w-3 cells and differ only in their last 3 (the full-width shape
    //       measured from MAYA_QSA_DUMP): compare the common prefix in parallel, merge <= 6 tail cells;
    //   (b) anything else (the early chunk, whose widths grow from query to query, or selections that really
    //       differ): a generic 4-way merge, counted first so the chunk loop does not run over the sum-of-widths
    //       bound.  The early chunk's generic merge is a small share of the prompt (positions 0..2047 of 32768).
    if (t == 0) {
        S.mode = 2;
        S.ntail = 0;
        for (int q = 0; q < MT_QT; ++q) S.ip[q] = 0;
    }
    __syncthreads();
    {
        bool eqw = (w[0] >= 4);
        for (int q = 1; q < nq; ++q)
            if (w[q] != w[0]) eqw = false;
        if (!eqw) {
            if (t == 0) S.mode = 0;
        } else {
            const int L = w[0] - 3;
            for (int i = t; i < L; i += MT_THREADS) {
                const int v = __ldg(ids + q0 * cap + i);
                for (int q = 1; q < nq; ++q)
                    if (__ldg(ids + (q0 + q) * cap + i) != v) S.mode = 0;
            }
            if (t < nq * 3) S.tail_raw[t] = __ldg(ids + (q0 + t / 3) * cap + (w[0] - 3 + t % 3));
        }
        __syncthreads();
        if (t == 0 && S.mode == 2) {
            const int L = w[0] - 3;
            const int c_last = __ldg(ids + q0 * cap + L - 1);
            bool ok = true;
            for (int i = 0; i < nq * 3; ++i)
                if (S.tail_raw[i] <= c_last) ok = false;
            int n = 0;
            if (ok) {
                for (int i = 0; i < nq * 3; ++i) {
                    const int c = S.tail_raw[i], q = i / 3;
                    int pp = 0;
                    while (pp < n && S.tail_cell[pp] < c) ++pp;
                    if (pp < n && S.tail_cell[pp] == c) {
                        S.tail_mask[pp] |= (uint8_t)(1 << q);
                    } else {
                        for (int j = n; j > pp; --j) {
                            S.tail_cell[j] = S.tail_cell[j - 1];
                            S.tail_mask[j] = S.tail_mask[j - 1];
                        }
                        S.tail_cell[pp] = c;
                        S.tail_mask[pp] = (uint8_t)(1 << q);
                        ++n;
                    }
                }
            }
            S.ntail = n;
            S.mode = ok ? 1 : 0;
        }
        __syncthreads();
    }
    const int mode = S.mode;
    int ucnt;
    if (mode == 1) {
        ucnt = (w[0] - 3) + S.ntail;
    } else {
        // generic path: count the exact union once so the chunk loop does not run over the sum-of-widths bound
        if (t == 0) {
            int ip[MT_QT] = {0, 0};
            int u = 0;
            for (;;) {
                int best = 0x7fffffff;
                for (int q = 0; q < nq; ++q) {
                    const int ii = ip[q];
                    if (ii < w[q]) {
                        const int c = __ldg(ids + (q0 + q) * cap + ii);
                        if (c < best) best = c;
                    }
                }
                if (best == 0x7fffffff) break;
                for (int q = 0; q < nq; ++q) {
                    const int ii = ip[q];
                    if (ii < w[q] && __ldg(ids + (q0 + q) * cap + ii) == best) ip[q] = ii + 1;
                }
                ++u;
            }
            S.ucnt = u;
        }
        __syncthreads();
        ucnt = S.ucnt;
    }
    const int chunks = (ucnt + MT_CH - 1) / MT_CH;
    const int qmask = (1 << nq) - 1;

    fragment<accumulator, 16, 16, 16, float> acc[MT_DT];
#pragma unroll
    for (int d = 0; d < MT_DT; ++d) fill_fragment(acc[d], 0.0f);
    float mrow = -INFINITY, lsum = 0.0f;

    for (int ci = 0; ci < chunks; ++ci) {
        const int c0 = ci * MT_CH;
        // ---- this chunk's union cells, their pool rows, and the per-query selection mask
        if (mode == 1) {

            const int L = w[0] - 3, ntail = S.ntail;
            if (c0 + MT_CH <= L) {
                if (t < MT_CH) {
                    const int cell = __ldg(ids + q0 * cap + c0 + t);
                    S.cell[t] = cell;
                    S.mask[t] = (uint8_t)qmask;
                    const long long page = (long long)__ldg(page_table + cell / page_size);
                    S.row[t] = (int)((page * n_kv_heads + kvh) * page_size + (cell % page_size));
                }
            } else if (c0 < L + ntail && t == 0) {
                for (int k = 0; k < MT_CH; ++k) {
                    const int g = c0 + k;
                    int cell = -1, mk = 0;
                    if (g < L) {
                        cell = __ldg(ids + q0 * cap + g);
                        mk = qmask;
                    } else if (g < L + ntail) {
                        cell = S.tail_cell[g - L];
                        mk = (int)S.tail_mask[g - L];
                    }
                    S.cell[k] = cell;
                    S.mask[k] = (uint8_t)mk;
                    if (cell >= 0) {
                        const long long page = (long long)__ldg(page_table + cell / page_size);
                        S.row[k] = (int)((page * n_kv_heads + kvh) * page_size + (cell % page_size));
                    } else {
                        S.row[k] = -1;
                    }
                }
            } else if (t < MT_CH) {
                S.cell[t] = -1;
                S.mask[t] = 0;
                S.row[t] = -1;
            }
        } else if (t == 0) {
            for (int k = 0; k < MT_CH; ++k) {
                int best = 0x7fffffff;
                for (int q = 0; q < nq; ++q) {
                    const int ii = S.ip[q];
                    if (ii < w[q]) {
                        const int c = __ldg(ids + (q0 + q) * cap + ii);
                        if (c < best) best = c;
                    }
                }
                if (best == 0x7fffffff) {
                    S.cell[k] = -1;
                    S.mask[k] = 0;
                    S.row[k] = -1;
                    continue;
                }
                int mk = 0;
                for (int q = 0; q < nq; ++q) {
                    const int ii = S.ip[q];
                    if (ii < w[q] && __ldg(ids + (q0 + q) * cap + ii) == best) {
                        mk |= 1 << q;
                        S.ip[q] = ii + 1;
                    }
                }
                const long long page = (long long)__ldg(page_table + best / page_size);
                S.cell[k] = best;
                S.mask[k] = (uint8_t)mk;
                S.row[k] = (int)((page * n_kv_heads + kvh) * page_size + (best % page_size));
            }
        }
        __syncthreads();
        // ---- gather the chunk's K and V rows once for the whole tile: 32 x 16 B pieces per row, 512 B contiguous
        // per 32-lane warp, into shared memory (one 32-bit index read per piece).
        for (int i = t; i < MT_CH * 64; i += MT_THREADS) {
            const int c = i >> 6, side = (i >> 5) & 1, pc = i & 31;
            const int row = S.row[c];
            uint4 val = make_uint4(0, 0, 0, 0);
            if (row >= 0) {
                const uint4* base = reinterpret_cast<const uint4*>((side ? v_pool : k_pool) + (size_t)row * MT_HD);
                val = __ldg(base + pc);
            }
            uint4* dst = reinterpret_cast<uint4*>(side ? &S.v[c][0] : &S.k[c][0]) + pc;
            *dst = val;
        }
        __syncthreads();
        // ---- q.k: this warp's 128 dims of its query, 16 rows (12 heads + 4 pad) x 32 cells; q hi + lo, K exact FP16
        {
            fragment<accumulator, 16, 16, 16, float> c_hi[2], c_lo[2];
            fill_fragment(c_hi[0], 0.0f);
            fill_fragment(c_hi[1], 0.0f);
            fill_fragment(c_lo[0], 0.0f);
            fill_fragment(c_lo[1], 0.0f);
            const __half* qh = &S.qhi[qq][0][0];
            const __half* ql = &S.qlo[qq][0][0];
#pragma unroll 1
            for (int k = 0; k < MT_KS; ++k) {
                fragment<matrix_a, 16, 16, 16, __half, row_major> ah, al;
                load_matrix_sync(ah, qh + dim_base + k * 16, MT_HD);
                load_matrix_sync(al, ql + dim_base + k * 16, MT_HD);
                fragment<matrix_b, 16, 16, 16, __half, col_major> bk0, bk1;
                load_matrix_sync(bk0, &S.k[0][dim_base + k * 16], MT_HD);
                load_matrix_sync(bk1, &S.k[16][dim_base + k * 16], MT_HD);
                mma_sync(c_hi[0], ah, bk0, c_hi[0]);
                mma_sync(c_hi[1], ah, bk1, c_hi[1]);
                mma_sync(c_lo[0], al, bk0, c_lo[0]);
                mma_sync(c_lo[1], al, bk1, c_lo[1]);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                c_hi[0].x[j] += c_lo[0].x[j];
                c_hi[1].x[j] += c_lo[1].x[j];
            }
            store_matrix_sync(&S.part[qq][h][0][0], c_hi[0], MT_CH, mem_row_major);
            store_matrix_sync(&S.part[qq][h][0][16], c_hi[1], MT_CH, mem_row_major);
        }
        __syncthreads();
        // ---- masked online softmax: the h == 0 warps do their query's 12 rows x 32 cells (8 lanes a row, 4 cells
        // each); p is scaled by 2^14 and split into hi + lo FP16 (rows 12..15 get p = 0).
        if (h == 0) {
            if (r < MT_G) {
                float x[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = sub + 8 * j;
                    const bool valid = ((S.mask[c] >> qq) & 1) != 0;
                    x[j] = valid ? (S.part[qq][0][r][c] + S.part[qq][1][r][c]) * scale_log2 : -INFINITY;
                }
                float mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 4; ++j) mx = fmaxf(mx, x[j]);
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = mrow;
                const float m_new = fmaxf(m_old, mx);
                const float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float p = 0.0f;
                    if (x[j] != -INFINITY && m_new != -INFINITY) p = exp2f(x[j] - m_new);
                    const float ps = p * MT_PSCALE;
                    const __half hi = __float2half_rn(ps);
                    const __half lo = __float2half_rn(ps - __half2float(hi));
                    const int c = sub + 8 * j;
                    S.p_hi[qq][r][c] = hi;
                    S.p_lo[qq][r][c] = lo;
                    sum += p;
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                lsum = fmaf(lsum, alpha, sum);
                mrow = m_new;
                if (sub == 0) S.alpha[qq][r] = alpha;
            } else {
                if (sub == 0) S.alpha[qq][r] = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = sub + 8 * j;
                    S.p_hi[qq][r][c] = __float2half(0.0f);
                    S.p_lo[qq][r][c] = __float2half(0.0f);
                }
            }
        }
        __syncthreads();
        // ---- rescale the accumulator by alpha (fragment layout: row = (lane >> 3) + 4*j is x[2j], x[2j+1]),
        // then p.v for this warp's 128 dims: A = P (16 x 32), B = V (32 x 256) row-major.
        {
            float a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) a[j] = S.alpha[qq][(lane >> 3) + 4 * j];
#pragma unroll
            for (int d = 0; d < MT_DT; ++d) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[d].x[2 * j] *= a[j];
                    acc[d].x[2 * j + 1] *= a[j];
                }
            }
#pragma unroll
            for (int kc = 0; kc < MT_CH / 16; ++kc) {
                fragment<matrix_a, 16, 16, 16, __half, row_major> ph, pl;
                load_matrix_sync(ph, &S.p_hi[qq][0][kc * 16], MT_CH);
                load_matrix_sync(pl, &S.p_lo[qq][0][kc * 16], MT_CH);
#pragma unroll
                for (int d = 0; d < MT_DT; ++d) {
                    fragment<matrix_b, 16, 16, 16, __half, row_major> bv;
                    load_matrix_sync(bv, &S.v[kc * 16][dim_base + d * 16], MT_HD);
                    mma_sync(acc[d], ph, bv, acc[d]);
                    mma_sync(acc[d], pl, bv, acc[d]);
                }
            }
        }
        __syncthreads();
    }

    if (h == 0 && sub == 0 && r < MT_G) S.lsum[qq][r] = lsum;
    __syncthreads();
    // ---- normalize and store the 12 heads x this warp's 128 dims.  The partial-score region is free now: four
    // 16x16 float scratch tiles (one per warp, ldm 16).
    {
        float* scratch = &S.part[0][0][0][0] + wave * 512;
#pragma unroll
        for (int d = 0; d < MT_DT; ++d) {
            store_matrix_sync(scratch, acc[d], 16, mem_row_major);
            __syncthreads();
            if (qq < nq) {
                for (int idx = tw; idx < MT_G * 16; idx += 128) {
                    const int rr = idx >> 4, cc = idx & 15;
                    const float l = S.lsum[qq][rr];
                    const float v = l > 0.0f ? scratch[rr * 16 + cc] * MT_PDOWN / l : 0.0f;
                    attn[((size_t)(q0 + qq) * 24 + kvh * MT_G + rr) * MT_HD + dim_base + d * 16 + cc] = v;
                }
            }
            __syncthreads();
        }
    }
}

bool launch_tile(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    if (s.n_head != 24 || s.n_head_kv != 2 || s.head_dim != MT_HD || s.idx_block != 4) return false;
    if (pools.k_pool == nullptr || pools.v_pool == nullptr || pools.k_q != nullptr) return false;   // FP16 pools
    if (pools.page_table == nullptr || ids == nullptr || steps == nullptr || cap <= 0 || cap > 4096) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    static bool attr[64] = {};
    const int bytes = (int)sizeof(TileSmem);
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_tile_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float)MT_HD);
    const unsigned tiles = (unsigned)((n_q + MT_QT - 1) / MT_QT);
    prompt_attn_tile_kernel<<<dim3(tiles, (unsigned)s.n_head_kv), MT_THREADS, bytes, st>>>(
        q, (const uint16_t*)pools.k_pool, (const uint16_t*)pools.v_pool, pools.page_table, ids, steps,
        (int)s.n_head_kv, (int)s.page_size, scale_log2, attn, (int)cap, n_q);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_tile: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    static const bool dbg = std::getenv("MAYA_PROMPT_ATTN_TILE_DEBUG") != nullptr;
    if (dbg) {
        cudaFuncAttributes fa;
        if (cudaFuncGetAttributes(&fa, prompt_attn_tile_kernel) == cudaSuccess)
            std::fprintf(stderr, "tile kernel: threads %d smem %d B; numRegs %d localSize %zu sharedSize %zu maxThreads %d\n",
                         MT_THREADS, bytes, fa.numRegs, (size_t)fa.localSizeBytes, (size_t)fa.sharedSizeBytes,
                         fa.maxThreadsPerBlock);
        int occ = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, prompt_attn_tile_kernel, MT_THREADS, bytes) == cudaSuccess)
            std::fprintf(stderr, "tile kernel: %d blocks/SM\n", occ);
    }
    return true;
}

// Fast GQA-shared per-(q, kvh) sparse WMMA attention (2 MUSA waves = 256 threads, BK = 16, 3 blocks/SM).
// Zero sparse-union overhead: K and V are loaded once per KV head for all 12 Q heads in the group.
constexpr int GQA_BK = 16;

__global__ void __launch_bounds__(256, 3)
prompt_attn_gqa_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_pool,
                       const uint16_t* __restrict__ v_pool, const int32_t* __restrict__ page_table,
                       const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                       int n_head, int n_kv_heads, int page_size, int cap, float scale_log2,
                       float* __restrict__ out) {
    using namespace mtmusa::wmma;
    const int qi = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x;
    const int wave = tid >> 7, tw = tid & 127, lane = tid & 31;
    const int n_ids = __ldg(steps + (size_t)qi * kStepCount + kStepWidth);
    if (n_ids <= 0) {
        for (int i = tid; i < 12 * 256; i += 256)
            out[((size_t)qi * n_head + kvh * 12) * 256 + i] = 0.0f;
        return;
    }

    __shared__ __half qh[16][256];
    __shared__ __half kv[GQA_BK][256];
    __shared__ float part[2][16][GQA_BK];
    __shared__ __half ph[16][GQA_BK];
    __shared__ float s_mrow[16], s_lsum[16], s_alpha[16], s_qmax[16];
    __shared__ long long s_row[GQA_BK];

    const float* qb = q + ((size_t)qi * n_head + kvh * 12) * 256;
    for (int h = (tid >> 5); h < 12; h += 8) {
        float mx = 0.0f;
        for (int d = lane; d < 256; d += 32) mx = fmaxf(mx, fabsf(qb[h * 256 + d]));
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) s_qmax[h] = (mx > 0.0f) ? mx : 1.0f;
    }
    if (tid < 16) { s_mrow[tid] = -INFINITY; s_lsum[tid] = 0.0f; }
    __syncthreads();

    for (int i = tid; i < 16 * 256; i += 256) {
        const int h = i >> 8, d = i & 255;
        qh[h][d] = (h < 12) ? __float2half_rn(qb[h * 256 + d] / s_qmax[h]) : __float2half(0.0f);
    }
    __syncthreads();

    const int d0 = wave * 128;
    fragment<accumulator, 16, 16, 16, float> acc[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) fill_fragment(acc[d], 0.0f);

    const int32_t* q_ids = ids + (size_t)qi * cap;

    for (int c0 = 0; c0 < n_ids; c0 += GQA_BK) {
        const int nb = (n_ids - c0) < GQA_BK ? (n_ids - c0) : GQA_BK;
        if (tid < GQA_BK) {
            long long r = -1;
            if (tid < nb) {
                const int cell = __ldg(q_ids + c0 + tid);
                if (cell >= 0) {
                    const int page = __ldg(page_table + cell / page_size);
                    r = ((long long)page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
            }
            s_row[tid] = r;
        }
        __syncthreads();

        for (int idx = tid; idx < GQA_BK * 32; idx += 256) {
            const int b = idx >> 5, c = idx & 31;
            const long long row = (b < nb) ? s_row[b] : -1;
            *reinterpret_cast<uint4*>(&kv[b][c * 8]) =
                (row >= 0) ? __ldg(reinterpret_cast<const uint4*>(k_pool + row * 256) + c) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        {
            fragment<accumulator, 16, 16, 16, float> qk;
            fill_fragment(qk, 0.0f);
            for (int k = 0; k < 8; ++k) {
                fragment<matrix_a, 16, 16, 16, __half, row_major> fa;
                fragment<matrix_b, 16, 16, 16, __half, col_major> fb;
                load_matrix_sync(fa, &qh[0][d0 + k * 16], 256);
                load_matrix_sync(fb, &kv[0][d0 + k * 16], 256);
                mma_sync(qk, fa, fb, qk);
            }
            store_matrix_sync(&part[wave][0][0], qk, GQA_BK, mem_row_major);
        }
        __syncthreads();

        if (tid < 192) {
            const int r = tid >> 4, c = tid & 15;
            const bool valid = (c < nb && s_row[c] >= 0);
            const float sum_w = valid ? (part[0][r][c] + part[1][r][c]) : 0.0f;
            const float x = valid ? (sum_w * s_qmax[r] * scale_log2) : -INFINITY;
            float mx = x;
            for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = s_mrow[r];
            const float m_new = fmaxf(m_old, mx);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
            const float p = (x != -INFINITY && m_new != -INFINITY) ? exp2f(x - m_new) : 0.0f;
            float lsum_t = p;
            for (int o = 1; o < 16; o <<= 1) lsum_t += __shfl_xor_sync(0xffffffffu, lsum_t, o);
            ph[r][c] = __float2half_rn(p);
            if (c == 0) {
                s_lsum[r] = fmaf(s_lsum[r], alpha, lsum_t);
                s_mrow[r] = m_new;
                s_alpha[r] = alpha;
            }
        } else {
            const int idx = tid - 192;
            const int r = 12 + (idx >> 4), c = idx & 15;
            ph[r][c] = __float2half(0.0f);
            if (c == 0) s_alpha[r] = 0.0f;
        }
        for (int idx = tid; idx < GQA_BK * 32; idx += 256) {
            const int b = idx >> 5, c = idx & 31;
            const long long row = (b < nb) ? s_row[b] : -1;
            *reinterpret_cast<uint4*>(&kv[b][c * 8]) =
                (row >= 0) ? __ldg(reinterpret_cast<const uint4*>(v_pool + row * 256) + c) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        float a[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = s_alpha[(lane >> 3) + 4 * j];
#pragma unroll
        for (int d = 0; d < 8; ++d)
#pragma unroll
            for (int j = 0; j < 4; ++j) { acc[d].x[2 * j] *= a[j]; acc[d].x[2 * j + 1] *= a[j]; }

        fragment<matrix_a, 16, 16, 16, __half, row_major> fph;
        load_matrix_sync(fph, &ph[0][0], GQA_BK);
        for (int d = 0; d < 8; ++d) {
            fragment<matrix_b, 16, 16, 16, __half, row_major> bv;
            load_matrix_sync(bv, &kv[0][d0 + d * 16], 256);
            mma_sync(acc[d], fph, bv, acc[d]);
        }
        __syncthreads();
    }

    float* scr = &part[wave][0][0];
    for (int d = 0; d < 8; ++d) {
        store_matrix_sync(scr, acc[d], 16, mem_row_major);
        __syncthreads();
        for (int idx = tw; idx < 12 * 16; idx += 128) {
            const int r = idx >> 4, c = idx & 15;
            const float l = s_lsum[r];
            out[((size_t)qi * n_head + kvh * 12 + r) * 256 + d0 + d * 16 + c] = (l > 0.0f) ? (scr[r * 16 + c] / l) : 0.0f;
        }
        __syncthreads();
    }
}


// 32x32x16 WMMA GQA-shared prompt attention: 2 adjacent queries (24 Q heads <= 32) x 32 cells per step,
// 4 MUSA waves (512 threads, 64 dims/wave), union kv/part smem (36,384 B -> 2 blocks/SM, loc=0).
__global__ void __launch_bounds__(512, 2)
prompt_attn_gqa_32x32_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_pool,
                             const uint16_t* __restrict__ v_pool, const int32_t* __restrict__ page_table,
                             const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                             int n_head, int n_kv_heads, int page_size, int cap, float scale_log2,
                             float* __restrict__ out, int n_q) {
    using namespace mtmusa::wmma;
    constexpr int TH = 512, NWAVES = 4, DW = 64, DT = 2, KS = 4, BK = 32;

    const int qi0 = blockIdx.x * 2, kvh = blockIdx.y, tid = threadIdx.x;
    const int wave = tid >> 7, tw = tid & 127, subw = tw >> 5, lane = tid & 31;
    const int n0 = __ldg(steps + (size_t)qi0 * kStepCount + kStepWidth);
    const int n1 = (qi0 + 1 < n_q) ? __ldg(steps + (size_t)(qi0 + 1) * kStepCount + kStepWidth) : 0;
    const int n_max = n0 > n1 ? n0 : n1;
    if (n_max <= 0) {
        for (int ql = 0; ql < 2; ++ql)
            if (qi0 + ql < n_q)
                for (int i = tid; i < 12 * 256; i += TH)
                    out[((size_t)(qi0 + ql) * n_head + kvh * 12) * 256 + i] = 0.0f;
        return;
    }

    __shared__ __half qh[32][256];      // 16 KB: rows 0..11 = q0, rows 16..27 = q1
    __shared__ union {
        __half kv[BK][264];             // 16.5 KB (8-half pad avoids bank conflicts)
        float part[NWAVES][32][BK];     // 16 KB (reuses kv after QK finishes reading kv)
    } u;
    __shared__ __half ph[32][BK];       // 2 KB
    __shared__ float s_mrow[32], s_lsum[32], s_alpha[32], s_qmax[32];
    __shared__ long long s_row[2][BK];
    __shared__ int s_same;

    for (int idx = (tid >> 5); idx < 24; idx += 16) {
        const int ql = (idx < 12) ? 0 : 1;
        const int h = ql ? (idx - 12) : idx;
        const int row = ql * 16 + h;
        float mx = 0.0f;
        if (qi0 + ql < n_q) {
            const float* qb = q + ((size_t)(qi0 + ql) * n_head + kvh * 12 + h) * 256;
            for (int d = lane; d < 256; d += 32) mx = fmaxf(mx, fabsf(qb[d]));
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        }
        if (lane == 0) s_qmax[row] = (mx > 0.0f) ? mx : 1.0f;
    }
    if (tid < 32) { s_mrow[tid] = -INFINITY; s_lsum[tid] = 0.0f; }
    __syncthreads();
    for (int i = tid; i < 32 * 256; i += TH) {
        const int row = i >> 8, d = i & 255, ql = row >> 4, h = row & 15;
        if (h < 12 && (qi0 + ql) < n_q) {
            const float* qb = q + ((size_t)(qi0 + ql) * n_head + kvh * 12 + h) * 256;
            qh[row][d] = __float2half_rn(qb[d] / s_qmax[row]);
        } else {
            qh[row][d] = __float2half(0.0f);
        }
    }
    __syncthreads();

    const int d0 = wave * DW;
    fragment<accumulator, 32, 32, 16, float> acc[DT];
#pragma unroll
    for (int d = 0; d < DT; ++d) fill_fragment(acc[d], 0.0f);

    for (int c0 = 0; c0 < n_max; c0 += BK) {
        const int nb0 = (n0 > c0) ? ((n0 - c0) < BK ? (n0 - c0) : BK) : 0;
        const int nb1 = (n1 > c0) ? ((n1 - c0) < BK ? (n1 - c0) : BK) : 0;
        if (tid < 2 * BK) {
            const int ql = tid >> 5, b = tid & 31, nbq = ql ? nb1 : nb0;
            long long r = -1;
            if (b < nbq) {
                const int cell = __ldg(ids + (size_t)(qi0 + ql) * cap + c0 + b);
                if (cell >= 0) {
                    const int page = __ldg(page_table + cell / page_size);
                    r = ((long long)page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
            }
            s_row[ql][b] = r;
        }
        if (tid == 0) s_same = 1;
        __syncthreads();
        if (tid < BK && s_row[0][tid] != s_row[1][tid]) s_same = 0;
        __syncthreads();

        const int n_passes = s_same ? 1 : 2;
        for (int pass = 0; pass < n_passes; ++pass) {
            for (int idx = tid; idx < BK * 32; idx += TH) {
                const int b = idx >> 5, c = idx & 31;
                const long long row = s_row[pass][b];
                *reinterpret_cast<uint4*>(&u.kv[b][c * 8]) =
                    (row >= 0) ? __ldg(reinterpret_cast<const uint4*>(k_pool + row * 256) + c) : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
            fragment<accumulator, 32, 32, 16, float> qk;
            fill_fragment(qk, 0.0f);
            for (int k = 0; k < KS; ++k) {
                fragment<matrix_a, 32, 32, 16, __half, row_major> fa;
                fragment<matrix_b, 32, 32, 16, __half, col_major> fb;
                load_matrix_sync(fa, &qh[0][d0 + k * 16], 256);
                load_matrix_sync(fb, &u.kv[0][d0 + k * 16], 264);
                mma_sync(qk, fa, fb, qk);
            }
            __syncthreads();
            store_matrix_sync(&u.part[wave][0][0], qk, BK, mem_row_major);
            __syncthreads();
            const int r_start = s_same ? 0 : (pass * 16);
            const int r_end   = s_same ? 32 : (pass * 16 + 16);
            for (int row = r_start + (tid >> 5); row < r_end; row += 16) {
                const int ql = row >> 4, h = row & 15;
                if (h < 12) {
                    const int nbq = ql ? nb1 : nb0;
                    const bool valid = (lane < nbq && s_row[ql][lane] >= 0);
                    const float sum_w = valid ? (u.part[0][row][lane] + u.part[1][row][lane] + u.part[2][row][lane] + u.part[3][row][lane]) : 0.0f;
                    const float x = valid ? (sum_w * s_qmax[row] * scale_log2) : -INFINITY;
                    float mx = x;
                    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float m_old = s_mrow[row], m_new = fmaxf(m_old, mx);
                    const float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                    const float p = (x != -INFINITY && m_new != -INFINITY) ? exp2f(x - m_new) : 0.0f;
                    float lsum_t = p;
                    for (int o = 16; o > 0; o >>= 1) lsum_t += __shfl_xor_sync(0xffffffffu, lsum_t, o);
                    ph[row][lane] = __float2half_rn(p);
                    if (lane == 0) { s_lsum[row] = fmaf(s_lsum[row], alpha, lsum_t); s_mrow[row] = m_new; s_alpha[row] = alpha; }
                } else {
                    ph[row][lane] = __float2half(0.0f);
                    if (lane == 0) s_alpha[row] = 0.0f;
                }
            }
            __syncthreads();
        }

        {
            float a[4];
            const int r0 = (subw >> 1) * 4 + (lane >> 3);
#pragma unroll
            for (int j = 0; j < 4; ++j) a[j] = s_alpha[r0 + 8 * j];
#pragma unroll
            for (int d = 0; d < DT; ++d)
#pragma unroll
                for (int j = 0; j < 4; ++j) { acc[d].x[2 * j] *= a[j]; acc[d].x[2 * j + 1] *= a[j]; }
        }

        for (int pass = 0; pass < n_passes; ++pass) {
            for (int idx = tid; idx < BK * 32; idx += TH) {
                const int b = idx >> 5, c = idx & 31;
                const long long row = s_row[pass][b];
                *reinterpret_cast<uint4*>(&u.kv[b][c * 8]) =
                    (row >= 0) ? __ldg(reinterpret_cast<const uint4*>(v_pool + row * 256) + c) : make_uint4(0, 0, 0, 0);
            }
            if (!s_same) {
                if (pass == 0) {
                    for (int idx = tid; idx < 16 * 32; idx += TH) {
                        const int r = idx >> 5, c = idx & 31;
                        qh[12 + (idx >> 8)][idx & 255] = ph[16 + r][c];
                        ph[16 + r][c] = __float2half(0.0f);
                    }
                } else {
                    for (int idx = tid; idx < 16 * 32; idx += TH) {
                        const int r = idx >> 5, c = idx & 31;
                        ph[16 + r][c] = qh[12 + (idx >> 8)][idx & 255];
                        qh[12 + (idx >> 8)][idx & 255] = __float2half(0.0f);
                        ph[r][c] = __float2half(0.0f);
                    }
                }
            }
            __syncthreads();
            for (int k = 0; k < 2; ++k) {
                fragment<matrix_a, 32, 32, 16, __half, row_major> fph;
                load_matrix_sync(fph, &ph[0][k * 16], BK);
                for (int d = 0; d < DT; ++d) {
                    fragment<matrix_b, 32, 32, 16, __half, row_major> bv;
                    load_matrix_sync(bv, &u.kv[k * 16][d0 + d * 32], 264);
                    mma_sync(acc[d], fph, bv, acc[d]);
                }
            }
            __syncthreads();
        }
    }

    {
        const int r0 = (subw >> 1) * 4 + (lane >> 3);
        const int col0 = (subw & 1) * 8 + (lane & 7);
        for (int d = 0; d < DT; ++d) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = r0 + 8 * j;
                const int ql = row >> 4, h = row & 15;
                if (h < 12 && (qi0 + ql) < n_q) {
                    const float invl = (s_lsum[row] > 0.0f) ? (1.0f / s_lsum[row]) : 0.0f;
                    const size_t base = ((size_t)(qi0 + ql) * n_head + kvh * 12 + h) * 256 + d0 + d * 32 + col0;
                    out[base]      = acc[d].x[2 * j] * invl;
                    out[base + 16] = acc[d].x[2 * j + 1] * invl;
                }
            }
        }
    }
}

bool launch_gqa(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    if (s.head_dim != 256 || s.n_head != 12 * s.n_head_kv || s.n_head_kv <= 0) return false;
    if (pools.k_pool == nullptr || pools.v_pool == nullptr || pools.k_q != nullptr || pools.k_q4 != nullptr) return false;
    if (pools.page_table == nullptr || ids == nullptr || steps == nullptr || cap <= 0) return false;
    const float scale_log2 = 1.4426950408889634f / sqrtf(256.0f);
    static const int gqa_mode = [] {
        const char* v = std::getenv("MAYA_PROMPT_ATTN_GQA");
        return v ? std::atoi(v) : 1;
    }();
    if (gqa_mode == 2) {
        prompt_attn_gqa_kernel<<<dim3((unsigned)n_q, (unsigned)s.n_head_kv), 256, 0, st>>>(
            q, (const uint16_t*)pools.k_pool, (const uint16_t*)pools.v_pool, pools.page_table, ids, steps,
            (int)s.n_head, (int)s.n_head_kv, (int)s.page_size, (int)cap, scale_log2, attn);
    } else {
        prompt_attn_gqa_32x32_kernel<<<dim3((unsigned)((n_q + 1) / 2), (unsigned)s.n_head_kv), 512, 0, st>>>(
            q, (const uint16_t*)pools.k_pool, (const uint16_t*)pools.v_pool, pools.page_table, ids, steps,
            (int)s.n_head, (int)s.n_head_kv, (int)s.page_size, (int)cap, scale_log2, attn, (int)n_q);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_gqa: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#endif  // defined(STRATA_USE_MUSA)

}  // namespace

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
#if defined(STRATA_USE_MUSA)
    {
        static const bool gqa_on = [] {
            const char* v = std::getenv("MAYA_PROMPT_ATTN_GQA");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (gqa_on && launch_gqa(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream)) return true;
        static const bool tile_on = [] {
            const char* v = std::getenv("MAYA_PROMPT_ATTN_TILE");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (tile_on && launch_tile(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream)) return true;
        return false;
    }
#endif
    {   // sm_80 or newer (the MMA and cp.async above); an older card keeps the old kernel
        static int cc_major[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        if (cc_major[dev] == 0) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            cc_major[dev] = major;
        }
        if (cc_major[dev] < 8) return false;
    }
#if defined(__HIPCC__)
    return false;   // the tensor-core kernel is compiled out on AMD (its major version is not a CUDA sm)
#endif
    if (pools.k_q4 != nullptr || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids ||
        !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) {   // hybrid K8V4: int8 K + dequantized-q4 V
        if (!pools.k_scale) return false;
        return launch<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        // MAYA_PROMPT_ATTN_V1=1 (debug): the first version, same accuracy, another summation order - the control
        // for how far the model amplifies an FP32-level change
        static const bool v1 = std::getenv("MAYA_PROMPT_ATTN_V1") != nullptr;
        if (v1) return launch<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        return launch_i8(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    return launch<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
}


#if defined(STRATA_USE_MUSA)
// ---- dense-base prompt attention kernels (see include/strata/prefill/qsa_dense.hpp) ----------------------------
//
// Why a second MUSA path: the tile kernel above is limited by shared-memory bandwidth, not tensor-core
// throughput (load_matrix_sync reads 4 KB of shared memory per 16x16 fragment for 512 B of data, and MUSA's
// shared memory moves ~27 B/cycle/SM).  The selection dump shows a better shape for this prompt: every
// full-width query selects the same 2048-cell prefix (cells 0..2047) plus 3 cells from {2048,2049,2050} and
// {pos-2,pos-1,pos}.  Attention over the shared prefix is then dense GEMMs through muBLAS with no mask at all
// for full-width queries, and a small FP32 tail kernel for the <=3 remaining cells (which includes the tie-fill
// cells 2048..2050, so the base is exactly 2048 and every GEMM dimension is a multiple of 128).
//   dense_check_kernel  verify the structure (ids[0..min(w,2048)-1] == 0.., the rest among {2048,2049,2050} and
//                       {pos-2,pos-1,pos}, at most 3) and build per-query tail lists; violation -> fall back
//   dense_qsplit_kernel Q [nq][24][256] fp32 -> qcat [nq][12][512] fp16: per row [qhi | qlo] of q * scale_log2,
//                       so one GEMM over K=512 computes the log2 scores (QK hi+lo in a single product)
//   dense_gather_k_kernel / dense_gather_vt_kernel  base cells -> kbase2 [sp][512] ([K | K]) and
//                       vt2 [256][2*sp] ([V^T | V^T]) so one GEMM over K=2*sp computes (Phi + Plo) V^T
//   dense_softmax_full_kernel  base 2048, sp 2048: one pass over S, each lane owns two adjacent cells (float2
//                       loads, packed __half2 stores), P hi/lo written into Pcat [rows][2*sp]
//   dense_softmax_kernel  the same for a general base (< 2048, short contexts), two passes over S
//   dense_tail_kernel     merge the <=3 selected cells beyond the base (FP32 q.k, FP16 K/V rows)
constexpr int DQ_HD = 256;
constexpr int DQ_G = 12;
constexpr int DQ_INFO = 6;      // per query: width, (unused), 3 tail cells, tail count
constexpr int DQ_QKDIM = 2 * DQ_HD;            // 512: [qhi | qlo] and [K | K]
constexpr int DQ_FULL_BASE = 2048;             // the shared prefix
constexpr int DQ_FULL_SP = 2048;               // base 2048: GEMM N and K are multiples of 128

__device__ __forceinline__ int dq_find(const int32_t* __restrict__ sel, int w, int c) {
    int lo = 0, hi = w - 1;
    while (lo <= hi) {
        const int m = (lo + hi) >> 1;
        const int v = __ldg(sel + m);
        if (v == c) return 1;
        if (v < c) lo = m + 1;
        else hi = m - 1;
    }
    return 0;
}

__global__ void __launch_bounds__(32) dense_check_kernel(const int32_t* __restrict__ ids,
                                                         const int32_t* __restrict__ steps, int cap, int64_t n_q,
                                                         int64_t pos0, int base_cells, int32_t* __restrict__ info,
                                                         int32_t* __restrict__ flag) {
    __shared__ int bad;
    const int i = blockIdx.x;
    const int t = threadIdx.x;
    if (i >= n_q) return;
    if (t == 0) bad = 0;
    __syncthreads();
    const int64_t pos = pos0 + i;
    const int w = (int)__ldg(steps + (int64_t)i * kStepCount + kStepWidth);
    const int32_t* sel = ids + (int64_t)i * cap;
    const int np = w < base_cells ? w : base_cells;
    for (int j = t; j < np; j += 32)
        if (__ldg(sel + j) != j) bad = 1;
    __syncthreads();
    if (t != 0) return;
    int ok = bad == 0;
    if (ok) {
        for (int j = 0; j < w; ++j) {
            const int c = __ldg(sel + j);
            if (c < base_cells) continue;
            if (c == pos - 2 || c == pos - 1 || c == pos) continue;
            if (base_cells == DQ_FULL_BASE && c >= 2048 && c <= 2050) continue;
            ok = 0;
            break;
        }
    }
    int nt = 0;
    int32_t* out = info + (int64_t)i * DQ_INFO;
    if (ok) {
        // everything beyond the prefix is the tail: <= 3 cells (the tie-fill cells 2048..2050 and/or the recents)
        for (int j = np; j < w; ++j) {
            if (nt >= 3) { ok = 0; break; }
            out[2 + nt++] = __ldg(sel + j);
        }
    }
    out[0] = w;
    out[1] = 0;
    out[5] = ok ? nt : 0;
    for (int k = 2 + (ok ? nt : 0); k < 5; ++k) out[k] = -1;
    if (!ok) flag[0] = 1;
}

// Q rows -> qcat [nq][12][512] fp16: [qhi | qlo] of q * g (g = log2(e)/16).
__global__ void __launch_bounds__(256) dense_qsplit_kernel(const float* __restrict__ q, int64_t q0, int nq, int kvh,
                                                            float g, uint16_t* __restrict__ qcat) {
    const int i = blockIdx.x;
    const int t = threadIdx.x;
    if (i >= nq) return;
    const float2* src = reinterpret_cast<const float2*>(q + ((q0 + i) * 24 + kvh * DQ_G) * DQ_HD);
    __half* dst = reinterpret_cast<__half*>(qcat + (size_t)i * DQ_G * DQ_QKDIM);
    for (int k = t; k < DQ_G * DQ_HD / 2; k += 256) {
        const float2 x = src[k];
        const float gx = x.x * g, gy = x.y * g;
        const __half2 hi = __floats2half2_rn(gx, gy);
        const float2 f = __half22float2(hi);
        const __half2 lo = __floats2half2_rn(gx - f.x, gy - f.y);
        const int row = k / (DQ_HD / 2), d2 = (k % (DQ_HD / 2)) * 2;
        *reinterpret_cast<__half2*>(dst + (size_t)row * DQ_QKDIM + d2) = hi;
        *reinterpret_cast<__half2*>(dst + (size_t)row * DQ_QKDIM + DQ_HD + d2) = lo;
    }
}

// K rows of cells 0..cells-1 -> kbase2 [sp][512] with each row duplicated ([K | K]).
__global__ void __launch_bounds__(256) dense_gather_k_kernel(const uint16_t* __restrict__ kpool,
                                                             const int32_t* __restrict__ pt, int nkv, int ps,
                                                             int kvh, int cells, uint16_t* __restrict__ kbase2) {
    const int t = threadIdx.x;
    const int c = blockIdx.x * 8 + (t >> 5), pc = t & 31;
    if (c >= cells) return;
    const int32_t page = __ldg(pt + c / ps);
    const long long row = ((long long)page * nkv + kvh) * ps + (c % ps);
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(kpool + (size_t)row * DQ_HD) + pc);
    uint4* dst = reinterpret_cast<uint4*>(kbase2 + (size_t)c * DQ_QKDIM);
    dst[pc] = v;
    dst[32 + pc] = v;
}

// V rows of cells 0..cells-1 -> vt2 [256][2*sp] with both halves holding V^T ([V^T | V^T]); 32x32 smem tiles.
__global__ void __launch_bounds__(256) dense_gather_vt_kernel(const uint16_t* __restrict__ vpool,
                                                              const int32_t* __restrict__ pt, int nkv, int ps,
                                                              int kvh, int cells, int sp, uint16_t* __restrict__ vt2) {
    __shared__ uint16_t tile[32][33];
    const int c0 = blockIdx.x * 32, d0 = blockIdx.y * 32;
    const int t = threadIdx.x;
    {
        const int cell = t >> 3, j = t & 7;
        const int c = c0 + cell;
        uint16_t vals[4] = {0, 0, 0, 0};
        if (c < cells) {
            const int32_t page = __ldg(pt + c / ps);
            const long long row = ((long long)page * nkv + kvh) * ps + (c % ps);
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(vpool + (size_t)row * DQ_HD + d0 + j * 4));
            vals[0] = (uint16_t)(raw.x & 0xffffu);
            vals[1] = (uint16_t)(raw.x >> 16);
            vals[2] = (uint16_t)(raw.y & 0xffffu);
            vals[3] = (uint16_t)(raw.y >> 16);
        }
        for (int k = 0; k < 4; ++k) tile[cell][j * 4 + k] = vals[k];
    }
    __syncthreads();
    {
        const int d = t >> 3, cg = t & 7;
        uint16_t vals[4];
        for (int k = 0; k < 4; ++k) vals[k] = tile[cg * 4 + k][d];
        const int stride = 2 * sp;
        for (int k = 0; k < 4; ++k) {
            const int c = c0 + cg * 4 + k;
            if (c < sp) {
                vt2[(size_t)(d0 + d) * stride + c] = vals[k];
                vt2[(size_t)(d0 + d) * stride + sp + c] = vals[k];
            }
        }
    }
}

// Full-width softmax (base 2048, sp 2048): one pass over S, two adjacent cells per lane (float2 loads, packed
// __half2 stores), 32 steps cover the 2048 base cells; P hi/lo go into Pcat [rows][2*sp] (hi at c, lo at sp+c).
// Full-width queries select all 2048 base cells, so there is no mask; the chunk's early identity queries
// (w < 2048) are masked by c < w.
__global__ void __launch_bounds__(256) dense_softmax_full_kernel(const float* __restrict__ S, int rows,
                                                                 const int32_t* __restrict__ info,
                                                                 uint16_t* __restrict__ Pcat,
                                                                 float* __restrict__ mbuf, float* __restrict__ lbuf) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;
    const int qi = r / DQ_G;
    const int w = info[qi * DQ_INFO + 0];
    const float* srow = S + (size_t)r * DQ_FULL_SP;
    __half* prow = reinterpret_cast<__half*>(Pcat + (size_t)r * 2 * DQ_FULL_SP);
    float2 x[32];
    if (w >= DQ_FULL_BASE) {
#pragma unroll
        for (int j = 0; j < 32; ++j) x[j] = *reinterpret_cast<const float2*>(srow + j * 64 + 2 * lane);
    } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int c = j * 64 + 2 * lane;
            float2 v;
            if (c + 1 < w) v = *reinterpret_cast<const float2*>(srow + c);
            else if (c < w) { v.x = __ldg(srow + c); v.y = -INFINITY; }
            else { v.x = -INFINITY; v.y = -INFINITY; }
            x[j] = v;
        }
    }
    float mx = fmaxf(x[0].x, x[0].y);
#pragma unroll
    for (int j = 1; j < 32; ++j) mx = fmaxf(mx, fmaxf(x[j].x, x[j].y));
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int c = j * 64 + 2 * lane;
        const float p0 = (x[j].x == -INFINITY) ? 0.0f : exp2f(x[j].x - mx);
        const float p1 = (x[j].y == -INFINITY) ? 0.0f : exp2f(x[j].y - mx);
        const float ps0 = p0 * 16384.0f, ps1 = p1 * 16384.0f;
        const __half2 hi = __floats2half2_rn(ps0, ps1);
        const float2 f = __half22float2(hi);
        const __half2 lo = __floats2half2_rn(ps0 - f.x, ps1 - f.y);
        *reinterpret_cast<__half2*>(prow + c) = hi;
        *reinterpret_cast<__half2*>(prow + DQ_FULL_SP + c) = lo;
        sum += p0 + p1;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) {
        mbuf[r] = mx;
        lbuf[r] = sum;
    }
}

// The same for a general base (< 2048, short contexts): two passes over S, P hi/lo into Pcat [rows][2*sp].
__global__ void __launch_bounds__(256) dense_softmax_kernel(const float* __restrict__ S, int rows, int base_cells,
                                                             int sp, const int32_t* __restrict__ info,
                                                             uint16_t* __restrict__ Pcat, float* __restrict__ mbuf,
                                                             float* __restrict__ lbuf) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;
    const int qi = r / DQ_G;
    const int w = info[qi * DQ_INFO + 0];
    const float* srow = S + (size_t)r * sp;
    __half* prow = reinterpret_cast<__half*>(Pcat + (size_t)r * 2 * sp);
    const int maxj = (sp + 31) >> 5;
    float mx = -INFINITY;
    for (int j = 0; j < maxj; ++j) {
        const int c = j * 32 + lane;
        const float sc = c < w ? __ldg(srow + c) : -INFINITY;
        mx = fmaxf(mx, sc);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0.0f;
    for (int j = 0; j < maxj; ++j) {
        const int c = j * 32 + lane;
        if (c >= sp) continue;
        const float p = (c < w && mx != -INFINITY) ? exp2f(__ldg(srow + c) - mx) : 0.0f;
        const float ps = p * 16384.0f;
        const __half hi = __float2half_rn(ps);
        prow[c] = hi;
        prow[c + sp] = __float2half_rn(ps - __half2float(hi));
        sum += p;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) {
        mbuf[r] = mx;
        lbuf[r] = sum;
    }
}

// merge the query's <=3 selected cells beyond the base (tie-fill cells 2048..2050 and/or recent cells) into the
// GEMM output and normalise.  Vectorised: each lane owns 8 consecutive dims (two float4 for q / O / attn, one
// uint4 for a K or V row's 8 halves), instead of eight strided scalar loads.
__device__ __forceinline__ void dq_unpack_u4(const uint4 u, float* f) {
    const unsigned short h[8] = {(unsigned short)(u.x & 0xffffu), (unsigned short)(u.x >> 16),
                                 (unsigned short)(u.y & 0xffffu), (unsigned short)(u.y >> 16),
                                 (unsigned short)(u.z & 0xffffu), (unsigned short)(u.z >> 16),
                                 (unsigned short)(u.w & 0xffffu), (unsigned short)(u.w >> 16)};
#pragma unroll
    for (int k = 0; k < 8; ++k) f[k] = __half2float(__ushort_as_half(h[k]));
}

__global__ void __launch_bounds__(384) dense_tail_kernel(const float* __restrict__ q, int64_t q0, int nq, int kvh,
                                                          const uint16_t* __restrict__ kpool,
                                                          const uint16_t* __restrict__ vpool,
                                                          const int32_t* __restrict__ pt, int nkv, int ps,
                                                          const int32_t* __restrict__ info,
                                                          const float* __restrict__ O, const float* __restrict__ mbuf,
                                                          const float* __restrict__ lbuf, float* __restrict__ attn,
                                                          float g) {
    const int i = blockIdx.x;
    if (i >= nq) return;
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (h >= DQ_G) return;
    const int r = i * DQ_G + h;
    const int nt = info[i * DQ_INFO + 5];
    const int64_t qi = q0 + i;
    const int d0 = lane * 8;
    const float* orow = O + (size_t)r * DQ_HD + d0;
    float* arow = attn + (qi * 24 + kvh * DQ_G + h) * DQ_HD + d0;
    if (nt == 0) {   // identity query: O / l is already the exact answer
        const float l = lbuf[r];
        const float inv = (l > 0.0f) ? (1.0f / (16384.0f * l)) : 0.0f;
        const float4 oa = *reinterpret_cast<const float4*>(orow), ob = *reinterpret_cast<const float4*>(orow + 4);
        *reinterpret_cast<float4*>(arow) = make_float4(oa.x * inv, oa.y * inv, oa.z * inv, oa.w * inv);
        *reinterpret_cast<float4*>(arow + 4) = make_float4(ob.x * inv, ob.y * inv, ob.z * inv, ob.w * inv);
        return;
    }
    const float* qrow = q + (qi * 24 + kvh * DQ_G + h) * DQ_HD + d0;
    const float4 qa = *reinterpret_cast<const float4*>(qrow), qb = *reinterpret_cast<const float4*>(qrow + 4);
    const float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float st[3];
    long long trow[3];
    for (int t = 0; t < nt; ++t) {
        const int cell = info[i * DQ_INFO + 2 + t];
        const int32_t page = __ldg(pt + cell / ps);
        const long long row = ((long long)page * nkv + kvh) * ps + (cell % ps);
        trow[t] = row;
        const uint4 kr = __ldg(reinterpret_cast<const uint4*>(kpool + (size_t)row * DQ_HD + d0));
        float kv[8];
        dq_unpack_u4(kr, kv);
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) dot += qv[k] * kv[k];
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        st[t] = dot * g;
    }
    const float mb = mbuf[r], lb = lbuf[r];
    float mn = mb;
    for (int t = 0; t < nt; ++t) mn = fmaxf(mn, st[t]);
    const float scale = (mb == -INFINITY) ? 0.0f : exp2f(mb - mn);
    float ptl[3];
    float sumt = 0.0f;
    for (int t = 0; t < nt; ++t) {
        ptl[t] = exp2f(st[t] - mn);
        sumt += ptl[t];
    }
    const float denom = lb * scale + sumt;
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
    const float4 oa = *reinterpret_cast<const float4*>(orow), ob = *reinterpret_cast<const float4*>(orow + 4);
    float acc[8];
    const float o[8] = {oa.x, oa.y, oa.z, oa.w, ob.x, ob.y, ob.z, ob.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = o[k] * (1.0f / 16384.0f) * scale;
    for (int t = 0; t < nt; ++t) {
        const uint4 vr = __ldg(reinterpret_cast<const uint4*>(vpool + (size_t)trow[t] * DQ_HD + d0));
        float vv[8];
        dq_unpack_u4(vr, vv);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += ptl[t] * vv[k];
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] *= inv;
    *reinterpret_cast<float4*>(arow) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(arow + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

void dense_check(const int32_t* ids, const int32_t* steps, int cap, int64_t n_q, int64_t pos0, int base_cells,
                 int32_t* info, int32_t* flag, cudaStream_t st) {
    dense_check_kernel<<<(unsigned)n_q, 32, 0, st>>>(ids, steps, cap, n_q, pos0, base_cells, info, flag);
}
void dense_qsplit(const float* q, int64_t q0, int nq, int kvh, float g, uint16_t* qcat, cudaStream_t st) {
    dense_qsplit_kernel<<<(unsigned)nq, 256, 0, st>>>(q, q0, nq, kvh, g, qcat);
}
void dense_gather_k(const uint16_t* kpool, const int32_t* pt, int nkv, int ps, int kvh, int cells, uint16_t* kbase2,
                    cudaStream_t st) {
    dense_gather_k_kernel<<<(unsigned)((cells + 7) / 8), 256, 0, st>>>(kpool, pt, nkv, ps, kvh, cells, kbase2);
}
void dense_gather_vt(const uint16_t* vpool, const int32_t* pt, int nkv, int ps, int kvh, int cells, int sp,
                     uint16_t* vt2, cudaStream_t st) {
    dense_gather_vt_kernel<<<dim3((unsigned)((cells + 31) / 32), 8u), 256, 0, st>>>(vpool, pt, nkv, ps, kvh, cells,
                                                                                    sp, vt2);
}
void dense_softmax_full(const float* S, int rows, const int32_t* info, uint16_t* Pcat, float* mbuf, float* lbuf,
                        cudaStream_t st) {
    dense_softmax_full_kernel<<<(unsigned)((rows + 7) / 8), 256, 0, st>>>(S, rows, info, Pcat, mbuf, lbuf);
}
void dense_softmax(const float* S, int rows, int base_cells, int sp, const int32_t* info, uint16_t* Pcat,
                   float* mbuf, float* lbuf, cudaStream_t st) {
    dense_softmax_kernel<<<(unsigned)((rows + 7) / 8), 256, 0, st>>>(S, rows, base_cells, sp, info, Pcat, mbuf,
                                                                     lbuf);
}
void dense_tail(const float* q, int64_t q0, int nq, int kvh, const uint16_t* kpool, const uint16_t* vpool,
                const int32_t* pt, int nkv, int ps, const int32_t* info, const float* O, const float* mbuf,
                const float* lbuf, float* attn, float g, cudaStream_t st) {
    dense_tail_kernel<<<(unsigned)nq, 384, 0, st>>>(q, q0, nq, kvh, kpool, vpool, pt, nkv, ps, info, O, mbuf, lbuf,
                                                     attn, g);
}
#endif  // defined(STRATA_USE_MUSA)

}  // namespace strata::kernels
