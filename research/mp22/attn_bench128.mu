// QSA decode attention (fp16 paged KV, 32K context): engine qsa_decode_attn_batch against variants that split the
// 12 query heads over 2 or 3 blocks (halving/thirding the per-block shared memory) and/or prefetch the next cell's
// K/V.  Every variant keeps the per-cell/per-head summation order; output is compared bitwise.
// Build (from worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -Iinclude/strata/musa_compat -Iinclude \
//       -I/usr/local/musa/include -Ithird_party/ggml -include include/strata/musa_compat/cuda_runtime.h -x musa \
//       research/mp22/attn_bench.mu -x none build-musa/libstrata_kernels.a build-musa/libstrata_mmq.a \
//       -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/attnbench
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/attnbench
#include <musa_fp16.h>
#include <musa_runtime.h>
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace strata::kernels;
static constexpr int HD = 256, G = 12, CHUNK = 128, THREADS = 256, WARPS = 8;
static constexpr int NKV = 2, R = 4, PS = 4, MAXC = 73728, CAP = 2051, TQ = 8;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x; out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ float load_v(const QsaAttnPools& p, long long row, int t) {
    return __half2float(__ushort_as_half(p.v_pool[row * HD + t]));
}

template<int HSPLIT, int PRE>
__global__ void __launch_bounds__(THREADS) attn_var_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                           const int32_t* __restrict__ ids,
                                                           const int32_t* __restrict__ step, int n_kv_heads,
                                                           int page_size, float scale, float* __restrict__ part_acc,
                                                           float* __restrict__ part_m, float* __restrict__ part_l,
                                                           int n_chunks, int cap, long long scratch_stride) {
    constexpr int GH = G / HSPLIT;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[GH][HD];
    __shared__ float sp[GH][CHUNK];
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y / HSPLIT, hpart = blockIdx.y % HSPLIT;
    const int hbase = hpart * GH;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < GH) { part_m[slot * G + hbase + t] = -FLT_MAX; part_l[slot * G + hbase + t] = 0.0f; }
        return;
    }
    for (int i = t; i < GH * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G + hbase + i / HD) * HD + i % HD];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    if constexpr (PRE == 0) {
        for (int c = warp; c < CHUNK; c += WARPS) {
            if (c >= n_here) { if (lane < GH) sp[lane][c] = -FLT_MAX; continue; }
            float k8[8];
            load8_f16(p, false, srow[c], lane * 8, k8);
#pragma unroll
            for (int h = 0; h < GH; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                s = warp_sum(s);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
    } else {
        float kc[8], kn[8];
        const int cfirst = warp;
        if (cfirst < n_here) load8_f16(p, false, srow[cfirst], lane * 8, kc);
        for (int c = cfirst; c < CHUNK; c += WARPS) {
            const int cn = c + WARPS;
            if (cn < n_here) load8_f16(p, false, srow[cn], lane * 8, kn);
            if (c < n_here) {
#pragma unroll
                for (int h = 0; h < GH; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    float s = kc[0] * qa.x + kc[1] * qa.y + kc[2] * qa.z + kc[3] * qa.w +
                              kc[4] * qb.x + kc[5] * qb.y + kc[6] * qb.z + kc[7] * qb.w;
                    s = warp_sum(s);
                    if (lane == 0) sp[h][c] = s * scale;
                }
            } else if (lane < GH) sp[lane][c] = -FLT_MAX;
            if (cn < n_here) {
#pragma unroll
                for (int j = 0; j < 8; ++j) kc[j] = kn[j];
            }
        }
    }
    __syncthreads();
    for (int h = warp; h < GH; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + hbase + h] = m; part_l[slot * G + hbase + h] = l; }
    }
    __syncthreads();
    float acc[GH];
#pragma unroll
    for (int h = 0; h < GH; ++h) acc[h] = 0.0f;
    if constexpr (PRE == 0) {
        for (int c = 0; c < n_here; ++c) {
            const float v = load_v(p, srow[c], t);
#pragma unroll
            for (int h = 0; h < GH; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
        }
    } else {
        float v = load_v(p, srow[0], t);
        for (int c = 0; c < n_here; ++c) {
            const float vn = (c + 1 < n_here) ? load_v(p, srow[c + 1], t) : 0.0f;
#pragma unroll
            for (int h = 0; h < GH; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
            v = vn;
        }
    }
#pragma unroll
    for (int h = 0; h < GH; ++h) part_acc[((size_t) slot * G + hbase + h) * HD + t] = acc[h];
}
__global__ void __launch_bounds__(HD) merge_kernel(const float* __restrict__ part_acc,
                                                   const float* __restrict__ part_m,
                                                   const float* __restrict__ part_l, int n_chunks,
                                                   float* __restrict__ attn, long long scratch_stride) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x, kvh = h / G, hl = h % G, d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}
__global__ void flush_kernel(const uint4* __restrict__ p, size_t n4, float* __restrict__ out) {
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i); acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) out[0] = 1.0f;
}
static uint32_t g_rng = 9871u;
static uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }
static float frand() { return ((int) (rnd() % 2001) - 1000) / 1000.0f; }
static std::vector<int32_t> make_ids(const QsaShapes& s, int n_kv, int seed) {
    const int n_bid = n_kv / R;
    const int width = (int) qsa_selection_width(n_kv, s);
    std::vector<int32_t> ids;
    std::vector<int> pool(n_bid);
    for (int i = 0; i < n_bid; ++i) pool[i] = i;
    g_rng = 4242u + seed;
    for (int i = 0; i < 512 && i < n_bid; ++i) {
        int j = i + (int) (rnd() % (uint32_t) (n_bid - i));
        std::swap(pool[i], pool[j]);
    }
    std::vector<int> sel(pool.begin(), pool.begin() + std::min(512, n_bid));
    std::sort(sel.begin(), sel.end());
    for (int b : sel) for (int c = 0; c < R; ++c) ids.push_back(b * R + c);
    const int extra = width - (int) ids.size();
    if (extra > 0) {
        int b = n_bid - 1;
        if (!sel.empty() && sel.back() == b) b = n_bid - 2;
        for (int c = 0; c < extra && b >= 0; ++c) ids.push_back(b * R + c);
    }
    std::sort(ids.begin(), ids.end());
    ids.resize(std::min((int) ids.size(), width));
    return ids;
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    musaStream_t st; musaStreamCreate(&st);
    musaEvent_t e0, e1; musaEventCreate(&e0); musaEventCreate(&e1);
    uint4* fbuf; float* sink; size_t fl = 64ull << 20;
    musaMalloc((void**) &fbuf, fl); musaMemset(fbuf, 0x11, fl); musaMalloc((void**) &sink, 16);
    const QsaShapes s = qsa_real_shapes();
    const int pages = (MAXC + PS - 1) / PS;
    const size_t rows = (size_t) pages * NKV * PS;
    std::vector<uint16_t> hkv(rows * HD);
    for (auto& v : hkv) v = (uint16_t) (0x3800 + (rnd() & 0x3ff));
    std::vector<float> hq((size_t) TQ * 24 * HD); for (auto& v : hq) v = frand();
    std::vector<int32_t> hpt(pages); for (int i = 0; i < pages; ++i) hpt[i] = i;
    std::vector<int32_t> hids((size_t) TQ * CAP), hsteps((size_t) TQ * kStepCount);
    for (int t = 0; t < TQ; ++t) {
        auto ids = make_ids(s, 32760 + t, t + 1);
        for (size_t i = 0; i < ids.size(); ++i) hids[(size_t) t * CAP + i] = ids[i];
        qsa_step_fill(&hsteps[(size_t) t * kStepCount], 32760 + t, s);
    }
    uint16_t *dk, *dv; float *dq, *dattn, *dattn2, *dscr, *dscr2; int32_t *dpt, *dids, *dsteps;
    musaMalloc((void**) &dk, rows * HD * 2); musaMalloc((void**) &dv, rows * HD * 2);
    musaMemcpy(dk, hkv.data(), hkv.size() * 2, musaMemcpyHostToDevice);
    musaMemcpy(dv, hkv.data(), hkv.size() * 2, musaMemcpyHostToDevice);
    musaMalloc((void**) &dq, hq.size() * 4); musaMemcpy(dq, hq.data(), hq.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dattn, hq.size() * 4); musaMalloc((void**) &dattn2, hq.size() * 4);
    musaMalloc((void**) &dpt, pages * 4); musaMemcpy(dpt, hpt.data(), pages * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dids, hids.size() * 4); musaMemcpy(dids, hids.data(), hids.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dsteps, hsteps.size() * 4); musaMemcpy(dsteps, hsteps.data(), hsteps.size() * 4, musaMemcpyHostToDevice);
    const size_t scratch = (size_t) TQ * qsa_decode_attn_scratch_floats(CAP, s);
    musaMalloc((void**) &dscr, scratch * 4); musaMalloc((void**) &dscr2, scratch * 4);
    QsaAttnPools pools{}; pools.page_table = dpt; pools.k_pool = dk; pools.v_pool = dv;
    printf("setup ok: pages %d rows %zu scratch %zu\n", pages, rows, scratch);
    qsa_decode_attn_batch(dq, pools, dids, dsteps, CAP, s, dscr, dattn, TQ, st);
    musaStreamSynchronize(st);
    printf("engine batch ok\n");
    std::vector<float> href((size_t) TQ * 24 * HD);
    musaMemcpy(href.data(), dattn, href.size() * 4, musaMemcpyDeviceToHost);
    const int n_chunks = (CAP + CHUNK - 1) / CHUNK;
    const long long stride = (long long) qsa_decode_attn_scratch_floats(CAP, s);
    const float scale = 1.0f / sqrtf((float) HD);
    auto run = [&](const char* nm, auto launch) {
        printf("  [%s] launch...\n", nm);
        launch();
        musaError_t e = musaGetLastError();
        printf("  [%s] last err %d (%s)\n", nm, (int) e, musaGetErrorString(e));
        e = musaStreamSynchronize(st);
        printf("  [%s] sync err %d (%s)\n", nm, (int) e, musaGetErrorString(e));
        std::vector<float> h((size_t) TQ * 24 * HD);
        musaMemcpy(h.data(), dattn2, h.size() * 4, musaMemcpyDeviceToHost);
        int bad = 0; double mx = 0;
        for (size_t i = 0; i < h.size(); ++i) { if (h[i] != href[i]) ++bad; mx = std::fmax(mx, std::fabs((double) h[i] - href[i])); }
        double sum = 0; const int iters = 40;
        for (int i = 0; i < iters; ++i) {
            flush_kernel<<<64, 256, 0, st>>>(fbuf, fl / 16, sink);
            musaEventRecord(e0, st); launch(); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        printf("  %-28s %8.2f us   bitwise diff %d/%zu max|d| %.3g\n", nm, sum / iters * 1000, bad, h.size(), mx);
    };
    printf("== attention 32K fp16: engine vs variants (chunk+merge, cold 64MB flush) ==\n");
    auto launch_eng = [&] { qsa_decode_attn_batch(dq, pools, dids, dsteps, CAP, s, dscr2, dattn2, TQ, st); };
    run("engine batch (lib, CHUNK=64)", launch_eng);
    float* pa0 = dscr2;
    float* pm0 = pa0 + (size_t) n_chunks * 24 * HD;
    float* pl0 = pm0 + (size_t) n_chunks * 24;
#define RUNV(nm, HS, PRE) run(nm, [&] { \
        attn_var_kernel<HS, PRE><<<dim3(n_chunks, NKV * HS, TQ), THREADS, 0, st>>>(dq, pools, dids, dsteps, NKV, PS, scale, pa0, pm0, pl0, n_chunks, CAP, stride); \
        merge_kernel<<<dim3(24, TQ), HD, 0, st>>>(pa0, pm0, pl0, n_chunks, dattn2, stride); })
    RUNV("HS1 PRE0", 1, 0);
    RUNV("HS1 PRE1", 1, 1);
    RUNV("HS2 PRE0", 2, 0);
    RUNV("HS2 PRE1", 2, 1);
    RUNV("HS3 PRE0", 3, 0);
    RUNV("HS3 PRE1", 3, 1);
#undef RUNV
    return 0;
}
