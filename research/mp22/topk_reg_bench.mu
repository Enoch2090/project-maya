// Top-k for QSA block scores: the engine's old (memory-reading) kernel, the engine's register kernel (which the
// MUSA graph refuses), and register variants with fewer keys per thread / fewer threads, plus a graph
// capture+instantiate test for each.  Also checks ids against the old kernel.
// Build (from worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -Iinclude/strata/musa_compat -Iinclude \
//       -I/usr/local/musa/include -Ithird_party/ggml -include include/strata/musa_compat/cuda_runtime.h -x musa \
//       research/mp22/topk_reg_bench.mu -x none build-musa/libstrata_kernels.a build-musa/libstrata_mmq.a \
//       -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/topkreg
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/topkreg
#include <musa_runtime.h>
#include "strata/kernels/qsa_select.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace strata::kernels;
static constexpr int R = 4, MAXC = 73728, MAXB = MAXC / R + 2, CAP = 2051, TQ = 8;

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ int block_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = s_warp[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    __syncthreads();
    return r;
}
template<int TK_T, int TK_PER>
__global__ void __launch_bounds__(TK_T) topk_reg_kernel(const float* __restrict__ scores,
                                                        const int32_t* __restrict__ steps, int64_t max_blocks,
                                                        int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[TK_PER];
#pragma unroll
    for (int j = 0; j < TK_PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < TK_PER; ++j) {
            const int64_t b = b0 + j;
            if (b >= b1) break;
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {
            int s = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[0][d] >= width) break;
                cum += hist[0][d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < TK_PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
    int tot;
    const int eq_before = block_excl_scan(eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    int64_t wpos = block_excl_scan(sel, s_warp, tot);
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < TK_PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (key[j] == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}
__global__ void flush_kernel(const uint4* __restrict__ p, size_t n4, float* __restrict__ out) {
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i); acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) out[0] = 1.0f;
}
static uint32_t g_rng = 4242u;
static uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }
static float frand() { return ((int) (rnd() % 2001) - 1000) / 1000.0f; }

int main() {
    musaStream_t st; musaStreamCreate(&st);
    uint4* fbuf; float* sink; size_t fl = 64ull << 20;
    musaMalloc((void**) &fbuf, fl); musaMemset(fbuf, 0x11, fl); musaMalloc((void**) &sink, 16);
    musaEvent_t e0, e1; musaEventCreate(&e0); musaEventCreate(&e1);
    const QsaShapes s = qsa_real_shapes();
    std::vector<float> hscores((size_t) TQ * MAXB);
    for (int t = 0; t < TQ; ++t)
        for (int b = 0; b < MAXB; ++b) hscores[(size_t) t * MAXB + b] = (b < 8193) ? frand() : -1e30f;
    std::vector<int32_t> hsteps((size_t) TQ * kStepCount);
    for (int t = 0; t < TQ; ++t) qsa_step_fill(&hsteps[(size_t) t * kStepCount], 32760 + t, s);
    float* dsc = nullptr; int32_t *dsteps = nullptr, *dids = nullptr;
    musaMalloc((void**) &dsc, hscores.size() * 4);
    musaMalloc((void**) &dsteps, hsteps.size() * 4);
    musaMalloc((void**) &dids, (size_t) TQ * CAP * 4);
    musaMemcpy(dsc, hscores.data(), hscores.size() * 4, musaMemcpyHostToDevice);
    musaMemcpy(dsteps, hsteps.data(), hsteps.size() * 4, musaMemcpyHostToDevice);
    auto attrs = [&](const char* nm, const void* fn) {
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, fn) == cudaSuccess)
            printf("  attr %-14s regs %3d local %zu shared %zu maxthreads %d\n", nm, a.numRegs, a.localSizeBytes, a.sharedSizeBytes, a.maxThreadsPerBlock);
        else printf("  attr %-14s FAILED\n", nm);
    };
    attrs("v1024p20", (const void*) topk_reg_kernel<1024, 20>);
    attrs("v512p37", (const void*) topk_reg_kernel<512, 37>);
    attrs("v256p73", (const void*) topk_reg_kernel<256, 73>);
    auto graph_test = [&](const char* nm, auto launch) {
        musaStream_t cs; musaStreamCreateWithFlags(&cs, musaStreamNonBlocking);
        musaGraph_t g = nullptr; musaGraphExec_t ex = nullptr;
        musaError_t r = musaStreamBeginCapture(cs, musaStreamCaptureModeThreadLocal);
        if (r == musaSuccess) { launch(cs); r = musaStreamEndCapture(cs, &g); }
        if (r == musaSuccess) r = musaGraphInstantiate(&ex, g, 0);
        printf("  graph %-12s -> %d (%s)\n", nm, (int) r, musaGetErrorString(r));
        if (r == musaSuccess) { musaGraphLaunch(ex, cs); musaStreamSynchronize(cs); musaGraphExecDestroy(ex); }
        if (g) musaGraphDestroy(g);
        musaStreamDestroy(cs);
    };
    qsa_block_topk_ref(dsc, dsteps, TQ, MAXB, CAP, s, dids, st);
    musaStreamSynchronize(st);
    std::vector<int32_t> href((size_t) TQ * CAP);
    musaMemcpy(href.data(), dids, href.size() * 4, musaMemcpyDeviceToHost);
    auto cmp = [&](const char* nm) {
        std::vector<int32_t> h((size_t) TQ * CAP);
        musaMemcpy(h.data(), dids, h.size() * 4, musaMemcpyDeviceToHost);
        int bad = 0;
        for (int t = 0; t < TQ; ++t) {
            const int w = hsteps[(size_t) t * kStepCount + kStepWidth];
            for (int i = 0; i < w; ++i) if (h[(size_t) t * CAP + i] != href[(size_t) t * CAP + i]) ++bad;
        }
        printf("  %-16s ids diff vs old: %d\n", nm, bad);
    };
    auto timeit = [&](const char* nm, auto launch) {
        launch(st); musaStreamSynchronize(st);
        double sum = 0; const int iters = 50;
        for (int i = 0; i < iters; ++i) {
            flush_kernel<<<64, 256, 0, st>>>(fbuf, fl / 16, sink);
            musaEventRecord(e0, st); launch(st); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        printf("  %-16s %8.2f us\n", nm, sum / iters * 1000);
        graph_test(nm, launch);
    };
    printf("== old (engine qsa_block_topk_ref) ==\n");
    timeit("old_ref", [&](musaStream_t cs) { qsa_block_topk_ref(dsc, dsteps, TQ, MAXB, CAP, s, dids, cs); });
    printf("== engine reg (1024th, 33 keys) ==\n");
    graph_test("eng_reg", [&](musaStream_t cs) { qsa_block_topk(dsc, dsteps, TQ, MAXB, CAP, s, dids, cs); });
    printf("== variants ==\n");
    auto t1024 = [&](musaStream_t cs) { topk_reg_kernel<1024, 20><<<TQ, 1024, 0, cs>>>(dsc, dsteps, MAXB, CAP, dids); };
    auto t512 = [&](musaStream_t cs) { topk_reg_kernel<512, 37><<<TQ, 512, 0, cs>>>(dsc, dsteps, MAXB, CAP, dids); };
    auto t256 = [&](musaStream_t cs) { topk_reg_kernel<256, 73><<<TQ, 256, 0, cs>>>(dsc, dsteps, MAXB, CAP, dids); };
    auto runone = [&](const char* nm, auto launch) {
        musaMemset(dids, 0, (size_t) TQ * CAP * 4);
        launch(st); musaStreamSynchronize(st);
        cmp(nm);
        double sum = 0; const int iters = 50;
        for (int i = 0; i < iters; ++i) {
            flush_kernel<<<64, 256, 0, st>>>(fbuf, fl / 16, sink);
            musaEventRecord(e0, st); launch(st); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        printf("  %-16s %8.2f us\n", nm, sum / iters * 1000);
        graph_test(nm, launch);
    };
    runone("v1024p20", t1024);
    runone("v512p37", t512);
    runone("v256p73", t256);
    auto gmulti = [&](const char* nm, int reps, auto launch) {
        musaStream_t cs; musaStreamCreateWithFlags(&cs, musaStreamNonBlocking);
        musaGraph_t g = nullptr; musaGraphExec_t ex = nullptr;
        musaError_t r = musaStreamBeginCapture(cs, musaStreamCaptureModeThreadLocal);
        if (r == musaSuccess) { for (int i = 0; i < reps; ++i) launch(cs); r = musaStreamEndCapture(cs, &g); }
        if (r == musaSuccess) r = musaGraphInstantiate(&ex, g, 0);
        printf("  graph %-12s x%2d -> %d (%s)\n", nm, reps, (int) r, musaGetErrorString(r));
        if (r == musaSuccess) musaGraphExecDestroy(ex);
        if (g) musaGraphDestroy(g);
        musaStreamDestroy(cs);
    };
    for (int reps : {1, 4, 8, 12, 24}) {
        gmulti("eng_reg", reps, [&](musaStream_t cs) { qsa_block_topk(dsc, dsteps, TQ, MAXB, CAP, s, dids, cs); });
        gmulti("v1024p20", reps, [&](musaStream_t cs) { topk_reg_kernel<1024, 20><<<TQ, 1024, 0, cs>>>(dsc, dsteps, MAXB, CAP, dids); });
    }
    // ---- four-blocks-a-query split radix select (bitwise the original) ----
    int32_t* dscr = nullptr; int32_t* dref = nullptr;
    const int64_t scr = TQ * (4 * 256 + 4 * 2 + 2);
    musaMalloc((void**) &dscr, (size_t) scr * 4); musaMemset(dscr, 0, (size_t) scr * 4);
    musaMalloc((void**) &dref, (size_t) TQ * CAP * 4); musaMemset(dref, 0, (size_t) TQ * CAP * 4);
    auto tsplit = [&] { qsa_block_topk_split(dsc, dsteps, TQ, MAXB, CAP, s, dids, dscr, 0); };
    tsplit(); musaStreamSynchronize(0);
    qsa_block_topk_ref(dsc, dsteps, TQ, MAXB, CAP, s, dref, 0); musaStreamSynchronize(0);
    {
        std::vector<int32_t> a(TQ * CAP), b(TQ * CAP);
        musaMemcpy(a.data(), dids, a.size() * 4, musaMemcpyDeviceToHost);
        musaMemcpy(b.data(), dref, b.size() * 4, musaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++bad;
        printf("  split ids diff vs old: %d/%zu\n", bad, a.size());
    }
    {
        double sum = 0; const int iters = 100;
        for (int i = 0; i < 10; ++i) { tsplit(); } musaStreamSynchronize(0);
        for (int i = 0; i < iters; ++i) {
            flush_kernel<<<64, 256, 0, 0>>>(fbuf, fl / 16, sink);
            musaEventRecord(e0, 0); tsplit(); musaEventRecord(e1, 0); musaEventSynchronize(e1);
            float ms; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        printf("  split            %8.2f us\n", sum / iters * 1000);
    }
    {
        musaStream_t cs; musaStreamCreateWithFlags(&cs, musaStreamNonBlocking);
        musaGraph_t g = nullptr; musaGraphExec_t ex = nullptr;
        musaError_t r = musaStreamBeginCapture(cs, musaStreamCaptureModeThreadLocal);
        if (r == musaSuccess) { qsa_block_topk_split(dsc, dsteps, TQ, MAXB, CAP, s, dids, dscr, cs); r = musaStreamEndCapture(cs, &g); }
        if (r == musaSuccess) r = musaGraphInstantiate(&ex, g, 0);
        printf("  graph split -> %d (%s)\n", (int) r, musaGetErrorString(r));
        if (r == musaSuccess) musaGraphExecDestroy(ex);
        if (g) musaGraphDestroy(g);
        musaStreamDestroy(cs);
    }
    return 0;
}
