// QSA decode path microbench (32K context): block scores, top-k (old vs reg), attention (fp16 paged KV),
// q/k/qidx GEMV via native_mmvq + norm/rope, idxq/idxk bf16 GEMV, kv_append + indexer append (per-token loop vs
// batch).  Links the engine's libstrata_kernels.a / libstrata_mmq.a so the kernels measured are the ones the
// verify window calls.
// Build (from worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -Iinclude/strata/musa_compat -Iinclude \
//       -I/usr/local/musa/include -Ithird_party/ggml -include include/strata/musa_compat/cuda_runtime.h -x musa \
//       research/mp22/qsa_ops_bench.mu -x none build-musa/libstrata_kernels.a build-musa/libstrata_mmq.a \
//       -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/qsaops
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/qsaops sel|attn|qkv|idx|append
#include <musa_fp16.h>
#include <musa_runtime.h>
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/kv_q8.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::kernels;
static constexpr int N = 2560, NH = 24, HD = 256, NKV = 2, IQ = 4, ID = 128, R = 4, PS = 4;
static constexpr int MAXC = 73728, MAXB = MAXC / R + 2;
static constexpr int CAP = 2051;
static constexpr int T = 8;

__global__ void flush_kernel(const uint4* __restrict__ p, size_t n4, float* __restrict__ out) {
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) out[0] = 1.0f;
}
__global__ void empty_kernel() {}

static uint32_t g_rng = 1234567u;
static uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }
static float frand() { return ((int) (rnd() % 2001) - 1000) / 1000.0f; }

static uint4* g_fbuf = nullptr; static float* g_sink = nullptr; static size_t g_fl = 64ull << 20;
static musaStream_t g_st; static musaEvent_t g_e0, g_e1; static double g_empty_ms = 0;
static void* dev(size_t bytes) { void* p = nullptr; if (musaMalloc(&p, bytes) != musaSuccess) { printf("OOM %zu\n", bytes); exit(1); } musaMemset(p, 0, bytes); return p; }
static void h2d(void* d, const void* s, size_t n) { musaMemcpy(d, s, n, musaMemcpyHostToDevice); }
static void d2h(void* d, const void* s, size_t n) { musaMemcpy(d, s, n, musaMemcpyDeviceToHost); }

template <class F>
static double timeit(const char* name, size_t bytes, F launch, bool flush = true) {
    launch(); musaStreamSynchronize(g_st);
    const int iters = 50;
    double sum = 0;
    for (int i = 0; i < iters; ++i) {
        if (flush) flush_kernel<<<64, 256, 0, g_st>>>(g_fbuf, g_fl / 16, g_sink);
        musaEventRecord(g_e0, g_st); launch(); musaEventRecord(g_e1, g_st); musaEventSynchronize(g_e1);
        float ms = 0; musaEventElapsedTime(&ms, g_e0, g_e1); sum += ms;
    }
    const double ms = sum / iters, net = ms - g_empty_ms;
    printf("  %-34s %8.2f us  net %8.2f us  %7.1f GB/s\n", name, ms * 1000, net * 1000,
           net > 0 ? (double) bytes / (net / 1e3) / 1e9 : 0.0);
    return ms;
}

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
    const int extra_cells = width - (int) ids.size();
    if (extra_cells > 0) {
        int b = n_bid - 1;
        if (!sel.empty() && sel.back() == b) b = n_bid - 2;
        for (int c = 0; c < extra_cells && b >= 0; ++c) ids.push_back(b * R + c);
    }
    std::sort(ids.begin(), ids.end());
    ids.resize(std::min((int) ids.size(), width));
    return ids;
}

int main(int argc, char** argv) {
    const char* sec = argc > 1 ? argv[1] : "sel";
    musaDeviceProp prop; musaGetDeviceProperties(&prop, 0);
    musaStreamCreate(&g_st); musaEventCreate(&g_e0); musaEventCreate(&g_e1);
    musaMalloc((void**) &g_fbuf, g_fl); musaMemset(g_fbuf, 0x11, g_fl); musaMalloc((void**) &g_sink, 16);
    empty_kernel<<<1, 1, 0, g_st>>>(); musaStreamSynchronize(g_st);
    { double s = 0; for (int i = 0; i < 20; ++i) { musaEventRecord(g_e0, g_st); empty_kernel<<<1, 1, 0, g_st>>>(); musaEventRecord(g_e1, g_st); musaEventSynchronize(g_e1); float ms; musaEventElapsedTime(&ms, g_e0, g_e1); s += ms; } g_empty_ms = s / 20; }
    const QsaShapes s = qsa_real_shapes();
    const int n_kv = 32768;

    if (!strcmp(sec, "sel")) {
        std::vector<float> hpooled((size_t) (MAXC / R + 1) * ID);
        for (auto& v : hpooled) v = frand();
        std::vector<float> hdead(ID); for (auto& v : hdead) v = frand();
        std::vector<float> hq((size_t) T * IQ * ID); for (auto& v : hq) v = frand();
        std::vector<int32_t> hsteps((size_t) T * kStepCount);
        for (int t = 0; t < T; ++t) qsa_step_fill(&hsteps[(size_t) t * kStepCount], 32760 + t, s);
        float *dpooled = (float*) dev(hpooled.size() * 4), *ddead = (float*) dev(ID * 4);
        float *dq = (float*) dev(hq.size() * 4), *dscores = (float*) dev((size_t) T * MAXB * 4);
        int32_t *dsteps = (int32_t*) dev(hsteps.size() * 4), *dids_old = (int32_t*) dev((size_t) T * CAP * 4), *dids_new = (int32_t*) dev((size_t) T * CAP * 4);
        h2d(dpooled, hpooled.data(), hpooled.size() * 4); h2d(ddead, hdead.data(), ID * 4);
        h2d(dq, hq.data(), hq.size() * 4); h2d(dsteps, hsteps.data(), hsteps.size() * 4);
        printf("== scores (nq=%d, max_blocks=%d, n_bid~8192) ==\n", T, MAXB);
        timeit("qsa_block_scores (grid 18434 cap)", (size_t) T * n_kv * 4, [&] {
            qsa_block_scores(dpooled, ddead, dq, dsteps, T, MAXB, s, dscores, g_st);
        });
        timeit("qsa_block_scores (active=8193)", (size_t) T * n_kv * 4, [&] {
            qsa_block_scores(dpooled, ddead, dq, dsteps, T, MAXB, s, dscores, g_st, 8193);
        });
        printf("== topk (32000-score window, width 2051) ==\n");
        timeit("qsa_block_topk_ref (256th/query)", 0, [&] {
            qsa_block_topk_ref(dscores, dsteps, T, MAXB, CAP, s, dids_old, g_st);
        });
        timeit("qsa_block_topk (reg 1024th/query)", 0, [&] {
            qsa_block_topk(dscores, dsteps, T, MAXB, CAP, s, dids_new, g_st);
        });
        int32_t *h_old = (int32_t*) malloc((size_t) T * CAP * 4), *h_new = (int32_t*) malloc((size_t) T * CAP * 4);
        d2h(h_old, dids_old, (size_t) T * CAP * 4); d2h(h_new, dids_new, (size_t) T * CAP * 4);
        int bad = 0;
        for (int t = 0; t < T; ++t) {
            const int w = hsteps[(size_t) t * kStepCount + kStepWidth];
            for (int i = 0; i < w; ++i) if (h_old[(size_t) t * CAP + i] != h_new[(size_t) t * CAP + i]) { ++bad; if (bad < 6) printf("  t%d i%d old %d new %d\n", t, i, h_old[(size_t) t * CAP + i], h_new[(size_t) t * CAP + i]); }
        }
        printf("  ids old vs new: %d diffs; first ids t0: %d %d %d ... %d\n", bad, h_old[0], h_old[1], h_old[2], h_old[CAP - 1]);
        free(h_old); free(h_new);
        return 0;
    }
    if (!strcmp(sec, "attn")) {
        const int pages = (MAXC + PS - 1) / PS;
        const size_t rows = (size_t) pages * NKV * PS;
        std::vector<uint16_t> hkv(rows * HD);
        for (auto& v : hkv) v = (uint16_t) (0x3800 + (rnd() & 0x3ff));
        std::vector<float> hq((size_t) T * NH * HD); for (auto& v : hq) v = frand();
        std::vector<int32_t> hpt(pages); for (int i = 0; i < pages; ++i) hpt[i] = i;
        std::vector<int32_t> hids((size_t) T * CAP); std::vector<int32_t> hsteps((size_t) T * kStepCount);
        for (int t = 0; t < T; ++t) {
            auto ids = make_ids(s, 32760 + t, t + 1);
            for (size_t i = 0; i < ids.size(); ++i) hids[(size_t) t * CAP + i] = ids[i];
            qsa_step_fill(&hsteps[(size_t) t * kStepCount], 32760 + t, s);
        }
        uint16_t *dk = (uint16_t*) dev(rows * HD * 2), *dv = (uint16_t*) dev(rows * HD * 2);
        h2d(dk, hkv.data(), hkv.size() * 2); h2d(dv, hkv.data(), hkv.size() * 2);
        float *dq = (float*) dev(hq.size() * 4), *dattn = (float*) dev(hq.size() * 4);
        h2d(dq, hq.data(), hq.size() * 4);
        int32_t *dpt = (int32_t*) dev(pages * 4), *dids = (int32_t*) dev(hids.size() * 4), *dsteps = (int32_t*) dev(hsteps.size() * 4);
        h2d(dpt, hpt.data(), pages * 4); h2d(dids, hids.data(), hids.size() * 4); h2d(dsteps, hsteps.data(), hsteps.size() * 4);
        const size_t scr = (size_t) T * qsa_decode_attn_scratch_floats(CAP, s);
        float* dscr = (float*) dev(scr * 4);
        QsaAttnPools pools{}; pools.page_table = dpt; pools.k_pool = dk; pools.v_pool = dv;
        printf("== attention fp16, 32K pool, cap=%d, nq=%d, 528 blocks ==\n", CAP, T);
        timeit("qsa_decode_attn_batch", (size_t) T * CAP * NKV * HD * 2 * 2, [&] {
            qsa_decode_attn_batch(dq, pools, dids, dsteps, CAP, s, dscr, dattn, T, g_st);
        });
        timeit("qsa_decode_attn_batch (no flush)", (size_t) T * CAP * NKV * HD * 2 * 2, [&] {
            qsa_decode_attn_batch(dq, pools, dids, dsteps, CAP, s, dscr, dattn, T, g_st);
        }, false);
        return 0;
    }
    if (!strcmp(sec, "qkv")) {
        const size_t qwb = native_mmvq_weight_bytes(14, N, NH * 2 * HD);
        const size_t kwb = native_mmvq_weight_bytes(14, N, NKV * HD);
        std::vector<uint8_t> hq6(qwb); for (auto& v : hq6) v = (uint8_t) rnd();
        std::vector<uint8_t> hk6(kwb); for (auto& v : hk6) v = (uint8_t) rnd();
        std::vector<float> hx((size_t) T * N); for (auto& v : hx) v = frand();
        std::vector<float> hwqn(HD), hiqn(ID); for (auto& v : hwqn) v = 0.5f + (rnd() % 1000) / 1000.0f; for (auto& v : hiqn) v = 0.5f + (rnd() % 1000) / 1000.0f;
        std::vector<uint16_t> hwiq((size_t) N * IQ * ID), hwik((size_t) N * ID);
        for (auto& v : hwiq) v = (uint16_t) (0x3c00 + (rnd() & 0x3ff)); for (auto& v : hwik) v = (uint16_t) (0x3c00 + (rnd() & 0x3ff));
        std::vector<int32_t> hpos((size_t) T * NH), hipos((size_t) T * IQ), hkpos((size_t) T * NKV);
        for (int t = 0; t < T; ++t) { for (int h = 0; h < NH; ++h) hpos[(size_t) t * NH + h] = 32760 + t; for (int h = 0; h < IQ; ++h) hipos[(size_t) t * IQ + h] = 32760 + t; for (int h = 0; h < NKV; ++h) hkpos[(size_t) t * NKV + h] = 32760 + t; }
        void *dwq = dev(qwb), *dwk = dev(kwb);
        h2d(dwq, hq6.data(), qwb); h2d(dwk, hk6.data(), kwb);
        float *dx = (float*) dev(hx.size() * 4), *dqw = (float*) dev((size_t) T * NH * 2 * HD * 4), *dkv = (float*) dev((size_t) T * NKV * HD * 4);
        float *dqidx = (float*) dev((size_t) T * IQ * ID * 4), *didx = (float*) dev((size_t) T * ID * 4);
        h2d(dx, hx.data(), hx.size() * 4);
        void* dxq = dev(native_q8_1_bytes(N, T));
        native_quantize_q8_1(dx, dxq, N, T, g_st); musaStreamSynchronize(g_st);
        float *dwqn = (float*) dev(HD * 4), *diqn = (float*) dev(ID * 4);
        h2d(dwqn, hwqn.data(), HD * 4); h2d(diqn, hiqn.data(), ID * 4);
        int32_t *dpos = (int32_t*) dev(hpos.size() * 4), *dipos = (int32_t*) dev(hipos.size() * 4), *dkpos = (int32_t*) dev(hkpos.size() * 4);
        h2d(dpos, hpos.data(), hpos.size() * 4); h2d(dipos, hipos.data(), hipos.size() * 4); h2d(dkpos, hkpos.data(), hkpos.size() * 4);
        void *dwiq = dev((size_t) N * IQ * ID * 2), *dwik = dev((size_t) N * ID * 2);
        h2d(dwiq, hwiq.data(), hwiq.size() * 2); h2d(dwik, hwik.data(), hwik.size() * 2);
        printf("== QSA projections + norms (8 tokens) ==\n");
        timeit("attn_q Q6_K [2560,12288]x8 R2", qwb, [&] { native_mmvq(14, dwq, dxq, dqw, N, NH * 2 * HD, T, g_st); });
        timeit("attn_k Q6_K [2560,512]x8 R1", kwb, [&] { native_mmvq(14, dwk, dxq, dkv, N, NKV * HD, T, g_st); });
        timeit("attn_v Q6_K [2560,512]x8 R1", kwb, [&] { native_mmvq(14, dwk, dxq, dkv, N, NKV * HD, T, g_st); });
        timeit("q norm (192 rows x 256)", (size_t) T * NH * HD * 4, [&] { native_qsa_rms_norm_weighted(dqw, dwqn, dqw, HD, T * NH, 1e-6f, g_st); });
        timeit("q rope (192 rows x 256)", (size_t) T * NH * HD * 4, [&] { native_rope_apply(dqw, dqw, T * NH, HD, 64, 1e7f, dpos, g_st); });
        timeit("k norm (16 rows x 256)", (size_t) T * NKV * HD * 4, [&] { native_qsa_rms_norm_weighted(dkv, dwqn, dkv, HD, T * NKV, 1e-6f, g_st); });
        timeit("k rope (16 rows x 256)", (size_t) T * NKV * HD * 4, [&] { native_rope_apply(dkv, dkv, T * NKV, HD, 64, 1e7f, dkpos, g_st); });
        timeit("idx_k_proj bf16 [2560,128]x8", (size_t) N * ID * 2, [&] { bf16_gemv_fp32_mmvf_multi(dx, N, (const uint16_t*) dwik, didx, ID, N, ID, T, g_st); });
        timeit("idx_q_proj bf16 [2560,512]x8", (size_t) N * IQ * ID * 2, [&] { bf16_gemv_fp32_mmvf_multi(dx, N, (const uint16_t*) dwiq, dqidx, IQ * ID, N, IQ * ID, T, g_st); });
        timeit("idxq norm (32 rows x 128)", (size_t) T * IQ * ID * 4, [&] { native_qsa_rms_norm_weighted(dqidx, diqn, dqidx, ID, T * IQ, 1e-6f, g_st); });
        timeit("idxq rope (32 rows x 128)", (size_t) T * IQ * ID * 4, [&] { native_rope_apply(dqidx, dqidx, T * IQ, ID, 64, 1e7f, dipos, g_st); });
        return 0;
    }
    if (!strcmp(sec, "append")) {
        const int pages = (MAXC + PS - 1) / PS;
        const size_t rows = (size_t) pages * NKV * PS;
        std::vector<float> hk((size_t) T * NKV * HD), hv((size_t) T * NKV * HD); for (auto& v : hk) v = frand(); for (auto& v : hv) v = frand();
        std::vector<int32_t> hpt(pages); for (int i = 0; i < pages; ++i) hpt[i] = i;
        std::vector<int32_t> hsteps((size_t) T * kStepCount); for (int t = 0; t < T; ++t) qsa_step_fill(&hsteps[(size_t) t * kStepCount], 32760 + t, s);
        uint16_t *dkp = (uint16_t*) dev(rows * HD * 2), *dvp = (uint16_t*) dev(rows * HD * 2);
        float *dkc = (float*) dev(hk.size() * 4), *dvc = (float*) dev(hv.size() * 4);
        h2d(dkc, hk.data(), hk.size() * 4); h2d(dvc, hv.data(), hv.size() * 4);
        int32_t *dpt = (int32_t*) dev(pages * 4), *dsteps = (int32_t*) dev(hsteps.size() * 4);
        h2d(dpt, hpt.data(), pages * 4); h2d(dsteps, hsteps.data(), hsteps.size() * 4);
        printf("== KV append (8 tokens, fp16) ==\n");
        timeit("kv_append_step x8 loop", (size_t) T * NKV * HD * 2 * 2, [&] {
            for (int t = 0; t < T; ++t) kv_append_step(dkp, dvp, dpt, dsteps + t * kStepCount, dkc + t * NKV * HD, dvc + t * NKV * HD, s, g_st, nullptr);
        });
        const int prows = MAXC / R + 1;
        std::vector<float> hraw((size_t) T * ID); for (auto& v : hraw) v = frand();
        std::vector<float> hgamma(ID); for (auto& v : hgamma) v = 0.5f + (rnd() % 1000) / 1000.0f;
        std::vector<int32_t> hipos(T); for (int t = 0; t < T; ++t) hipos[t] = 32760 + t;
        float *draw = (float*) dev(hraw.size() * 4), *dgamma = (float*) dev(ID * 4);
        float *dtail = (float*) dev(3 * ID * 4), *ddead = (float*) dev(ID * 4), *dpooled = (float*) dev((size_t) prows * ID * 4);
        int32_t *dipos = (int32_t*) dev(T * 4), *dblockpos = (int32_t*) dev(16);
        h2d(draw, hraw.data(), hraw.size() * 4); h2d(dgamma, hgamma.data(), ID * 4); h2d(dipos, hipos.data(), T * 4);
        QsaIndexerBuffers ib{dtail, ddead, dpooled, dblockpos};
        printf("== indexer append (8 tokens, 32K pos) ==\n");
        timeit("native_qsa_indexer_append x8 loop", (size_t) T * ID * 4, [&] {
            for (int t = 0; t < T; ++t)
                native_qsa_indexer_append(draw + t * ID, dipos + t, 0, dgamma, 1e-6f, ib, s, MAXC, 1e7f, g_st);
        });
        timeit("native_qsa_indexer_append_batch", (size_t) T * ID * 4, [&] {
            native_qsa_indexer_append_batch(draw, T, 32760, 0, dgamma, 1e-6f, ib, s, MAXC, 1e7f, g_st);
        });
        return 0;
    }
    printf("unknown section %s\n", sec);
    return 1;
}
