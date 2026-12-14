// src/prefill/qsa_dense.cpp - see include/strata/prefill/qsa_dense.hpp.
#include "strata/prefill/qsa_dense.hpp"

#if defined(STRATA_USE_MUSA)

#include "strata/kernels/qsa_dense_musa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill {
namespace {

constexpr int DQ_HD = 256;
constexpr int DQ_G = 12;
constexpr int DQ_FULL_BASE = 2048;   // the shared prefix is cells 0..2047; the <=3 remaining cells are the tail
constexpr int DQ_SP = 2048;
constexpr int DQ_SMALL_Q = 256;      // queries per GEMM block for short chunks (keeps the ppl workspace small)
constexpr int DQ_BIG_Q = 2048;       // queries per GEMM block for long chunks: PV stays at ~0.38 ms through M=24576
constexpr int DQ_INFO = 6;
constexpr size_t DQ_ALIGN = 256;

struct DenseWs {
    uint16_t* qcat;
    uint16_t* kbase2;
    uint16_t* vt2;
    float* S;
    uint16_t* Pcat;
    float* O;
    float* mbuf;
    float* lbuf;
    int32_t* info;
    int32_t* flag;
};

size_t align_up(size_t x) { return (x + DQ_ALIGN - 1) & ~(DQ_ALIGN - 1); }

// Workspace sizes in carve() order.  Short chunks (n_q <= 1024) use 256-query blocks and a ~61 MB workspace, so
// the prefill arena's max(gdn, qsa, moe) region does not grow for the perplexity chunk (1024 tokens); long chunks
// use 1024-query blocks (~231 MB), which still stays below the MoE region of a 5120-token chunk.
struct WsLayout {
    bool big;
    int blockq, R;
    size_t off_qcat, off_kbase2, off_vt2, off_S, off_Pcat, off_O, off_mbuf, off_lbuf, off_info, off_flag, total;
};
WsLayout layout(int64_t n_q) {
    WsLayout l{};
    l.big = n_q > 1024;
    l.blockq = l.big ? DQ_BIG_Q : DQ_SMALL_Q;
    l.R = l.blockq * DQ_G;
    size_t o = 0;
    auto put = [&](size_t bytes) { const size_t at = o; o += align_up(bytes); return at; };
    l.off_qcat = put((size_t)l.R * 512 * 2);
    l.off_kbase2 = put((size_t)DQ_SP * 512 * 2);
    l.off_vt2 = put((size_t)DQ_HD * 2 * DQ_SP * 2);
    l.off_S = put((size_t)l.R * DQ_SP * 4);
    l.off_Pcat = put((size_t)l.R * 2 * DQ_SP * 2);
    l.off_O = put((size_t)l.R * DQ_HD * 4);
    l.off_mbuf = put((size_t)l.R * 4);
    l.off_lbuf = put((size_t)l.R * 4);
    l.off_info = put((size_t)n_q * DQ_INFO * 4);
    l.off_flag = put(4);
    l.total = o;
    return l;
}

bool carve(uint8_t* base, size_t bytes, int64_t n_q, DenseWs& w, WsLayout& l) {
    if (base == nullptr) return false;
    l = layout(n_q);
    if (bytes < l.total) return false;
    w.qcat = reinterpret_cast<uint16_t*>(base + l.off_qcat);
    w.kbase2 = reinterpret_cast<uint16_t*>(base + l.off_kbase2);
    w.vt2 = reinterpret_cast<uint16_t*>(base + l.off_vt2);
    w.S = reinterpret_cast<float*>(base + l.off_S);
    w.Pcat = reinterpret_cast<uint16_t*>(base + l.off_Pcat);
    w.O = reinterpret_cast<float*>(base + l.off_O);
    w.mbuf = reinterpret_cast<float*>(base + l.off_mbuf);
    w.lbuf = reinterpret_cast<float*>(base + l.off_lbuf);
    w.info = reinterpret_cast<int32_t*>(base + l.off_info);
    w.flag = reinterpret_cast<int32_t*>(base + l.off_flag);
    return true;
}

}  // namespace

size_t qsa_dense_workspace_bytes(int64_t n_q) { return layout(n_q).total; }

bool qsa_prompt_attn_dense(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids,
                           const int32_t* steps, int64_t cap, const strata::kernels::QsaShapes& s, float* attn,
                           int64_t n_q, int64_t pos0, Gemm& gemm, void* stream, void* ws, size_t ws_bytes) {
    using namespace strata::kernels;
    static const char* dbgv = std::getenv("MAYA_PROMPT_ATTN_DENSE_DEBUG");
    static const bool dbg = dbgv != nullptr;
    static const bool dbg_all = dbgv != nullptr && dbgv[0] == (char)50;   // =2: phase breakdown of every call
    auto refuse = [&](const char* why) {
        if (dbg) std::fprintf(stderr, "qsa_prompt_attn_dense: refused (%s) pos0=%lld n=%lld\n", why, (long long)pos0, (long long)n_q);
        return false;
    };
    if (n_q <= 0) return true;
    if (s.head_dim != DQ_HD || s.n_head != 24 || s.n_head_kv != 2 || s.idx_block != 4) return refuse("geometry");
    if (pools.k_pool == nullptr || pools.v_pool == nullptr || pools.k_q != nullptr) return refuse("pools not fp16");
    if (pools.page_table == nullptr || ids == nullptr || steps == nullptr || cap <= 0 || cap > 4096) return refuse("args");
    DenseWs w{};
    WsLayout l{};
    if (!carve(reinterpret_cast<uint8_t*>(ws), ws_bytes, n_q, w, l)) return refuse("workspace");
    cudaStream_t st = (cudaStream_t) stream;
    const int64_t pos_last = pos0 + n_q - 1;
    const int base_cells = (int)std::min<int64_t>(DQ_FULL_BASE, pos_last + 1);
    const int sp = (base_cells + 15) & ~15;   // GEMM N (QK) and K (PV, 2*sp) must be multiples of 16
    const int nkv = (int)s.n_head_kv, ps = (int)s.page_size;
    const int blockq = l.blockq;
    const int nblk = (int)((n_q + blockq - 1) / blockq);

    // 1. structure check: ids[0..min(w,2048)-1] == 0.., every id beyond the prefix is among {2048,2049,2050} or
    //    {pos-2,pos-1,pos}, at most 3.  Any violation falls back to the tile / decode kernels.
    if (cudaMemsetAsync(w.flag, 0, 4, st) != cudaSuccess) {
        cudaGetLastError();
        return refuse("memset flag");
    }
    dense_check(ids, steps, (int)cap, n_q, pos0, base_cells, w.info, w.flag, st);
    int32_t flag = 0;
    if (cudaStreamSynchronize(st) != cudaSuccess || cudaMemcpy(&flag, w.flag, 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return refuse("check copy");
    }
    if (flag != 0) return refuse("selection shape");
    const float g = 1.4426950408889634f / 16.0f;

    // ---- debug: phase markers for the first call (or every call with DEBUG=2)
    static bool done[64] = {};
    static int ncall[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    const bool ev_on = dbg && (dbg_all || !done[0]);
    enum { EV_MAX = 1 + 2 * (1 + 20 * 5) + 1 };
    cudaEvent_t ev[EV_MAX];
    int gs[2], ge[2], bs[2][20][5];
    int idx = 0;
    if (ev_on) {
        for (int j = 0; j < EV_MAX; ++j) cudaEventCreate(&ev[j]);
        cudaEventRecord(ev[idx++], st);
    }
    for (int kvh = 0; kvh < nkv; ++kvh) {
        if (ev_on) gs[kvh] = (kvh == 0) ? 0 : idx - 1;
        // base cells: K rows duplicated ([sp][512]) and V transposed twice ([256][2*sp]); padding zero
        if (sp > base_cells) {
            if (cudaMemsetAsync(w.kbase2, 0, (size_t)sp * 512 * 2, st) != cudaSuccess ||
                cudaMemsetAsync(w.vt2, 0, (size_t)DQ_HD * 2 * sp * 2, st) != cudaSuccess) {
                cudaGetLastError();
                return refuse("memset base");
            }
        }
        dense_gather_k((const uint16_t*)pools.k_pool, pools.page_table, nkv, ps, kvh, base_cells, w.kbase2, st);
        dense_gather_vt((const uint16_t*)pools.v_pool, pools.page_table, nkv, ps, kvh, base_cells, sp, w.vt2, st);
        if (ev_on) ge[kvh] = idx, cudaEventRecord(ev[idx++], st);
        for (int bi = 0; bi < nblk; ++bi) {
            const int64_t b0 = (int64_t)bi * blockq;
            const int nq = (int)std::min<int64_t>(blockq, n_q - b0);
            const int rows = nq * DQ_G;
            if (ev_on) bs[kvh][bi][0] = idx, cudaEventRecord(ev[idx++], st);
            dense_qsplit(q, b0, nq, kvh, g, w.qcat, st);
            // S = [Qhi | Qlo] . [K | K]^T: one GEMM, K = 512, log2 scores in [rows][sp]
            gemm.f16(w.qcat, w.kbase2, w.S, rows, sp, 512, sp, 0.0f);
            if (ev_on) bs[kvh][bi][1] = idx, cudaEventRecord(ev[idx++], st);
            if (base_cells == DQ_FULL_BASE)
                dense_softmax_full(w.S, rows, w.info + b0 * DQ_INFO, w.Pcat, w.mbuf, w.lbuf, st);
            else
                dense_softmax(w.S, rows, base_cells, sp, w.info + b0 * DQ_INFO, w.Pcat, w.mbuf, w.lbuf, st);
            if (ev_on) bs[kvh][bi][2] = idx, cudaEventRecord(ev[idx++], st);
            // O = [Phi | Plo] . [V^T | V^T]^T: one GEMM, K = 2*sp
            gemm.f16(w.Pcat, w.vt2, w.O, rows, DQ_HD, 2 * sp, DQ_HD, 0.0f);
            if (ev_on) bs[kvh][bi][3] = idx, cudaEventRecord(ev[idx++], st);
            dense_tail(q, b0, nq, kvh, (const uint16_t*)pools.k_pool, (const uint16_t*)pools.v_pool,
                       pools.page_table, nkv, ps, w.info + b0 * DQ_INFO, w.O, w.mbuf, w.lbuf, attn, g, st);
            if (ev_on) bs[kvh][bi][4] = idx, cudaEventRecord(ev[idx++], st);
        }
    }
    if (ev_on) {
        const int last = idx;
        cudaEventRecord(ev[idx++], st);
        cudaStreamSynchronize(st);
        done[0] = true;
        const int call = ncall[0]++;
        std::fprintf(stderr, "qsa_prompt_attn_dense: call %d pos0=%lld n=%lld base=%d sp=%d blocks=%d x%d\n",
                     call, (long long)pos0, (long long)n_q, base_cells, sp, nblk, nkv);
        double g_ms = 0, qk_ms = 0, sm_ms = 0, pv_ms = 0, tl_ms = 0;
        for (int kvh = 0; kvh < nkv; ++kvh) {
            float t = 0;
            cudaEventElapsedTime(&t, ev[gs[kvh]], ev[ge[kvh]]);
            g_ms += t;
            for (int bi = 0; bi < nblk; ++bi) {
                float a = 0;
                cudaEventElapsedTime(&a, ev[bs[kvh][bi][0]], ev[bs[kvh][bi][1]]); qk_ms += a;
                cudaEventElapsedTime(&a, ev[bs[kvh][bi][1]], ev[bs[kvh][bi][2]]); sm_ms += a;
                cudaEventElapsedTime(&a, ev[bs[kvh][bi][2]], ev[bs[kvh][bi][3]]); pv_ms += a;
                cudaEventElapsedTime(&a, ev[bs[kvh][bi][3]], ev[bs[kvh][bi][4]]); tl_ms += a;
            }
        }
        float tot = 0;
        cudaEventElapsedTime(&tot, ev[0], ev[last]);
        std::fprintf(stderr, "  total %.2f ms: gather %.2f, qsplit+qk %.2f, softmax %.2f, pv %.2f, tail %.2f\n",
                     tot, g_ms, qk_ms, sm_ms, pv_ms, tl_ms);
        for (int j = 0; j < last + 1; ++j) cudaEventDestroy(ev[j]);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_dense: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
}

}  // namespace strata::prefill

#else

#include <cstddef>

namespace strata::prefill {
size_t qsa_dense_workspace_bytes(int64_t) { return 0; }
bool qsa_prompt_attn_dense(const float*, const strata::kernels::QsaAttnPools&, const int32_t*, const int32_t*, int64_t,
                           const strata::kernels::QsaShapes&, float*, int64_t, int64_t, Gemm&, void*, void*, size_t) {
    return false;
}
}  // namespace strata::prefill

#endif  // defined(STRATA_USE_MUSA)
