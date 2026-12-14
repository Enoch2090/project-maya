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
constexpr int DQ_MAXB = 2051;   // 2048 shared prefix cells + the 3 tie-fill cells 2048..2050
constexpr int DQ_SP = 2064;     // DQ_MAXB rounded up to a multiple of 16
constexpr int DQ_BLOCKQ = 512;  // queries per GEMM block (M = 6144 rows fills two 48-tile waves)
constexpr int DQ_R = DQ_BLOCKQ * DQ_G;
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

// The workspace sizes, in the order carve() hands them out.  qcat/kbase2/vt2/S/Pcat/O/m/l depend only on the
// fixed block geometry; `info` is per chunk query.
struct WsLayout {
    size_t off_qcat, off_kbase2, off_vt2, off_S, off_Pcat, off_O, off_mbuf, off_lbuf, off_info, off_flag, total;
};
WsLayout layout(int64_t n_q) {
    WsLayout l{};
    size_t o = 0;
    auto put = [&](size_t bytes) { const size_t at = o; o += align_up(bytes); return at; };
    l.off_qcat = put((size_t)DQ_R * 512 * 2);
    l.off_kbase2 = put((size_t)DQ_SP * 512 * 2);
    l.off_vt2 = put((size_t)DQ_HD * 2 * DQ_SP * 2);
    l.off_S = put((size_t)DQ_R * DQ_SP * 4);
    l.off_Pcat = put((size_t)DQ_R * 2 * DQ_SP * 2);
    l.off_O = put((size_t)DQ_R * DQ_HD * 4);
    l.off_mbuf = put((size_t)DQ_R * 4);
    l.off_lbuf = put((size_t)DQ_R * 4);
    l.off_info = put((size_t)n_q * DQ_INFO * 4);
    l.off_flag = put(4);
    l.total = o;
    return l;
}

bool carve(uint8_t* base, size_t bytes, int64_t n_q, DenseWs& w) {
    if (base == nullptr) return false;
    const WsLayout l = layout(n_q);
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
    static const bool dbg = std::getenv("MAYA_PROMPT_ATTN_DENSE_DEBUG") != nullptr;
    static const bool sm2 = std::getenv("MAYA_DENSE_SOFTMAX_V1") == nullptr;   // pair-vectorized softmax by default
    auto refuse = [&](const char* why) {
        if (dbg) std::fprintf(stderr, "qsa_prompt_attn_dense: refused (%s) pos0=%lld n=%lld\n", why, (long long)pos0, (long long)n_q);
        return false;
    };
    if (n_q <= 0) return true;
    if (s.head_dim != DQ_HD || s.n_head != 24 || s.n_head_kv != 2 || s.idx_block != 4) return refuse("geometry");
    if (pools.k_pool == nullptr || pools.v_pool == nullptr || pools.k_q != nullptr) return refuse("pools not fp16");
    if (pools.page_table == nullptr || ids == nullptr || steps == nullptr || cap <= 0 || cap > 4096) return refuse("args");
    DenseWs w{};
    if (!carve(reinterpret_cast<uint8_t*>(ws), ws_bytes, n_q, w)) return refuse("workspace");
    cudaStream_t st = (cudaStream_t) stream;
    const int64_t pos_last = pos0 + n_q - 1;
    const int base_cells = (int)std::min<int64_t>(DQ_MAXB, pos_last + 1);
    const int sp = (base_cells + 15) & ~15;   // GEMM N (QK) and K (PV, 2*sp) must be multiples of 16

    // 1. structure check: every id is in base cells or in this query's {pos-2,pos-1,pos}; the shared prefix
    //    ids[0..min(w,2048)-1] is 0,1,2,....  Any violation falls back to the tile / decode kernels.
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
    if (flag != 0) return refuse("selection shape");   // caller falls back to the tile / decode kernels
    const float g = 1.4426950408889634f / 16.0f;
    const int nkv = (int)s.n_head_kv, ps = (int)s.page_size;
    const int nblk = (int)((n_q + DQ_BLOCKQ - 1) / DQ_BLOCKQ);
    // (debug) phase markers for the first call per device: gather, qsplit, qk, softmax, pv, tail
    static bool done[64] = {};
    const bool ev_on = dbg && !done[0] && nblk <= 20;
    enum { EV_MAX = 1 + 2 * (1 + 20 * 5) + 1 };
    cudaEvent_t ev[EV_MAX];
    int gs[2], ge[2], bs[2][20][5];
    int idx = 0;
    if (ev_on) {
        for (int j = 0; j < EV_MAX; ++j) cudaEventCreate(&ev[j]);
        cudaEventRecord(ev[idx++], st);
    }
    for (int kvh = 0; kvh < nkv; ++kvh) {
        gs[kvh] = (kvh == 0) ? 0 : idx - 1;
        // base cells: K rows duplicated ([sp][512]) and V transposed twice ([256][2*sp]); padding zero
        const int kp_rows = sp;
        if (cudaMemsetAsync(w.kbase2, 0, (size_t)kp_rows * 512 * 2, st) != cudaSuccess ||
            cudaMemsetAsync(w.vt2, 0, (size_t)DQ_HD * 2 * sp * 2, st) != cudaSuccess) {
            cudaGetLastError();
            return refuse("memset base");
        }
        if (ev_on) cudaEventRecord(ev[idx++], st);
        dense_gather_k((const uint16_t*)pools.k_pool, pools.page_table, nkv, ps, kvh, base_cells, w.kbase2, st);
        dense_gather_vt((const uint16_t*)pools.v_pool, pools.page_table, nkv, ps, kvh, base_cells, sp, w.vt2, st);
        ge[kvh] = idx;
        if (ev_on) cudaEventRecord(ev[idx++], st);
        for (int64_t b0 = 0; b0 < n_q; b0 += DQ_BLOCKQ) {
            const int bi = (int)(b0 / DQ_BLOCKQ);
            const int nq = (int)std::min<int64_t>(DQ_BLOCKQ, n_q - b0);
            const int rows = nq * DQ_G;
            if (ev_on) bs[kvh][bi][0] = idx, cudaEventRecord(ev[idx++], st);
            dense_qsplit(q, b0, nq, kvh, g, w.qcat, st);
            // S = [Qhi | Qlo] . [K | K]^T: one GEMM, K = 512, log2 scores in [rows][sp]
            gemm.f16(w.qcat, w.kbase2, w.S, rows, sp, 512, sp, 0.0f);
            if (ev_on) bs[kvh][bi][1] = idx, cudaEventRecord(ev[idx++], st);
            if (base_cells == DQ_MAXB) {
                if (sm2) dense_softmax_full2(w.S, rows, w.info + b0 * DQ_INFO, w.Pcat, w.mbuf, w.lbuf, st);
                else dense_softmax_full(w.S, rows, w.info + b0 * DQ_INFO, w.Pcat, w.mbuf, w.lbuf, st);
            } else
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
        std::fprintf(stderr, "qsa_prompt_attn_dense: used pos0=%lld n=%lld base=%d sp=%d blocks=%d\n",
                     (long long)pos0, (long long)n_q, base_cells, sp, nblk);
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
