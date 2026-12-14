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
constexpr int DQ_MAXQ = 256;    // queries per GEMM block
constexpr int DQ_INFO = 6;

struct DenseWs {
    uint16_t* qhi = nullptr;
    uint16_t* qlo = nullptr;
    uint16_t* phi = nullptr;
    uint16_t* plo = nullptr;
    float* S = nullptr;
    float* O = nullptr;
    float* mbuf = nullptr;
    float* lbuf = nullptr;
    uint16_t* kbase = nullptr;
    uint16_t* vt = nullptr;
    int32_t* info = nullptr;
    int32_t* flag = nullptr;
    int64_t info_cap = 0;
};

DenseWs g_ws[64];
cudaEvent_t g_ev[64][256];
bool g_ev_done[64] = {};

bool ensure_ws(int dev, int64_t n_q) {
    DenseWs& w = g_ws[dev];
    const int R = DQ_MAXQ * DQ_G;
    const int SP = (DQ_MAXB + 15) & ~15;   // 2064: GEMM N/K multiples of 16
    auto mk = [](void** p, size_t bytes) { return *p != nullptr || cudaMalloc(p, bytes) == cudaSuccess; };
    bool ok = mk((void**)&w.qhi, (size_t)R * DQ_HD * 2);
    ok = ok && mk((void**)&w.qlo, (size_t)R * DQ_HD * 2);
    ok = ok && mk((void**)&w.phi, (size_t)R * SP * 2);
    ok = ok && mk((void**)&w.plo, (size_t)R * SP * 2);
    ok = ok && mk((void**)&w.S, (size_t)R * SP * 4);
    ok = ok && mk((void**)&w.O, (size_t)R * DQ_HD * 4);
    ok = ok && mk((void**)&w.mbuf, (size_t)R * 4);
    ok = ok && mk((void**)&w.lbuf, (size_t)R * 4);
    ok = ok && mk((void**)&w.kbase, (size_t)SP * DQ_HD * 2);
    ok = ok && mk((void**)&w.vt, (size_t)DQ_HD * SP * 2);
    ok = ok && mk((void**)&w.flag, 4);
    if (!ok) return false;
    if (w.info_cap < n_q) {
        if (w.info != nullptr) cudaFree(w.info);
        w.info = nullptr;
        w.info_cap = 0;
        if (cudaMalloc((void**)&w.info, (size_t)n_q * DQ_INFO * 4) != cudaSuccess) return false;
        w.info_cap = n_q;
    }
    return true;
}

}  // namespace

bool qsa_prompt_attn_dense(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids,
                           const int32_t* steps, int64_t cap, const strata::kernels::QsaShapes& s, float* attn,
                           int64_t n_q, int64_t pos0, Gemm& gemm, void* stream) {
    using namespace strata::kernels;
    static const bool dbg = std::getenv("MAYA_PROMPT_ATTN_DENSE_DEBUG") != nullptr;
    auto refuse = [&](const char* why) {
        if (dbg) std::fprintf(stderr, "qsa_prompt_attn_dense: refused (%s) pos0=%lld n=%lld\n", why, (long long)pos0, (long long)n_q);
        return false;
    };
    if (n_q <= 0) return true;
    if (s.head_dim != DQ_HD || s.n_head != 24 || s.n_head_kv != 2 || s.idx_block != 4) return refuse("geometry");
    if (pools.k_pool == nullptr || pools.v_pool == nullptr || pools.k_q != nullptr) return refuse("pools not fp16");
    if (pools.page_table == nullptr || ids == nullptr || steps == nullptr || cap <= 0 || cap > 4096) return refuse("args");
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return refuse("device");
    }
    if (!ensure_ws(dev, n_q)) {
        cudaGetLastError();
        return refuse("workspace alloc");
    }
    DenseWs& w = g_ws[dev];
    cudaStream_t st = (cudaStream_t) stream;
    const int64_t pos_last = pos0 + n_q - 1;
    const int base_cells = (int)std::min<int64_t>(DQ_MAXB, pos_last + 1);
    const int sp = (base_cells + 15) & ~15;   // GEMM K (PV) and N (QK) must be multiples of 16 for the fast kernel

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
    // (debug) event markers: gather, qk, softmax, pv, tail - first call only, printed once
    const bool ev_on = dbg && !g_ev_done[dev];
    const int nblk = (int)((n_q + DQ_MAXQ - 1) / DQ_MAXQ);
    int ev_i = 0;
    if (ev_on) {
        for (int j = 0; j < 2 * nblk * 5 + 8; ++j) cudaEventCreate(&g_ev[dev][j]);
        cudaEventRecord(g_ev[dev][ev_i++], st);
    }
    for (int kvh = 0; kvh < nkv; ++kvh) {
        // base cells: K rows contiguous ([base][256]) and V transposed ([256][sp], padding columns zero)
        if (cudaMemsetAsync(w.vt, 0, (size_t)DQ_HD * sp * 2, st) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (cudaMemsetAsync(w.kbase, 0, (size_t)sp * DQ_HD * 2, st) != cudaSuccess) {
            cudaGetLastError();
            return refuse("memset kbase");
        }
        dense_gather_k((const uint16_t*)pools.k_pool, pools.page_table, nkv, ps, kvh, base_cells, w.kbase, st);
        dense_gather_vt((const uint16_t*)pools.v_pool, pools.page_table, nkv, ps, kvh, base_cells, sp, w.vt, st);
        if (ev_on) cudaEventRecord(g_ev[dev][ev_i++], st);
        for (int64_t b0 = 0; b0 < n_q; b0 += DQ_MAXQ) {
            const int nq = (int)std::min<int64_t>(DQ_MAXQ, n_q - b0);
            const int rows = nq * DQ_G;
            if (ev_on) cudaEventRecord(g_ev[dev][ev_i++], st);
            dense_qsplit(q, b0, nq, kvh, (void*)w.qhi, (void*)w.qlo, st);
            // S = Qhi * K_base^T + Qlo * K_base^T  (FP32 accumulate; [rows][base] with row stride sp)
            gemm.f16(w.qhi, w.kbase, w.S, rows, sp, DQ_HD, sp, 0.0f);
            gemm.f16(w.qlo, w.kbase, w.S, rows, sp, DQ_HD, sp, 1.0f);
            if (ev_on) cudaEventRecord(g_ev[dev][ev_i++], st);
            // masked log2-softmax -> P hi/lo FP16 (row stride sp), m and l per row
            dense_softmax(w.S, rows, base_cells, sp, w.info + b0 * DQ_INFO, (void*)w.phi, (void*)w.plo, w.mbuf, w.lbuf, g, st);
            if (ev_on) cudaEventRecord(g_ev[dev][ev_i++], st);
            // O = Phi * V^T + Plo * V^T  (V^T is [256][sp]; K = sp)
            gemm.f16(w.phi, w.vt, w.O, rows, DQ_HD, sp, DQ_HD, 0.0f);
            gemm.f16(w.plo, w.vt, w.O, rows, DQ_HD, sp, DQ_HD, 1.0f);
            if (ev_on) cudaEventRecord(g_ev[dev][ev_i++], st);
            // merge the <=3 selected tail cells (FP32) and normalise into attn
            dense_tail(q, b0, nq, kvh, (const uint16_t*)pools.k_pool, (const uint16_t*)pools.v_pool,
                       pools.page_table, nkv, ps, w.info + b0 * DQ_INFO, w.O, w.mbuf, w.lbuf, attn, g, st);
            if (ev_on) cudaEventRecord(g_ev[dev][ev_i++], st);
        }
    }
    if (ev_on) {
        cudaEventRecord(g_ev[dev][ev_i++], st);
        cudaStreamSynchronize(st);
        double ms[6] = {0, 0, 0, 0, 0, 0};   // check, gather, qk, softmax, pv, tail
        int n_ev = ev_i;
        // markers: [0]=start, per kvh: [gather_end], per block: [before qk](after qsplit), [after qk], [after sm], [after pv], [after tail]
        float t = 0;
        // recompute by walking: events 1..: gather markers are at positions where 5-marker blocks are not, so tag by order
        g_ev_done[dev] = true;
        std::fprintf(stderr, "qsa_prompt_attn_dense: pos0=%lld n=%lld base=%d sp=%d blocks=%d events=%d\n",
                     (long long)pos0, (long long)n_q, base_cells, sp, nblk, n_ev);
        float t0 = 0;
        cudaEventElapsedTime(&t0, g_ev[dev][0], g_ev[dev][n_ev - 1]);
        std::fprintf(stderr, "  total %.3f ms\n", t0);
        // event layout: 0=start; for each kvh: gather_end, then per block 5 markers; final end marker
        int idx = 1;
        for (int kvh = 0; kvh < nkv; ++kvh) {
            float a = 0, b = 0;
            cudaEventElapsedTime(&a, g_ev[dev][0], g_ev[dev][idx]);
            std::fprintf(stderr, "  kvh%d gather_end@%.3f ms\n", kvh, a);
            idx++;
            for (int b0 = 0; b0 < nblk; ++b0) {
                const int base = idx;
                float qk = 0, sm = 0, pv = 0, tl = 0;
                cudaEventElapsedTime(&qk, g_ev[dev][base + 0], g_ev[dev][base + 1]);
                cudaEventElapsedTime(&sm, g_ev[dev][base + 1], g_ev[dev][base + 2]);
                cudaEventElapsedTime(&pv, g_ev[dev][base + 2], g_ev[dev][base + 3]);
                cudaEventElapsedTime(&tl, g_ev[dev][base + 3], g_ev[dev][base + 4]);
                ms[2] += qk; ms[3] += sm; ms[4] += pv; ms[5] += tl;
                idx += 5;
            }
        }
        cudaEventElapsedTime(&t, g_ev[dev][0], g_ev[dev][idx]);
        ms[0] = 0; ms[1] = 0;
        std::fprintf(stderr, "  sum qk %.2f ms, softmax %.2f ms, pv %.2f ms, tail %.2f ms, total %.2f ms\n",
                     ms[2], ms[3], ms[4], ms[5], t);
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

namespace strata::prefill {
bool qsa_prompt_attn_dense(const float*, const strata::kernels::QsaAttnPools&, const int32_t*, const int32_t*, int64_t,
                           const strata::kernels::QsaShapes&, float*, int64_t, int64_t, Gemm&, void*) {
    return false;
}
}  // namespace strata::prefill

#endif  // defined(STRATA_USE_MUSA)
