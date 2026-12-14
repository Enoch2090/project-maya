// src/core/verify.cpp - see include/strata/core/verify.hpp.
#include "strata/core/verify.hpp"
#if defined(_WIN32)
#include <intrin.h>
#endif

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/progress.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <map>
#include <string>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include "strata/platform/cpu_relax.hpp"

namespace strata::core {
namespace {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
const bool g_dbg = std::getenv("MAYA_VERIFY_DEBUG") != nullptr;
// MAYA_WIN_BREAKDOWN=1: host steady_clock accounting of the verify windows (this file) and of the decode windows
// (generate.cpp).  >=2: also cudaEvent spans of the window's graph segments on each card's GPU timeline.
const int g_wb_level = [] { const char* v = std::getenv("MAYA_WIN_BREAKDOWN"); return v != nullptr ? std::atoi(v) : 0; }();
const bool g_wb_on = g_wb_level != 0;
// MAYA_WIN_SEGPROF=<file>: one line a window-graph segment - device, T, pos0, segment, its first layer, its last
// layer, GPU ms (the cudaEvent span of the segment's nodes).  MAYA_VERIFY_PROF_DUMP=<file>: the raw GPU stage
// stamps in cycles (MAYA_VERIFY_PROFILE=1), for offline analysis of the clock domain.
static FILE* const g_segprof = [] {
    const char* f = std::getenv("MAYA_WIN_SEGPROF");
    return f != nullptr && f[0] ? std::fopen(f, "a") : nullptr;
}();
static FILE* const g_profdump = [] {
    const char* f = std::getenv("MAYA_VERIFY_PROF_DUMP");
    return f != nullptr && f[0] ? std::fopen(f, "a") : nullptr;
}();
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    return s;
}

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

// (diagnostic) layer 3's K and V as they sit in the KV cache, positions 0..15, fp16 -> fp32:
// [position][kv head][K, V][dim].  MAYA_PROBE_KV_DIR names the directory; `moment` names the file.
void dump_layer3_kv(const SessionState& ss, const char* moment) {
    const char* dir = std::getenv("MAYA_PROBE_KV_DIR");
    if (dir == nullptr || ss.qsa_states == nullptr) return;
    const QsaState& st = ss.qsa_states[0];          // layer 3 is the first attention layer
    const int64_t ps = strata::kernels::qsa_real_shapes().page_size, nkv = strata::kernels::qsa_real_shapes().n_head_kv,
                  hd = strata::kernels::qsa_real_shapes().head_dim;
    std::vector<int32_t> table(16, -1);
    if (st.page_table) cudaMemcpy(table.data(), st.page_table, 64, cudaMemcpyDeviceToHost);
    std::vector<uint16_t> row((size_t) hd);
    const std::string path = std::string(dir) + "/" + moment + ".bin";
    if (FILE* tf = std::fopen((std::string(dir) + "/" + moment + ".table.txt").c_str(), "w")) {   // the page table and the state's sizes
        for (int64_t v : table) std::fprintf(tf, "%d ", (int) v);
        std::fprintf(tf, "| max_cells %lld, kv_mode %d, n_slots %lld\n", (long long) st.max_cells, (int) st.kv_mode, (long long) st.n_slots);
        std::fclose(tf);
    }
    (void) cudaDeviceSynchronize();
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
        for (int64_t pos = 0; pos < 16; ++pos)
            for (int64_t h = 0; h < nkv; ++h)
                for (int which = 0; which < 2; ++which) {
                    const int64_t page = table[(size_t) (pos / ps)];
                    std::vector<float> out((size_t) hd, 0.0f);
                    if (page >= 0) {
                        const int64_t r = (page * nkv + h) * ps + (pos % ps);
                        const uint16_t* pool = which == 0 ? st.k_pool : st.v_pool;
                        if (pool && cudaMemcpy(row.data(), pool + (size_t) r * hd, (size_t) hd * 2, cudaMemcpyDeviceToHost) == cudaSuccess)
                            for (int64_t d = 0; d < hd; ++d) {   // fp16 -> fp32
                                const uint16_t u = row[(size_t) d];
                                const uint32_t sgn = (uint32_t) (u >> 15) << 31, ex = (u >> 10) & 0x1Fu, man = (uint32_t) (u & 0x3FFu) << 13;
                                const uint32_t w = ex == 0 ? sgn : sgn | ((ex + 112u) << 23) | man;
                                out[(size_t) d] = *(const float*) &w;
                            }
                    }
                    std::fwrite(out.data(), 4, out.size(), f);
                }
        std::fclose(f);
    }
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

}  // namespace


// (diagnostic) a CUDA error some unchecked call left behind, and where it is first noticed
void cuda_error_probe(const char* where) {
    int dev = -1;
    cudaGetDevice(&dev);
    if (const cudaError_t e = cudaGetLastError())
        std::fprintf(stderr, "maya dbg: cuda error first seen at %s (current device %d): %s\n", where, dev, cudaGetErrorString(e));
}

namespace {
std::atomic<const Verifier*> g_diag_verifier{nullptr};
static std::vector<float> g_host_probe;   // (diagnostic) [layer][16]: 10 ids as bits, 4 of the activation
static std::vector<uint32_t> g_flag_probe;   // (diagnostic) [layer][4]: counter, A, B, M at the start of serving
void diag_active_verifier(std::FILE* f) {
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
}  // namespace

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    std::fprintf(f, "  verify window: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u\n", last_t_, (long long) last_pos0_, cur_layer_ + 1,
                 rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_));
}

Verifier::~Verifier() {
    if (prof_on_ && prof_windows_ > 0) {   // (diagnostic) the window's GPU stages, per window
        const std::string pr = profile_report();
        if (!pr.empty()) std::fprintf(stderr, "maya decode GPU stages (ms/window):%s\n", pr.c_str());
    }
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    if (cs_) cudaStreamSynchronize(cs_);
    for (auto& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    if (commit_exec_) cudaGraphExecDestroy(commit_exec_);
    for (auto& e : wb_ev_) if (e) cudaEventDestroy(e);
    if (cs_) cudaStreamDestroy(cs_);
    if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
    if (arena_) cudaFree(arena_);
    if (prof_shared_) cudaFree(prof_shared_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_ple_, h_out_, h_x_, h_ids_, h_w_, h_seq_, h_flag_, h_ymiss_,
                     h_flagA_, h_plan_, h_flagB_};
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    cudaGetDevice(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
    if (max_t < 2 || max_t > strata::kernels::kVerifyMaxT || max_t > strata::kernels::cpu::MAXT) {
        err = "verify: the window must hold 2.." + std::to_string(strata::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != 10 || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
#if defined(STRATA_USE_MUSA)
    seg_layers_ = 10;   // ~50-70 nodes a layer: a segment stays under MUSA's ~550-node limit with margin
    if (const char* sl = std::getenv("MAYA_SEG_LAYERS")) seg_layers_ = std::atoi(sl);   // (diagnostic) the segment size
#else
    seg_layers_ = 0;
#endif
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const strata::kernels::QsaShapes s = shapes_of(g);
    cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[0].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * strata::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed"; return false; }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        plan_i32_ = ptr_off + 4 * cap + (cap + 1) + 1;
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed";
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }

    // ---- the device arena: the same sequence counted, then carved
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * strata::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, (int) T));
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); y_dummy_ = b.take<float>(T * ZV);
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        gr_partial_ = b.take<float>(4 * 8 * (uint64_t) g.hc_lr);   // the down K split's partials
        state_save_ = b.take<float>(1u << 20);   // 4 MB: a GDN layer's state slice, for the timing probe
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        staging_ = b.take<uint8_t>((uint64_t) kStagingBlobs * strata::kernels::cpu::expert_layout().max_blob);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
        hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
            strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
            strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)));
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        sh_bf16_ = b.take<uint16_t>(T * N); sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
        head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        hist_snap_ = b.take<float>(T * HS);
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_, 0, count.used);
    if (std::getenv("MAYA_PROBE_RS") != nullptr) {   // (diagnostic) a pinned slot a layer: HC rs values + 64 of R
        rs_snap_ = nullptr;
        if (cudaHostAlloc((void**) &rs_snap_, (size_t) (g.n_layers + 12 * kStampSlots) * kRsSnapFloats * 4, cudaHostAllocMapped) != cudaSuccess) {
            rs_snap_ = nullptr; (void) cudaGetLastError();
        } else std::memset(rs_snap_, 0, (size_t) (g.n_layers + 12 * kStampSlots) * kRsSnapFloats * 4);
        if (cudaHostAlloc((void**) &qsa_snap_, (size_t) 22528 * 4, cudaHostAllocMapped) != cudaSuccess) { qsa_snap_ = nullptr; (void) cudaGetLastError(); }
        else std::memset(qsa_snap_, 0, (size_t) 22528 * 4);
        if (cudaMalloc((void**) &flags_dev_, (size_t) g.n_layers * 64) != cudaSuccess) { flags_dev_ = nullptr; (void) cudaGetLastError(); }
        dump_layer3_kv(*ss_, "after_prefill");
        if (ss_ != nullptr && ss_->gdn_state != nullptr) {   // (diagnostic) what prefill left in every GDN layer
            (void) cudaDeviceSynchronize();
            const size_t nst = (size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
            const size_t gf = nst + (size_t) g.ssm_conv_channels * (size_t) (g.ssm_d_conv - 1);
            std::vector<float> a(nst);
            int64_t shown = 0;
            for (int64_t gi = 0; gi < g.n_gdn_layers() && shown < 6; ++gi) {
                if (cudaMemcpy(a.data(), ss_->gdn_state + (size_t) gi * gf, nst * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    std::fprintf(stderr, "maya dbg: after prefill, gdn state #%lld: read failed (%s)\n", (long long) gi, cudaGetErrorString(cudaGetLastError()));
                    break;
                }
                int bad = 0; double mx = 0, sum = 0;
                for (size_t i = 0; i < nst; ++i) { if (!std::isfinite(a[i])) ++bad; else { const double v = std::fabs((double) a[i]); mx = std::fmax(mx, v); sum += v; } }
                std::fprintf(stderr, "maya dbg: after prefill, gdn state #%lld: nonfinite %d of %zu, max|.| %.4g, mean|.| %.4g, first %.4g %.4g %.4g %.4g\n",
                             (long long) gi, bad, nst, mx, sum / (double) nst, (double) a[0], (double) a[1], (double) a[2], (double) a[3]);
                ++shown;
            }
            std::fflush(stderr);
        }
    }
    prof_on_ = std::getenv("MAYA_VERIFY_PROFILE") != nullptr;
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 4;
        if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
        if (prof_on_ && cudaMalloc((void**) &prof_shared_, (size_t) g.n_layers * 8 * 8) == cudaSuccess) {
            cudaMemset(prof_shared_, 0, (size_t) g.n_layers * 8 * 8);
            prof_sh_h_.assign((size_t) g.n_layers * 8, 0);
        } else { cudaGetLastError(); prof_shared_ = nullptr; }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = kStagingBlobs;
    (void) TS;
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "verify: copy stream create failed";
        return false;
    }
    if (cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "verify: stream create failed";
        return false;
    }
    if (g_wb_level >= 2 || g_segprof != nullptr) {
        wb_ev_on_ = true;
        for (int i = 0; i < 66; ++i)
            if (cudaEventCreate(&wb_ev_[i]) != cudaSuccess) { wb_ev_on_ = false; (void) cudaGetLastError(); break; }
    }
    // E-6: a layer whose routed experts are all resident is planned on the device.  This was opt-in and off by
    // default ("exact, but neutral on RIBPC 1-2 GPUs"); it is not neutral here: the host publishing a plan a
    // layer costs two PCIe round trips, and with the whole model resident the device can decide the same plan
    // itself.  Measured 110 -> 72 ms/token on the 4K window.  A group whose experts are not all resident makes
    // resident_plan clear `skip` and the layer falls back to the host's plan, so the fallback is exact.
    {
        const char* v = std::getenv("MAYA_VERIFY_DEVICE_PLAN");
        device_plan_ = v == nullptr || std::atoi(v) != 0;
    }
    if (device_plan_) {
        bool ok2 = cudaMalloc((void**) &skip_, 64) == cudaSuccess && cudaMemset(skip_, 0, 64) == cudaSuccess;
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMemcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok2) { cudaGetLastError(); device_plan_ = false; }
    }
    std::fprintf(stderr, "maya verify: window up to %d tokens, %.1f MiB of device buffers\n", max_t,
                 (double) count.used / 1048576.0);
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

bool Verifier::read_head_logits(int rows, float* host, std::string& err) {
    if (next_ != nullptr) return next_->read_head_logits(rows, host, err);
    if (rows < 0 || rows > max_t_ || head_logits_ == nullptr) {
        err = "verify: no head logits for that many rows";
        return false;
    }
    if (rows == 0) return true;
    if (cudaSetDevice(device_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess ||
        cudaMemcpy(host, head_logits_, (size_t) rows * (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
        err = std::string("verify: reading the head logits failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    (void) cudaGetLastError();   // (drop a stale error so the first check reports the call that really failed)
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    const int G = (split_ && T >= 2) ? 2 : 1;
    static const bool dec_batch = [] { const char* v = std::getenv("MAYA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // (diagnostic) repeat-ablation probes: each pass is re-issued with the same inputs and the same output
    // buffer, so the token stream stays identical and the extra time prices exactly that pass.
    static const int head_reps = [] { const char* v = std::getenv("MAYA_HEAD_REPS"); return v && std::atoi(v) > 1 ? std::atoi(v) : 1; }();
    static const int headmix_reps = [] { const char* v = std::getenv("MAYA_HEADMIX_REPS"); return v && std::atoi(v) > 1 ? std::atoi(v) : 1; }();
    static const int dense_reps = [] { const char* v = std::getenv("MAYA_DENSE_REPS"); return v && std::atoi(v) > 1 ? std::atoi(v) : 1; }();
    static const int hc_reps = [] { const char* v = std::getenv("MAYA_HC_REPS"); return v && std::atoi(v) > 1 ? std::atoi(v) : 1; }();
    auto mmvq_dense = [&](int ty, const void* w, const void* x, float* y, int ni, int no, int nc) {
        for (int rep = 0; rep < dense_reps; ++rep) native_mmvq(ty, w, x, y, ni, no, nc, cs);
    };
    auto stamp = [&](int64_t l, int i, int grp) {
        if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs);
        if (rs_snap_ != nullptr && l < 11 && grp == 0 && i < kStampSlots) {   // (diagnostic) layers 0..6 at every stamp
            float* dst = rs_snap_ + ((size_t) (g.n_layers + (int) l * kStampSlots + i)) * kRsSnapFloats;
            cudaMemcpyAsync(dst, w_, 16, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + 4, shared_, 16, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + 8, mixed_, 16, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + 12, logits_, 16, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + 16, hit_out_, 16, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + 20, parts_, 16, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + 24, bo_, 16, cudaMemcpyDeviceToHost, cs);
            if (l == 0 && i == 6) {   // what the GDN was given and produced (layer 0: its state index is 0)
                cudaMemcpyAsync(dst + 28, y_, 16, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 32, z_, 16, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 36, gate_L_, 16, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 40, beta_L_, 16, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 44, h_L_, 16, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 48, qkv_L_, 16, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 52, mixed_, 16, cudaMemcpyDeviceToHost, cs);
            }
            if (flags_dev_ != nullptr) {   // (diagnostic) the doorbell counter at three points of the layer
                if (i == 1) record_u32x3(m_seq_, m_seq_, m_seq_, flags_dev_ + (size_t) l * 16 + 11, cs);
                if (i == 18) record_u32x3(m_seq_, m_seq_, m_seq_, flags_dev_ + (size_t) l * 16 + 3, cs);
                if (i == 22) record_u32x3(m_flagA_, m_flagB_, m_flag_, flags_dev_ + (size_t) l * 16 + 8, cs);
                if (i == 24) record_u32x3(m_seq_, m_seq_, m_seq_, flags_dev_ + (size_t) l * 16 + 7, cs);
            }
            if (i == 19 && flags_dev_ != nullptr) record_u32x3(m_flagA_, m_flagB_, m_flag_, flags_dev_ + (size_t) l * 16, cs);   // (diagnostic) did the wait wait?
            if (i == 17 || i == 18) cudaMemcpyAsync(dst + 40, ids_, (size_t) K * 4, cudaMemcpyDeviceToHost, cs);   // (diagnostic) the ids at the doorbell
            if (i == 22) {   // (diagnostic) the plan this layer's post() used, and the skip flag
                cudaMemcpyAsync(dst + 300, plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), 96, cudaMemcpyDeviceToHost, cs);
                if (skip_ != nullptr) cudaMemcpyAsync(dst + 324, skip_ + grp, 4, cudaMemcpyDeviceToHost, cs);
            }
            if (i == 24) {   // after the combine: every slot's expert id, weight, output; the block output and the shared expert's, whole
                cudaMemcpyAsync(dst + 28, w_, 40, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 38, ids_, 40, cudaMemcpyDeviceToHost, cs);
                for (int e = 0; e < (int) K; ++e) cudaMemcpyAsync(dst + 48 + e, parts_ + (size_t) e * N, 4, cudaMemcpyDeviceToHost, cs);
                for (int e = 0; e < (int) K; ++e) cudaMemcpyAsync(dst + 58 + e, hit_out_ + (size_t) e * N, 4, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 96, bo_, (size_t) N * 4, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 96 + N, shared_, (size_t) N * 4, cudaMemcpyDeviceToHost, cs);
            }
        }
            if (qsa_snap_ != nullptr && l == 3 && grp == 0) {   // (the first window is one token: tb = 0)   // (diagnostic) layer 3's attention internals
                float* q = qsa_snap_;
                auto cp = [&](const float* src, int64_t n, int64_t off) { cudaMemcpyAsync(q + off, src, (size_t) n * 4, cudaMemcpyDeviceToHost, cs); };
                const int64_t NKVd = NKV, NHd = NH, HDd = HD, IQd = IQ, IDd = ID, Nd = N;
                if (i == 8) { cp(kcur_, NKVd * HDd, 0); cp(vcur_, NKVd * HDd, 512); }
                if (i == 10) { cp(qidx_, IQd * IDd, 1024); cp(qcur_, NHd * HDd, 1536); }
                if (i == 13) cp(attn_, NHd * HDd, 7680);
                if (i == 14) cp(attn32_, NHd * HDd, 13824);
                if (i == 16) cp(bo_, Nd, 19968);
            }
    };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    groups_[T] = G;
    if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: record_window enter T=%d\n", T);

    // ---- the window's inputs, from mapped staging.  The window's FIRST graph alone records these and the
    // embeddings below: a later segment starts at a layer whose residual already holds the previous
    // segment's result, and broadcasting the embedding over it would discard that.
    const bool seg_first = seg_layers_ <= 0 || lb_ == seg_first_layer_;
    // (pure index arithmetic the layers and the epilogue use, defined for every segment)
    const int64_t HB = Verifier::handoff_floats(g);
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);
    if (seg_first) {
    // ---- the window's inputs, from mapped staging
    copy_i32_from_mapped(tok_, h_tok_, T, cs);
    copy_i32_from_mapped(step_, h_step_, (int64_t) T * kStepCount, cs);
    if (std::getenv("MAYA_MUSA_TRACE")) {
        std::fprintf(stderr, "maya dbg: window copies enqueued, err=%s seq=%u\n",
                     cudaGetErrorString(cudaGetLastError()), *(volatile uint32_t*) h_seq_);
    }
    copy_i32_from_mapped(pos_, h_pos_, (int64_t) MT * (NH + NKV + IQ), cs);
    if (ple_on) copy_from_mapped(ple_, h_ple_, (int64_t) T * N, cs);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = Verifier::handoff_floats(g);
    if (lb_ > 0) {
        for (int t = 0; t < T; ++t) {
            copy_from_mapped(Rt(t), hand_in_ + (size_t) t * HB, HC * N, cs);
            copy_from_mapped(bo_ + (size_t) t * N, hand_in_ + (size_t) t * HB + HC * N, N, cs);
            copy_from_mapped(inj2_ + (size_t) t * HC, hand_in_ + (size_t) t * HB + HC * N + N, HC, cs);
        }
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
        ne->gather_dev(tok_, T, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }

    if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: rw emb done\n");

    }   // (end of the first segment's prologue)

    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx((size_t) g.n_layers, -1), qsa_idx((size_t) g.n_layers, -1);
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
            else gdn_idx[(size_t) l] = gi++;
        }
    }

    // ---------------------------------------------------------------- pre(l, group): up to the ring
    auto pre = [&](int64_t l, int grp) -> bool {
        if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: pre l=%lld enter\n", (long long) l);
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        stamp(l, 0, grp);
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        bool pending = l > 0 && !cvec().covers(l - 1);
        if (l == 1 && ple_on) {
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes());
            for (int t = tb; t < te; ++t) {
                gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                try {
                    ple_block(ple_ + t * N, Rt(t), ss.ple.hist, ss.ple.w, po, ss.ple.scratch, cs);
                    ple_history_advance(ss.ple.hist, normalized, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                copy_from_mapped(hist_snap_ + (size_t) t * HS, ss.ple.hist, HS, cs);
            }
            pending = false;
        }
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                a.partial = gr_partial_;
            }
            static const bool hc_split = [] { const char* v = std::getenv("MAYA_HC_SPLIT"); return v == nullptr || v[0] != '0'; }();
            if (!hc_split)
                for (int t = 0; t < n; ++t) fa[t].partial = nullptr;
            // MAYA_HC_REPS: `apply` writes R in place, so the R the read saw is saved aside and restored before
            // every extra pass; after the last pass R holds the value one pass would leave, as if never repeated.
            if (hc_reps > 1 && state_save_ != nullptr) {
                const size_t rfloats = (size_t) n * (size_t) (HC * N);
                (void) cudaMemcpyAsync(state_save_, Rt(tb), rfloats * 4, cudaMemcpyDeviceToDevice, cs);
                for (int rep = 0; rep < hc_reps; ++rep) {
                    if (rep > 0) (void) cudaMemcpyAsync(Rt(tb), state_save_, rfloats * 4, cudaMemcpyDeviceToDevice, cs);
                    fused_gr_read_multi(fa, n, xn_ + (size_t) tb * HC * N, cs,
                                        (prof_on_ && grp == 0 && rep == 0) ? prof_ : nullptr,
                                        (int) (l * kProfPer + (half == 0 ? 27 : 30)));
                }
            } else
            fused_gr_read_multi(fa, n, xn_ + (size_t) tb * HC * N, cs, (prof_on_ && grp == 0) ? prof_ : nullptr,
                                (int) (l * kProfPer + (half == 0 ? 27 : 30)));
        };
        gr_read_group(0, pending, inj2_, inj_);
        stamp(l, 1, grp);
        if (rs_snap_ != nullptr && grp == 0) {   // (diagnostic: MAYA_PROBE_RS=1) what layer l's GR read saw
            float* dst = rs_snap_ + (size_t) l * kRsSnapFloats;
            cudaMemcpyAsync(dst, rs_, (size_t) HC * 4, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + HC, Rt(0), (size_t) N * 4, cudaMemcpyDeviceToHost, cs);
        }
        float* xm = mixed_ + tb * N;
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                const int64_t gi = gdn_idx[(size_t) l];
                float* state = ss.gdn_state + (size_t) gi * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_ + (size_t) gi * MT * C;
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
                native_quantize_q8_1(xm, xq_, (int) N, n, cs);
                mmvq_dense(wqkv->native_type, wqkv->native_data, xq_, qkv + (size_t) tb * C, (int) N, (int) C, n);
                stamp(l, 2, grp);
                stamp(l, 3, grp);
                mmvq_dense(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n);
                stamp(l, 5, grp);
                if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: pre l=%lld C (mixer enter)\n", (long long) l);
                // the recurrence from the untouched state over tokens [0, te); outputs only for this group's
                if (rs_snap_ != nullptr && l == 0 && grp == 0)   // (diagnostic) the GDN output norm's weights, by a graph copy
                    cudaMemcpyAsync(rs_snap_ + ((size_t) (g.n_layers + 6)) * kRsSnapFloats + 56, wnm->data, 16, cudaMemcpyDefault, cs);
                // (probe) price the mixer: the state slice is saved aside and restored before each extra pass, so
                // the output stays what one pass makes.  The buffer is carved with the window's others - a
                // cudaMalloc cannot be captured.
                static const int mix_reps = [] { const char* v = std::getenv("MAYA_MIX_REPS"); return v ? std::atoi(v) : 1; }();
                if (mix_reps > 1 && state_save_ != nullptr) {
                    const size_t sbytes = (size_t) gdn_floats * 4;
                    (void) cudaMemcpyAsync(state_save_, state, sbytes, cudaMemcpyDeviceToDevice, cs);
                    for (int rep = 0; rep < mix_reps; ++rep) {
                        if (rep > 0) (void) cudaMemcpyAsync(state, state_save_, sbytes, cudaMemcpyDeviceToDevice, cs);
                                        gdn_mixer_fused(state, conv, qkv, (const float*) wc->data, xm, (const uint16_t*) wa->data,
                                (const uint16_t*) wb->data, (const float*) wdt->data, (const float*) wsa->data, z_,
                                (const float*) wnm->data, hb, gate, beta, EPS, (int) C, y_, (int) HK, (int) HV, te, tb,
                                tb, xq_ + (size_t) tb * (ZV / 32), (int) N, cs);
                    }
                } else
                                gdn_mixer_fused(state, conv, qkv, (const float*) wc->data, xm, (const uint16_t*) wa->data,
                                (const uint16_t*) wb->data, (const float*) wdt->data, (const float*) wsa->data, z_,
                                (const float*) wnm->data, hb, gate, beta, EPS, (int) C, y_, (int) HK, (int) HV, te, tb,
                                tb, xq_ + (size_t) tb * (ZV / 32), (int) N, cs);
                stamp(l, 6, grp);
                mmvq_dense(wout->native_type, wout->native_data, xq_, bo_ + tb * N, (int) ZV, (int) N, n);
            } else {
                // ======================= QSA =======================
                const int64_t qi = qsa_idx[(size_t) l];
                const QsaState& st = ss.qsa_states[qi];
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, cs);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, cs);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, (float) qsa_freq_base(), pos, cs);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (MAYA_DEC_BATCH=0: token by token)
                const bool qb = dec_batch && n > 1 && native_qsa_enabled() && native_rope_enabled() && !st.kv_q4;
                native_quantize_q8_1(xm, xq_, (int) N, n, cs);
                if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, cs);
                else for (int t = tb; t < te; ++t)
                    bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, cs);
                stamp(l, 7, grp);
                mmvq_dense(wk->native_type, wk->native_data, xq_, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD), n);
                mmvq_dense(wv->native_type, wv->native_data, xq_, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD), n);
                if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_q4) {   // Q4_0 KV (kv_q4.hpp): K and V rotated before they are stored
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
                if (grp == 0) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, cs);
                for (int t = tb; t < te; ++t) {
                    const int32_t* step_t = step_ + t * kStepCount;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, kcur_ + t * NKV * HD, s, cs, nullptr);
                        kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                    else
                        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kcur_ + t * NKV * HD,
                                       vcur_ + t * NKV * HD, s, cs, &st.host);
                }
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                for (int t = tb; t < te; ++t)
                    native_qsa_indexer_append(idx_raw + t * ID, step_ + t * kStepCount + kStepPos, 0,
                                              (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                              (float) qsa_freq_base(), cs);
                stamp(l, 9, grp);
                mmvq_dense(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD), n);
                if (qb) {
                    if (!strata::kernels::memcpy2d_rows(qcur_ + tb * NH * HD, (size_t) HD * 4, qfull_ + tb * NH * 2 * HD, (size_t) HD * 2 * 4,
                                          (size_t) HD * 4, (size_t) (n * NH), cs)) {
                        err = "verify: the q/gate split failed";
                        return false;
                    }
                    norm_rope(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH);
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                              N, IQ * ID, n, cs);
                    norm_rope(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ);
                } else {
                for (int t = tb; t < te; ++t) {
                    float* qc = qcur_ + t * NH * HD;
                    if (!strata::kernels::memcpy2d_rows(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                                          (size_t) HD * 4, (size_t) NH, cs)) {
                        err = "verify: the q/gate split failed";
                        return false;
                    }
                    norm_rope(qc, wqn, (int) NH, (int) HD, pos_ + t * NH);
                    if (st.kv_q4) fwht256_inplace_cuda(qc, NH, cs);   // <Hq, Hk> = <q, k>
                }
                for (int t = tb; t < te; ++t) {
                    float* qx = qidx_ + t * IQ * ID;
                    bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), cs);
                    norm_rope(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH);
                }
                }
                stamp(l, 10, grp);
                qsa_block_scores(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n, max_blocks_,
                                 s, scores_ + (size_t) tb * max_blocks_, cs);
                qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_, s,
                               sel_ + (size_t) tb * cap_, cs);
                stamp(l, 11, grp);
                // KV streaming: the n selections' blocks resident (device-side, inside the graph)
                qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, cs);
                stamp(l, 12, grp);
                const QsaAttnPools pools = qsa_attn_pools(st);
                qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, cap_,
                                      s, attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n, cs);
                stamp(l, 13, grp);
                if (st.kv_q4 || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                              (int) (n * NH), (int) HD, cs);
                else
                for (int t = tb; t < te; ++t) {
                    if (native_qsa_enabled())
                        native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                              (int) NH, (int) HD, cs);
                    else
                        qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                }
                stamp(l, 14, grp);
                native_quantize_q8_1(attn32_ + tb * NH * HD, xq_, (int) (NH * HD), n, cs);
                mmvq_dense(wo->native_type, wo->native_data, xq_, bo_ + tb * N, (int) (NH * HD), (int) N, n);
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        stamp(l, 16, grp);
        if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: pre l=%lld A (mixer done)\n", (long long) l);
        gr_read_group(1, true, inj_, inj2_);
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (MAYA_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        if (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && NE == 512 && K == 10) {
            try {
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            const auto _mr0 = std::chrono::steady_clock::now();
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
            if (std::getenv("MAYA_MUSA_TRACE")) {
                const double _mrms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _mr0).count();
                std::fprintf(stderr, "maya dbg: rw moe_route l=%lld t=%d %.1f ms\n", (long long) l, t, _mrms);
            }
        }
        if (device_plan_)   // E-6: every routed expert resident: this group's plan without the host
            resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                          plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                          (uint32_t) ((l - (int64_t) seg_first_layer_) * G + grp + 1), cs);   // from the window's first layer, as the host counts
        if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: post l=%lld resident_plan ok\n", (long long) l);
        if (!no_doorbell_)   // (all resident: the device plan covers every group, nothing waits for the host)
            doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                             m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
        if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: post l=%lld doorbell ok\n", (long long) l);
        stamp(l, 17, grp);
        {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = xq_;
            // the bf16 copy of x is only read by the shared expert's scalar gate on the LEGACY path; with the
            // native BF16 gate (our configuration) it is dead, so skip the kernel (one launch and 80 KB a layer)
            if (!shared_expert_native_bf16()) {
                if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, cs);   // contiguous rows
                else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, cs);
            }
            try {
                if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: pre l=%lld B (router done)\n", (long long) l);
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                    sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, g.n_ff, cs,
                                    (prof_on_ && grp == 0 && prof_shared_ != nullptr) ? (prof_shared_ + (size_t) l * 8) : nullptr);
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
        }
        if (strata::kernels::cpu::expert_layout().native) {
            // shared_expert_multi above quantised this very `xm` (its gate/up input) into xq_ - the same q8_1 of
            // the same N values the routed experts want - so the window's rows are copied across instead of being
            // quantised a second time.  One launch a layer off the serial chain.
            (void) cudaMemcpyAsync(nat_xq_ + (size_t) tb * (N / 32) * 36, xq_,
                                   (size_t) n * (size_t) (N / 32) * 36, cudaMemcpyDeviceToDevice, cs);
        }
        else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        stamp(l, 18, grp);
        if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: pre l=%lld done\n", (long long) l);
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    auto post = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        // The window's first layer, not this segment's: lb_ sits at the segment's start while a continuation
        // segment is recorded, and the host numbers the layers over the whole window.
        const uint32_t ring = (uint32_t) ((l - (int64_t) seg_first_layer_) * G + grp + 1);
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        if (flags_dev_ != nullptr) record_u32x3(m_seq_, m_flagA_, m_flagB_, flags_dev_ + (size_t) l * 16 + 4, cs);   // (diagnostic) before the first wait
        if (device_plan_) {   // E-6: skipped when the device planned this group (all its experts resident)
            wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
            copy_i32_from_mapped_unless(pl, h_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
        } else {
            wait_flag_ge(m_flagA_, ring, cs);                  // the pool published this group's GPU plan
            copy_i32_from_mapped(pl, h_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
        }
        stamp(l, 19, grp);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn) -> bool {
            if (lay.native) {
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
                const auto& f = lay.fmt[(size_t) l];
                const NativeExpertLayout L = native_expert_layout(f.gu_type, f.u_type, f.d_type, f.n_embd, f.n_ff);
                return native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,   // glm-dsa B3.5: false, no std::exit
                                             nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, hit_out, cs);
            } else {
                moe_grouped_s2(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                               hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, hit_out, cs);
            }
            return true;   // glm-dsa B3.5: launched
        };
        if (!grouped(p_ptr, p_start, p_counts)) {   // (the PCIe call below has the same types: it cannot fail then)
            err = "verify layer " + std::to_string(l) + ": no device kernel for its expert types";
            return false;
        }
        stamp(l, 20, grp);
        if (device_plan_) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
        else wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
        if (sink_.pcie_mode == 2) {                            // stage it with a copy kernel, then point at staging
            const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
            uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
            fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
            rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs);
        }
        stamp(l, 21, grp);
        grouped(p_ptr2, p_start2, p_counts + 2);
        stamp(l, 22, grp);
        if (device_plan_) {   // no CPU share when the device planned the group: its rows are zeros
            wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
            copy_or_zero_from_mapped(parts_ + (size_t) tb * K * N, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                     skip_ + grp, ring, cs);
        } else {
            wait_flag_ge(m_flag_, ring, cs);               // the CPU's share is in the mapped rows
            stamp(l, 23, grp);
            if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                copy_rows_from_mapped(parts_ + (size_t) tb * K * N, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                      p_dst, p_counts + 1, cs);
            else
                copy_from_mapped(parts_ + (size_t) tb * K * N, h_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
        }
        moe_hit_add(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, cap, N, cs);
        if (dec_batch && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
            try {
                native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
            if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
        }
        stamp(l, 24, grp);
        if (l == g.n_layers - 1) {
            for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
            if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        return true;
    };

    if (seg_first)     // a continuation segment's first layer had its pre() recorded by the segment before
        for (int grp = 0; grp < G; ++grp)
            if (!pre(lb_, grp)) return false;
    const bool trace_l = std::getenv("MAYA_MUSA_TRACE") != nullptr;
    for (int64_t l = lb_; l <= seg_last_ && l < le_; ++l)
        for (int grp = 0; grp < G; ++grp) {
            const auto _t0 = std::chrono::steady_clock::now();
            if (!post(l, grp)) return false;
            const auto _t1 = std::chrono::steady_clock::now();
            if (l + 1 < le_ && !pre(l + 1, grp)) return false;
            if (trace_l) {
                const auto _t2 = std::chrono::steady_clock::now();
                std::fprintf(stderr, "maya dbg: layer %lld post %.1f ms pre %.1f ms\n", (long long) l,
                             std::chrono::duration<double, std::milli>(_t1 - _t0).count(),
                             std::chrono::duration<double, std::milli>(_t2 - _t1).count());
            }
        }
    if (seg_last_ + 1 < le_) return true;   // a middle segment ends here: the epilogue belongs to the last
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        for (int t = 0; t < T; ++t) {
            copy_from_mapped(hand_out_ + (size_t) t * HB, Rt(t), HC * N, cs);
            copy_from_mapped(hand_out_ + (size_t) t * HB + HC * N, bo_ + (size_t) t * N, N, cs);
            copy_from_mapped(hand_out_ + (size_t) t * HB + HC * N + N, inj2_ + (size_t) t * HC, HC, cs);
        }
        return true;
    }

    // ---- the head, T columns, and the argmax of each
    stamp(g.n_layers, 0, 0);
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        for (int rep = 0; rep < headmix_reps; ++rep)
        for (int t = 0; t < T; ++t) {
            BlockBuffers bb = ss.block;
            bb.R = Rt(t);
            bb.mixed = head_mixed_ + t * N;
            if (head_ != nullptr && head_->loaded()) {
                if (!lm_head_mix(wt, g, bb, cs, err)) return false;
            } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                return false;
            }
        }
        if (head_ != nullptr && head_->loaded()) {
            try {
                native_quantize_q8_1(head_mixed_, xq_, (int) N, T, cs);
                for (int rep = 0; rep < head_reps; ++rep)
                    native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
                if (std::getenv("MAYA_MTP_PROBE") != nullptr) {   // (diagnostic) the main head's input, for the
                    // draft layer's `sample_` to be compared against at the same position
                    float hm[4] = {0, 0, 0, 0};
                    if (cudaMemcpy(hm, head_mixed_, sizeof hm, cudaMemcpyDeviceToHost) == cudaSuccess)
                        std::fprintf(stderr, "head mixed: %.4f %.4f %.4f %.4f\n", hm[0], hm[1], hm[2], hm[3]);
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
    }
    stamp(g.n_layers, 1, 0);
    if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: record_window enqueued, err=%s\n", cudaGetErrorString(cudaGetLastError()));
    return true;
}

// The stamps hold clock64 cycles on MUSA (not the ns CUDA's %globaltimer gives): convert with the measured SM
// frequency.  MAYA_PROF_CYCLE_NS overrides (ns per cycle).
static double prof_ns_per_cycle() {
    static const double v = [] {
        const char* e = std::getenv("MAYA_PROF_CYCLE_NS");
        if (e != nullptr) return std::atof(e);
#if defined(STRATA_USE_MUSA)
        // MUSA's wall_clock64 is a ~21.9 MHz tick (45.72 ns a tick), measured: a 20M-iteration busy kernel is
        // 44.55M ticks against 2036.7 ms host wall, and the output head's 268,346 ticks against the cudaEvent
        // segment span's 12.26 ms; the 0.5612 ns/cycle of the AMD path made every stage read 81x too small.
        return 45.72;
#else
        return 0.5612;
#endif
    }();
    return v;
}
static const double g_prof_ns_per_cycle = prof_ns_per_cycle();

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "hc-read1+router", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up", "  hc1 norm", "  hc1 down"};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] * g_prof_ns_per_cycle / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total * g_prof_ns_per_cycle / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    if (prof_shared_ != nullptr) {   // the shared expert block, per layer (ms): the steps inside s17..s18
        static const char* sn[8] = {"quant", "gate", "up", "swiglu", "down", "gate_dot", "scale", "tail"};
        for (int k = 0; k < 2; ++k) {
            double sum = 0;
            for (int i = 0; i < 8; ++i) sum += prof_sh_sum_[k][i];
            if (sum <= 0) continue;
            out += k == 0 ? " | shared GDN (ms/layer):" : " | shared QSA (ms/layer):";
            for (int i = 0; i < 8; ++i) {
                std::snprintf(b, sizeof b, " %s %.3f", sn[i], prof_sh_sum_[k][i] * g_prof_ns_per_cycle / 1e6 / (double) prof_windows_);
                out += b;
            }
            std::snprintf(b, sizeof b, " = %.3f", sum * g_prof_ns_per_cycle / 1e6 / (double) prof_windows_);
            out += b;
        }
        for (auto& r : prof_sh_sum_) for (double& d : r) d = 0;
    }
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

bool Verifier::capture_one(int T, int slot, std::string& err) {
#if defined(STRATA_USE_MUSA)
    // A MUSA stream that captured a graph wants its status queried before it captures again: without this
    // the next BeginCapture "succeeds" and nothing the window records reaches the graph.
    (void) cudaGetLastError();
    (void) cudaStreamQuery(cs_);
#endif
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    const bool ok = record_window(T, cs_, rerr);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
#if !defined(STRATA_USE_HIP)   // a CUDA/MUSA debug listing (node types, kernel names)
    if (std::getenv("MAYA_VERIFY_NODES") != nullptr) {   // what the window graph holds
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            cudaGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams kp{};
                if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
                    const char* fn = nullptr;
                    // cudaFuncGetName arrived in CUDA 12.3; 12.0/12.2 still list the node type.
#if CUDART_VERSION >= 12030
                    if (cudaFuncGetName(&fn, kp.func) == cudaSuccess && fn) name = fn;
#else
                    (void) fn;
#endif
                }
            } else if (ty == cudaGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == cudaGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "maya verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 40; ++i) std::fprintf(stderr, " %d x %.60s;", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n");
    }
#endif
    musaGraphExec_t* const slot_ptr = slot < 0 ? (musaGraphExec_t*) &exec_[T] : (musaGraphExec_t*) &seg_exec_[T][slot];
    (void) cudaGetLastError();   // (an earlier call's stale error would be reported as this one's refusal)
    musaGraphInstantiateParams ip{};
    ip.result_out = musaGraphInstantiateSuccess;
    const cudaError_t ie = (cudaError_t) musaGraphInstantiateWithParams(slot_ptr, (musaGraph_t) graph, &ip);
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess && std::getenv("STRATA_MUSA_NO_VERIFY_GRAPH") != nullptr) {
        nograph_ = true;   // (diagnostic: replay the window without a graph)
        return true;
    }
    if (ie != cudaSuccess) {
        err = std::string("verify: instantiate: ") + cudaGetErrorString(ie);
        return false;
    }
    // MUSA answers "operation not supported" for cudaGraphUpload; the launch uploads the graph itself.
    const cudaError_t us = cudaStreamSynchronize(cs_);
    if (slot < 0)
        std::fprintf(stderr, "maya verify: captured the %d-token window (sync %s)\n", T, cudaGetErrorString(us));
    return true;
}

bool Verifier::capture(int T, std::string& err) {
    if (nograph_) return true;   // (MUSA: run() replays the recorded window)
    if (exec_[T] != nullptr || seg_n_[T] > 0) return true;
    if (seg_layers_ <= 0 || le_ - lb_ <= seg_layers_) {
        seg_last_ = le_ - 1;
        seg_first_layer_ = (int) lb_;
        return capture_one(T, -1, err);
    }
    seg_n_[T] = 0;
    seg_first_layer_ = (int) lb_;
    for (int64_t a = lb_; a < le_; a += seg_layers_) {
        const int64_t b = std::min<int64_t>(le_, a + seg_layers_) - 1;    // this segment's last layer
        if (seg_n_[T] >= kMaxSegs) { lb_ = seg_first_layer_; err = "verify: too many window segments"; return false; }
        seg_last_ = (int) b;
        seg_last_of_[T][seg_n_[T]] = (int) b;
        if (!capture_one(T, seg_n_[T], err)) { lb_ = seg_first_layer_; return false; }
        ++seg_n_[T];
        lb_ = b + 1;                 // the next segment starts after this one's last layer
    }
    lb_ = seg_first_layer_;
    seg_last_ = le_ - 1;
    dump_layer3_kv(*ss_, "after_capture");
    return true;
}

bool Verifier::record_commit(std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    // (the caller owns the capture: capture_commit() began it, or the no-graph replay has none.  A capture
    //  begun inside a capture is refused by MUSA.)
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = ss.gdn_state + (size_t) gdn_index * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                const float* qkv = qkv_L_ + (size_t) gdn_index * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C, (int) C, gate_L_ + (size_t) gdn_index * MT * HV,
                                    beta_L_ + (size_t) gdn_index * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_);
                ++gdn_index;
            } else {
                const QsaState& st = ss.qsa_states[qsa_index];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * TS, TS, cs_);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                for (int64_t t = 0; t < MT; ++t)
                    native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + t) * ID, commit_ + 2 + t, 0,
                                              (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                              (float) qsa_freq_base(), cs_);
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    return ok;
}

bool Verifier::capture_commit(std::string& err) {
    if (nograph_) return true;   // (MUSA: commit() replays record_commit instead of a graph)
    if (commit_exec_ != nullptr) return true;
    (void) cudaGetLastError();   // (the window's capture may have left an error set; report this call's own)
#if defined(STRATA_USE_MUSA)
    (void) cudaStreamQuery(cs_);
#endif
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    if (!record_commit(err)) {
        cudaGraph_t g2 = nullptr;
        cudaStreamEndCapture(cs_, &g2);
        if (g2) cudaGraphDestroy(g2);
        return false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (ce != cudaSuccess) { err = std::string("verify: end commit capture: ") + cudaGetErrorString(ce); return false; }
    if (cudaGraphInstantiate(&commit_exec_, graph, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        commit_exec_ = nullptr;
        nograph_ = true;   // no graphs on this device: commit() replays the sequence
        return true;
    }
    cudaGraphDestroy(graph);
    return true;
}

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    using namespace strata::kernels;
    struct WbTotal {
        double* acc;
        Clock::time_point t0;
        ~WbTotal() { if (g_wb_on && acc != nullptr) *acc += std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
    } wb_total_guard{g_wb_on ? &wb_total : nullptr, Clock::now()};
    const OnDevice on_device(device_);
    cuda_error_probe("Verifier::run entry");
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[0].max_cells) { err = "verify: the window runs past the context"; return false; }
    // (v1.1.32) Windows' HIP runtime submits queued GPU work only at a host wait (#133's lesson): a window that does
    // not continue the last committed one - the first after a prompt was read, a conversation taken back - waits for
    // the device first, so it reads what the prompt path and the expert-cache refills wrote.  MAYA_QWEN_SYNC: 0 off,
    // 1 that (the default on Windows + HIP), 2 before every window (a diagnosis arm)
    static const int sync_mode = [] {
        if (const char* v = std::getenv("MAYA_QWEN_SYNC")) return std::atoi(v);
#if defined(_WIN32) && (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
        return 1;
#else
        return 0;
#endif
    }();
    if (sync_mode >= 2 || (sync_mode == 1 && pos0 != next_pos_)) {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) { err = std::string("verify: device sync: ") + cudaGetErrorString(se); return false; }
    }
    const Clock::time_point wb_cap0 = Clock::now();
    if (!capture(T, err) || !capture_commit(err)) return false;
    if (g_wb_on) wb_pre += ms_since(wb_cap0);
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    const Clock::time_point wb_st0 = Clock::now();
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) (pos0 + t);
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) (pos0 + t);
    }
    if (g_wb_on) wb_stage += ms_since(wb_st0);
    if (ss.ple.ready() && ple_stage()) {
        uint32_t rows[kVerifyMaxT * PLE_N_HEADS];
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        const Clock::time_point wb_pl0 = Clock::now();
        if (!ss.ple.table->gather_batch(rows, (size_t) T, h_ple_, err)) return false;
        if (g_wb_on) wb_ple += ms_since(wb_pl0);
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    ms_host += ms_since(t0);
    VDBG("staged; launching\n");
    std::string rerr;
    int seg_next = 0;   // the next segment to launch
    if (nograph_) {
        seg_last_ = (int) le_ - 1;   // (the replay is one pass over the whole window)
        seg_first_layer_ = (int) lb_;
        if (!record_window(T, cs_, rerr)) { err = rerr; return false; }
    }
    // The segments are launched one after another from the host loop below, when it has served a segment's
    // last layer: by then nothing in that segment waits on the host any more, and the next segment's first
    // layers are about to.  Launching them all here is what deadlocks - the launch queue fills, and the host
    // blocks before it can serve the first wait the queued kernels are stuck on.
    static double g_launch_ms = 0, g_launch_max = 0, g_wall = 0;   // (diagnostic) cudaGraphLaunch's host time
    static int g_launch_n = 0, g_win = 0;
    // (diagnostic) one event after each segment launch, created per DEVICE: an event belongs to the context it was
    // created in, so a split's stages cannot share them.
    static const bool g_ev_on = std::getenv("MAYA_LAUNCH_TIMING") != nullptr;
    static cudaEvent_t g_ev_dev[8][kMaxSegs + 1] = {};
    static bool g_ev_ok = false;
    if (g_ev_on && !g_ev_ok) {
        g_ev_ok = true;
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev < 0 || dev >= 8) g_ev_ok = false;
        else if (g_ev_dev[dev][0] == nullptr)
            for (auto& e : g_ev_dev[dev]) if (cudaEventCreate(&e) != cudaSuccess) { g_ev_ok = false; break; }
    }
    int g_dev = 0;
    cudaGetDevice(&g_dev);
    cudaEvent_t* const g_ev = (g_ev_ok && g_dev >= 0 && g_dev < 8) ? g_ev_dev[g_dev] : nullptr;
    const double _win_ms0 = ms_since(t0);
    auto _lt = Clock::now();
    cudaError_t le = cudaSuccess;
    if (wb_ev_on_) (void) cudaEventRecord(wb_ev_[0], cs_);
    if (!nograph_) {
        if (seg_n_[T] == 0) {
            le = cudaGraphLaunch(exec_[T], cs_);
        } else {
            le = cudaGraphLaunch(seg_exec_[T][0], cs_);
            seg_next = 1;
        }
    }
    if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    if (!nograph_) {
        const double _m = ms_since(_lt); g_launch_ms += _m; if (_m > g_launch_max) g_launch_max = _m; ++g_launch_n;
        if (g_ev != nullptr) cudaEventRecord(g_ev[0], cs_);
        if (g_wb_on) { wb_launch0 += _m; ++wb_launch_n; }
        if (wb_ev_on_ && seg_n_[T] >= 1 && seg_n_[T] < 65) (void) cudaEventRecord(wb_ev_[1], cs_);
    }
    (void) cudaStreamQuery(cs_);
    VDBG("launched\n");
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const Clock::time_point wb_loop0 = Clock::now();
    if (no_doorbell_) {   // nothing in the window waits on the host: launch the segments, wait once
        while (seg_next < seg_n_[T]) {
            const Clock::time_point wb_l0 = Clock::now();
            le = cudaGraphLaunch(seg_exec_[T][seg_next], cs_);
            if (le != cudaSuccess) { err = "verify: segment launch: " + std::string(cudaGetErrorString(le)); return false; }
            if (g_wb_on) { wb_launch += ms_since(wb_l0); ++wb_launch_n; }
            if (wb_ev_on_ && seg_next < 65) (void) cudaEventRecord(wb_ev_[1 + seg_next], cs_);
            ++seg_next;
        }
        const cudaError_t se0 = cudaStreamSynchronize(cs_);
        if (se0 != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se0); return false; }
        cur_layer_ = (int) (le_ - lb_);
    } else
    for (int64_t k = 0; k < (le_ - lb_) * G; ++k) {
        const int64_t l = lb_ + k / G;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify window: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            strata_cpu_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            static const std::chrono::microseconds wb_query_us(
                (long long) (std::getenv("MAYA_VERIFY_QUERY_MS") ? std::atoll(std::getenv("MAYA_VERIFY_QUERY_MS")) * 1000 : 2000));
            if (now - last_flush > wb_query_us) {
                last_flush = now;
                const Clock::time_point wb_q0 = Clock::now();
                const cudaError_t q = cudaStreamQuery(cs_);
                if (g_wb_on) { wb_query += ms_since(wb_q0); ++wb_query_n; }
                if (q != cudaErrorNotReady && *seq < want) {
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) { err = "verify: timed out at layer " + std::to_string(l); return false; }
        }
        const Clock::time_point b = Clock::now();
        if (std::getenv("MAYA_MUSA_TRACE"))
            std::fprintf(stderr, "maya dbg: wait l=%lld %.1f ms\n", (long long) l,
                         std::chrono::duration<double, std::milli>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        cur_layer_ = want - 1;
        if (std::getenv("MAYA_PROBE_HOSTIDS") != nullptr) {   // (diagnostic) the host's view of this doorbell
            if (g_host_probe.empty()) g_host_probe.assign((size_t) g.n_layers * 16, 0.0f);
            float* hp = &g_host_probe[(size_t) l * 16];
            const int tb0 = gtb[grp];
            for (int e = 0; e < (int) ss.k && e < 10; ++e) { const int32_t v = h_ids_[(size_t) tb0 * ss.k + e]; std::memcpy(hp + e, &v, 4); }
            for (int e = 0; e < 4; ++e) hp[10 + e] = h_x_[(size_t) tb0 * g.n_embd + e];
            hp[14] = (float) (int32_t) *seq;   // how far the GPU is when the host starts serving this layer
            if (g_flag_probe.empty()) g_flag_probe.assign((size_t) g.n_layers * 4, 0u);
            g_flag_probe[(size_t) l * 4] = *seq; g_flag_probe[(size_t) l * 4 + 1] = *(volatile uint32_t*) h_flagA_;
            g_flag_probe[(size_t) l * 4 + 2] = *(volatile uint32_t*) h_flagB_; g_flag_probe[(size_t) l * 4 + 3] = *(volatile uint32_t*) flag;
        }
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        VDBG("layer %lld served\n", (long long) l);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        *flag = want;
        const double wb_d_wait = std::chrono::duration<double, std::milli>(b - a).count();
        const double wb_d_pool = ms_since(b);
        ms_wait += wb_d_wait;
        ms_pool += wb_d_pool;
        if (g_wb_on && l >= 0 && l < 64) {
            wb_wait_l[l] += wb_d_wait; wb_pool_l[l] += wb_d_pool; ++wb_l_n[l];
        }
        if (seg_next < seg_n_[T] && grp == G - 1 && l == seg_last_of_[T][seg_next - 1]) {
            // this layer ends segment seg_next - 1 and its flag is up: the next one can go in
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _lt = Clock::now();
            le = cudaGraphLaunch(seg_exec_[T][seg_next], cs_);
            if (le != cudaSuccess) {
                err = std::string("verify: segment launch: ") + cudaGetErrorString(le);
                return false;
            }
            { const double _m = ms_since(_lt); g_launch_ms += _m; if (_m > g_launch_max) g_launch_max = _m; ++g_launch_n;
              if (g_wb_on) { wb_launch += _m; ++wb_launch_n; } }
            if (g_ev != nullptr && seg_next < kMaxSegs) cudaEventRecord(g_ev[seg_next], cs_);
            if (wb_ev_on_ && seg_next < 65) (void) cudaEventRecord(wb_ev_[1 + seg_next], cs_);
            ++seg_next;
        }
    }
    if (g_wb_on) wb_loop += ms_since(wb_loop0);
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    const Clock::time_point wb_sy0 = Clock::now();
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (g_wb_on) wb_sync += ms_since(wb_sy0);
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
        }
    }
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    (void) cudaGetLastError();   // (drop a stale error so the first check reports the call that really failed)
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    const int G = (split_ && T >= 2) ? 2 : 1;
    static const bool dec_batch = [] { const char* v = std::getenv("MAYA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // (diagnostic) repeat-ablation probes: each pass is re-issued with the same inputs and the same output
    // buffer, so the token stream stays identical and the extra time prices exactly that pass.
    static const int head_reps = [] { const char* v = std::getenv("MAYA_HEAD_REPS"); return v && std::atoi(v) > 1 ? std::atoi(v) : 1; }();
    static const int headmix_reps = [] { const char* v = std::getenv("MAYA_HEADMIX_REPS"); return v && std::atoi(v) > 1 ? std::atoi(v) : 1; }();
    static const int dense_reps = [] { const char* v = std::getenv("MAYA_DENSE_REPS"); return v && std::atoi(v) > 1 ? std::atoi(v) : 1; }();
    static const int hc_reps = [] { const char* v = std::getenv("MAYA_HC_REPS"); return v && std::atoi(v) > 1 ? std::atoi(v) : 1; }();
    auto mmvq_dense = [&](int ty, const void* w, const void* x, float* y, int ni, int no, int nc) {
        for (int rep = 0; rep < dense_reps; ++rep) native_mmvq(ty, w, x, y, ni, no, nc, cs);
    };
    auto stamp = [&](int64_t l, int i, int grp) {
        if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs);
        if (rs_snap_ != nullptr && l < 11 && grp == 0 && i < kStampSlots) {   // (diagnostic) layers 0..6 at every stamp
            float* dst = rs_snap_ + ((size_t) (g.n_layers + (int) l * kStampSlots + i)) * kRsSnapFloats;
            cudaMemcpyAsync(dst, w_, 16, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + 4, shared_, 16, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + 8, mixed_, 16, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + 12, logits_, 16, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + 16, hit_out_, 16, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + 20, parts_, 16, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + 24, bo_, 16, cudaMemcpyDeviceToHost, cs);
            if (l == 0 && i == 6) {   // what the GDN was given and produced (layer 0: its state index is 0)
                cudaMemcpyAsync(dst + 28, y_, 16, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 32, z_, 16, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 36, gate_L_, 16, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 40, beta_L_, 16, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 44, h_L_, 16, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 48, qkv_L_, 16, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 52, mixed_, 16, cudaMemcpyDeviceToHost, cs);
            }
            if (flags_dev_ != nullptr) {   // (diagnostic) the doorbell counter at three points of the layer
                if (i == 1) record_u32x3(m_seq_, m_seq_, m_seq_, flags_dev_ + (size_t) l * 16 + 11, cs);
                if (i == 18) record_u32x3(m_seq_, m_seq_, m_seq_, flags_dev_ + (size_t) l * 16 + 3, cs);
                if (i == 22) record_u32x3(m_flagA_, m_flagB_, m_flag_, flags_dev_ + (size_t) l * 16 + 8, cs);
                if (i == 24) record_u32x3(m_seq_, m_seq_, m_seq_, flags_dev_ + (size_t) l * 16 + 7, cs);
            }
            if (i == 19 && flags_dev_ != nullptr) record_u32x3(m_flagA_, m_flagB_, m_flag_, flags_dev_ + (size_t) l * 16, cs);   // (diagnostic) did the wait wait?
            if (i == 17 || i == 18) cudaMemcpyAsync(dst + 40, ids_, (size_t) K * 4, cudaMemcpyDeviceToHost, cs);   // (diagnostic) the ids at the doorbell
            if (i == 22) {   // (diagnostic) the plan this layer's post() used, and the skip flag
                cudaMemcpyAsync(dst + 300, plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), 96, cudaMemcpyDeviceToHost, cs);
                if (skip_ != nullptr) cudaMemcpyAsync(dst + 324, skip_ + grp, 4, cudaMemcpyDeviceToHost, cs);
            }
            if (i == 24) {   // after the combine: every slot's expert id, weight, output; the block output and the shared expert's, whole
                cudaMemcpyAsync(dst + 28, w_, 40, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 38, ids_, 40, cudaMemcpyDeviceToHost, cs);
                for (int e = 0; e < (int) K; ++e) cudaMemcpyAsync(dst + 48 + e, parts_ + (size_t) e * N, 4, cudaMemcpyDeviceToHost, cs);
                for (int e = 0; e < (int) K; ++e) cudaMemcpyAsync(dst + 58 + e, hit_out_ + (size_t) e * N, 4, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 96, bo_, (size_t) N * 4, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst + 96 + N, shared_, (size_t) N * 4, cudaMemcpyDeviceToHost, cs);
            }
        }
            if (qsa_snap_ != nullptr && l == 3 && grp == 0) {   // (the first window is one token: tb = 0)   // (diagnostic) layer 3's attention internals
                float* q = qsa_snap_;
                auto cp = [&](const float* src, int64_t n, int64_t off) { cudaMemcpyAsync(q + off, src, (size_t) n * 4, cudaMemcpyDeviceToHost, cs); };
                const int64_t NKVd = NKV, NHd = NH, HDd = HD, IQd = IQ, IDd = ID, Nd = N;
                if (i == 8) { cp(kcur_, NKVd * HDd, 0); cp(vcur_, NKVd * HDd, 512); }
                if (i == 10) { cp(qidx_, IQd * IDd, 1024); cp(qcur_, NHd * HDd, 1536); }
                if (i == 13) cp(attn_, NHd * HDd, 7680);
                if (i == 14) cp(attn32_, NHd * HDd, 13824);
                if (i == 16) cp(bo_, Nd, 19968);
            }
    };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    groups_[T] = G;
    if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: record_window enter T=%d\n", T);

    // ---- the window's inputs, from mapped staging.  The window's FIRST graph alone records these and the
    // embeddings below: a later segment starts at a layer whose residual already holds the previous
    // segment's result, and broadcasting the embedding over it would discard that.
    const bool seg_first = seg_layers_ <= 0 || lb_ == seg_first_layer_;
    // (pure index arithmetic the layers and the epilogue use, defined for every segment)
    const int64_t HB = Verifier::handoff_floats(g);
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);
    if (seg_first) {
    // ---- the window's inputs, from mapped staging
    copy_i32_from_mapped(tok_, h_tok_, T, cs);
    copy_i32_from_mapped(step_, h_step_, (int64_t) T * kStepCount, cs);
    if (std::getenv("MAYA_MUSA_TRACE")) {
        std::fprintf(stderr, "maya dbg: window copies enqueued, err=%s seq=%u\n",
                     cudaGetErrorString(cudaGetLastError()), *(volatile uint32_t*) h_seq_);
    }
    copy_i32_from_mapped(pos_, h_pos_, (int64_t) MT * (NH + NKV + IQ), cs);
    if (ple_on) copy_from_mapped(ple_, h_ple_, (int64_t) T * N, cs);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = Verifier::handoff_floats(g);
    if (lb_ > 0) {
        for (int t = 0; t < T; ++t) {
            copy_from_mapped(Rt(t), hand_in_ + (size_t) t * HB, HC * N, cs);
            copy_from_mapped(bo_ + (size_t) t * N, hand_in_ + (size_t) t * HB + HC * N, N, cs);
            copy_from_mapped(inj2_ + (size_t) t * HC, hand_in_ + (size_t) t * HB + HC * N + N, HC, cs);
        }
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
        ne->gather_dev(tok_, T, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }

    if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: rw emb done\n");

    }   // (end of the first segment's prologue)

    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx((size_t) g.n_layers, -1), qsa_idx((size_t) g.n_layers, -1);
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
            else gdn_idx[(size_t) l] = gi++;
        }
    }

    // ---------------------------------------------------------------- pre(l, group): up to the ring
    auto pre = [&](int64_t l, int grp) -> bool {
        if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: pre l=%lld enter\n", (long long) l);
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        stamp(l, 0, grp);
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        bool pending = l > 0 && !cvec().covers(l - 1);
        if (l == 1 && ple_on) {
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes());
            for (int t = tb; t < te; ++t) {
                gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                try {
                    ple_block(ple_ + t * N, Rt(t), ss.ple.hist, ss.ple.w, po, ss.ple.scratch, cs);
                    ple_history_advance(ss.ple.hist, normalized, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                copy_from_mapped(hist_snap_ + (size_t) t * HS, ss.ple.hist, HS, cs);
            }
            pending = false;
        }
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                a.partial = gr_partial_;
            }
            static const bool hc_split = [] { const char* v = std::getenv("MAYA_HC_SPLIT"); return v == nullptr || v[0] != '0'; }();
            if (!hc_split)
                for (int t = 0; t < n; ++t) fa[t].partial = nullptr;
            // MAYA_HC_REPS: `apply` writes R in place, so the R the read saw is saved aside and restored before
            // every extra pass; after the last pass R holds the value one pass would leave, as if never repeated.
            if (hc_reps > 1 && state_save_ != nullptr) {
                const size_t rfloats = (size_t) n * (size_t) (HC * N);
                (void) cudaMemcpyAsync(state_save_, Rt(tb), rfloats * 4, cudaMemcpyDeviceToDevice, cs);
                for (int rep = 0; rep < hc_reps; ++rep) {
                    if (rep > 0) (void) cudaMemcpyAsync(Rt(tb), state_save_, rfloats * 4, cudaMemcpyDeviceToDevice, cs);
                    fused_gr_read_multi(fa, n, xn_ + (size_t) tb * HC * N, cs,
                                        (prof_on_ && grp == 0 && rep == 0) ? prof_ : nullptr,
                                        (int) (l * kProfPer + (half == 0 ? 27 : 30)));
                }
            } else
            fused_gr_read_multi(fa, n, xn_ + (size_t) tb * HC * N, cs, (prof_on_ && grp == 0) ? prof_ : nullptr,
                                (int) (l * kProfPer + (half == 0 ? 27 : 30)));
        };
        gr_read_group(0, pending, inj2_, inj_);
        stamp(l, 1, grp);
        if (rs_snap_ != nullptr && grp == 0) {   // (diagnostic: MAYA_PROBE_RS=1) what layer l's GR read saw
            float* dst = rs_snap_ + (size_t) l * kRsSnapFloats;
            cudaMemcpyAsync(dst, rs_, (size_t) HC * 4, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(dst + HC, Rt(0), (size_t) N * 4, cudaMemcpyDeviceToHost, cs);
        }
        float* xm = mixed_ + tb * N;
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                const int64_t gi = gdn_idx[(size_t) l];
                float* state = ss.gdn_state + (size_t) gi * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_ + (size_t) gi * MT * C;
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
                native_quantize_q8_1(xm, xq_, (int) N, n, cs);
                mmvq_dense(wqkv->native_type, wqkv->native_data, xq_, qkv + (size_t) tb * C, (int) N, (int) C, n);
                stamp(l, 2, grp);
                stamp(l, 3, grp);
                mmvq_dense(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n);
                stamp(l, 5, grp);
                if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: pre l=%lld C (mixer enter)\n", (long long) l);
                // the recurrence from the untouched state over tokens [0, te); outputs only for this group's
                if (rs_snap_ != nullptr && l == 0 && grp == 0)   // (diagnostic) the GDN output norm's weights, by a graph copy
                    cudaMemcpyAsync(rs_snap_ + ((size_t) (g.n_layers + 6)) * kRsSnapFloats + 56, wnm->data, 16, cudaMemcpyDefault, cs);
                // (probe) price the mixer: the state slice is saved aside and restored before each extra pass, so
                // the output stays what one pass makes.  The buffer is carved with the window's others - a
                // cudaMalloc cannot be captured.
                static const int mix_reps = [] { const char* v = std::getenv("MAYA_MIX_REPS"); return v ? std::atoi(v) : 1; }();
                if (mix_reps > 1 && state_save_ != nullptr) {
                    const size_t sbytes = (size_t) gdn_floats * 4;
                    (void) cudaMemcpyAsync(state_save_, state, sbytes, cudaMemcpyDeviceToDevice, cs);
                    for (int rep = 0; rep < mix_reps; ++rep) {
                        if (rep > 0) (void) cudaMemcpyAsync(state, state_save_, sbytes, cudaMemcpyDeviceToDevice, cs);
                                        gdn_mixer_fused(state, conv, qkv, (const float*) wc->data, xm, (const uint16_t*) wa->data,
                                (const uint16_t*) wb->data, (const float*) wdt->data, (const float*) wsa->data, z_,
                                (const float*) wnm->data, hb, gate, beta, EPS, (int) C, y_, (int) HK, (int) HV, te, tb,
                                tb, xq_ + (size_t) tb * (ZV / 32), (int) N, cs);
                    }
                } else
                                gdn_mixer_fused(state, conv, qkv, (const float*) wc->data, xm, (const uint16_t*) wa->data,
                                (const uint16_t*) wb->data, (const float*) wdt->data, (const float*) wsa->data, z_,
                                (const float*) wnm->data, hb, gate, beta, EPS, (int) C, y_, (int) HK, (int) HV, te, tb,
                                tb, xq_ + (size_t) tb * (ZV / 32), (int) N, cs);
                stamp(l, 6, grp);
                mmvq_dense(wout->native_type, wout->native_data, xq_, bo_ + tb * N, (int) ZV, (int) N, n);
            } else {
                // ======================= QSA =======================
                const int64_t qi = qsa_idx[(size_t) l];
                const QsaState& st = ss.qsa_states[qi];
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, cs);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, cs);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, (float) qsa_freq_base(), pos, cs);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (MAYA_DEC_BATCH=0: token by token)
                const bool qb = dec_batch && n > 1 && native_qsa_enabled() && native_rope_enabled() && !st.kv_q4;
                native_quantize_q8_1(xm, xq_, (int) N, n, cs);
                if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, cs);
                else for (int t = tb; t < te; ++t)
                    bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, cs);
                stamp(l, 7, grp);
                mmvq_dense(wk->native_type, wk->native_data, xq_, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD), n);
                mmvq_dense(wv->native_type, wv->native_data, xq_, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD), n);
                if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_q4) {   // Q4_0 KV (kv_q4.hpp): K and V rotated before they are stored
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
                if (grp == 0) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, cs);
                for (int t = tb; t < te; ++t) {
                    const int32_t* step_t = step_ + t * kStepCount;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, kcur_ + t * NKV * HD, s, cs, nullptr);
                        kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                    else
                        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kcur_ + t * NKV * HD,
                                       vcur_ + t * NKV * HD, s, cs, &st.host);
                }
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                for (int t = tb; t < te; ++t)
                    native_qsa_indexer_append(idx_raw + t * ID, step_ + t * kStepCount + kStepPos, 0,
                                              (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                              (float) qsa_freq_base(), cs);
                stamp(l, 9, grp);
                mmvq_dense(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD), n);
                if (qb) {
                    if (!strata::kernels::memcpy2d_rows(qcur_ + tb * NH * HD, (size_t) HD * 4, qfull_ + tb * NH * 2 * HD, (size_t) HD * 2 * 4,
                                          (size_t) HD * 4, (size_t) (n * NH), cs)) {
                        err = "verify: the q/gate split failed";
                        return false;
                    }
                    norm_rope(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH);
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                              N, IQ * ID, n, cs);
                    norm_rope(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ);
                } else {
                for (int t = tb; t < te; ++t) {
                    float* qc = qcur_ + t * NH * HD;
                    if (!strata::kernels::memcpy2d_rows(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                                          (size_t) HD * 4, (size_t) NH, cs)) {
                        err = "verify: the q/gate split failed";
                        return false;
                    }
                    norm_rope(qc, wqn, (int) NH, (int) HD, pos_ + t * NH);
                    if (st.kv_q4) fwht256_inplace_cuda(qc, NH, cs);   // <Hq, Hk> = <q, k>
                }
                for (int t = tb; t < te; ++t) {
                    float* qx = qidx_ + t * IQ * ID;
                    bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), cs);
                    norm_rope(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH);
                }
                }
                stamp(l, 10, grp);
                qsa_block_scores(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n, max_blocks_,
                                 s, scores_ + (size_t) tb * max_blocks_, cs);
                qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_, s,
                               sel_ + (size_t) tb * cap_, cs);
                stamp(l, 11, grp);
                // KV streaming: the n selections' blocks resident (device-side, inside the graph)
                qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, cs);
                stamp(l, 12, grp);
                const QsaAttnPools pools = qsa_attn_pools(st);
                qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, cap_,
                                      s, attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n, cs);
                stamp(l, 13, grp);
                if (st.kv_q4 || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                              (int) (n * NH), (int) HD, cs);
                else
                for (int t = tb; t < te; ++t) {
                    if (native_qsa_enabled())
                        native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                              (int) NH, (int) HD, cs);
                    else
                        qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                }
                stamp(l, 14, grp);
                native_quantize_q8_1(attn32_ + tb * NH * HD, xq_, (int) (NH * HD), n, cs);
                mmvq_dense(wo->native_type, wo->native_data, xq_, bo_ + tb * N, (int) (NH * HD), (int) N, n);
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        stamp(l, 16, grp);
        if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: pre l=%lld A (mixer done)\n", (long long) l);
        gr_read_group(1, true, inj_, inj2_);
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (MAYA_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        if (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && NE == 512 && K == 10) {
            try {
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            const auto _mr0 = std::chrono::steady_clock::now();
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
            if (std::getenv("MAYA_MUSA_TRACE")) {
                const double _mrms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _mr0).count();
                std::fprintf(stderr, "maya dbg: rw moe_route l=%lld t=%d %.1f ms\n", (long long) l, t, _mrms);
            }
        }
        if (device_plan_)   // E-6: every routed expert resident: this group's plan without the host
            resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                          plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                          (uint32_t) ((l - (int64_t) seg_first_layer_) * G + grp + 1), cs);   // from the window's first layer, as the host counts
        if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: post l=%lld resident_plan ok\n", (long long) l);
        if (!no_doorbell_)   // (all resident: the device plan covers every group, nothing waits for the host)
            doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                             m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
        if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: post l=%lld doorbell ok\n", (long long) l);
        stamp(l, 17, grp);
        {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = xq_;
            // the bf16 copy of x is only read by the shared expert's scalar gate on the LEGACY path; with the
            // native BF16 gate (our configuration) it is dead, so skip the kernel (one launch and 80 KB a layer)
            if (!shared_expert_native_bf16()) {
                if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, cs);   // contiguous rows
                else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, cs);
            }
            try {
                if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: pre l=%lld B (router done)\n", (long long) l);
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                    sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, g.n_ff, cs,
                                    (prof_on_ && grp == 0 && prof_shared_ != nullptr) ? (prof_shared_ + (size_t) l * 8) : nullptr);
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
        }
        if (strata::kernels::cpu::expert_layout().native) {
            // shared_expert_multi above quantised this very `xm` (its gate/up input) into xq_ - the same q8_1 of
            // the same N values the routed experts want - so the window's rows are copied across instead of being
            // quantised a second time.  One launch a layer off the serial chain.
            (void) cudaMemcpyAsync(nat_xq_ + (size_t) tb * (N / 32) * 36, xq_,
                                   (size_t) n * (size_t) (N / 32) * 36, cudaMemcpyDeviceToDevice, cs);
        }
        else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        stamp(l, 18, grp);
        if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: pre l=%lld done\n", (long long) l);
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    auto post = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        // The window's first layer, not this segment's: lb_ sits at the segment's start while a continuation
        // segment is recorded, and the host numbers the layers over the whole window.
        const uint32_t ring = (uint32_t) ((l - (int64_t) seg_first_layer_) * G + grp + 1);
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        if (flags_dev_ != nullptr) record_u32x3(m_seq_, m_flagA_, m_flagB_, flags_dev_ + (size_t) l * 16 + 4, cs);   // (diagnostic) before the first wait
        if (device_plan_) {   // E-6: skipped when the device planned this group (all its experts resident)
            wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
            copy_i32_from_mapped_unless(pl, h_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
        } else {
            wait_flag_ge(m_flagA_, ring, cs);                  // the pool published this group's GPU plan
            copy_i32_from_mapped(pl, h_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
        }
        stamp(l, 19, grp);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn) -> bool {
            if (lay.native) {
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
                const auto& f = lay.fmt[(size_t) l];
                const NativeExpertLayout L = native_expert_layout(f.gu_type, f.u_type, f.d_type, f.n_embd, f.n_ff);
                return native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,   // glm-dsa B3.5: false, no std::exit
                                             nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, hit_out, cs);
            } else {
                moe_grouped_s2(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                               hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, hit_out, cs);
            }
            return true;   // glm-dsa B3.5: launched
        };
        if (!grouped(p_ptr, p_start, p_counts)) {   // (the PCIe call below has the same types: it cannot fail then)
            err = "verify layer " + std::to_string(l) + ": no device kernel for its expert types";
            return false;
        }
        stamp(l, 20, grp);
        if (device_plan_) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
        else wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
        if (sink_.pcie_mode == 2) {                            // stage it with a copy kernel, then point at staging
            const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
            uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
            fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
            rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs);
        }
        stamp(l, 21, grp);
        grouped(p_ptr2, p_start2, p_counts + 2);
        stamp(l, 22, grp);
        if (device_plan_) {   // no CPU share when the device planned the group: its rows are zeros
            wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
            copy_or_zero_from_mapped(parts_ + (size_t) tb * K * N, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                     skip_ + grp, ring, cs);
        } else {
            wait_flag_ge(m_flag_, ring, cs);               // the CPU's share is in the mapped rows
            stamp(l, 23, grp);
            if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                copy_rows_from_mapped(parts_ + (size_t) tb * K * N, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                      p_dst, p_counts + 1, cs);
            else
                copy_from_mapped(parts_ + (size_t) tb * K * N, h_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
        }
        moe_hit_add(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, cap, N, cs);
        if (dec_batch && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
            try {
                native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
            if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
        }
        stamp(l, 24, grp);
        if (l == g.n_layers - 1) {
            for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
            if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        return true;
    };

    if (seg_first)     // a continuation segment's first layer had its pre() recorded by the segment before
        for (int grp = 0; grp < G; ++grp)
            if (!pre(lb_, grp)) return false;
    const bool trace_l = std::getenv("MAYA_MUSA_TRACE") != nullptr;
    for (int64_t l = lb_; l <= seg_last_ && l < le_; ++l)
        for (int grp = 0; grp < G; ++grp) {
            const auto _t0 = std::chrono::steady_clock::now();
            if (!post(l, grp)) return false;
            const auto _t1 = std::chrono::steady_clock::now();
            if (l + 1 < le_ && !pre(l + 1, grp)) return false;
            if (trace_l) {
                const auto _t2 = std::chrono::steady_clock::now();
                std::fprintf(stderr, "maya dbg: layer %lld post %.1f ms pre %.1f ms\n", (long long) l,
                             std::chrono::duration<double, std::milli>(_t1 - _t0).count(),
                             std::chrono::duration<double, std::milli>(_t2 - _t1).count());
            }
        }
    if (seg_last_ + 1 < le_) return true;   // a middle segment ends here: the epilogue belongs to the last
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        for (int t = 0; t < T; ++t) {
            copy_from_mapped(hand_out_ + (size_t) t * HB, Rt(t), HC * N, cs);
            copy_from_mapped(hand_out_ + (size_t) t * HB + HC * N, bo_ + (size_t) t * N, N, cs);
            copy_from_mapped(hand_out_ + (size_t) t * HB + HC * N + N, inj2_ + (size_t) t * HC, HC, cs);
        }
        return true;
    }

    // ---- the head, T columns, and the argmax of each
    stamp(g.n_layers, 0, 0);
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        for (int rep = 0; rep < headmix_reps; ++rep)
        for (int t = 0; t < T; ++t) {
            BlockBuffers bb = ss.block;
            bb.R = Rt(t);
            bb.mixed = head_mixed_ + t * N;
            if (head_ != nullptr && head_->loaded()) {
                if (!lm_head_mix(wt, g, bb, cs, err)) return false;
            } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                return false;
            }
        }
        if (head_ != nullptr && head_->loaded()) {
            try {
                native_quantize_q8_1(head_mixed_, xq_, (int) N, T, cs);
                for (int rep = 0; rep < head_reps; ++rep)
                    native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
                if (std::getenv("MAYA_MTP_PROBE") != nullptr) {   // (diagnostic) the main head's input, for the
                    // draft layer's `sample_` to be compared against at the same position
                    float hm[4] = {0, 0, 0, 0};
                    if (cudaMemcpy(hm, head_mixed_, sizeof hm, cudaMemcpyDeviceToHost) == cudaSuccess)
                        std::fprintf(stderr, "head mixed: %.4f %.4f %.4f %.4f\n", hm[0], hm[1], hm[2], hm[3]);
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
    }
    stamp(g.n_layers, 1, 0);
    if (std::getenv("MAYA_MUSA_TRACE")) std::fprintf(stderr, "maya dbg: record_window enqueued, err=%s\n", cudaGetErrorString(cudaGetLastError()));
    return true;
}

// The stamps hold clock64 cycles on MUSA (not the ns CUDA's %globaltimer gives): convert with the measured SM
// frequency.  MAYA_PROF_CYCLE_NS overrides (ns per cycle).
static double prof_ns_per_cycle() {
    static const double v = [] {
        const char* e = std::getenv("MAYA_PROF_CYCLE_NS");
        if (e != nullptr) return std::atof(e);
#if defined(STRATA_USE_MUSA)
        // MUSA's wall_clock64 is a ~21.9 MHz tick (45.72 ns a tick), measured: a 20M-iteration busy kernel is
        // 44.55M ticks against 2036.7 ms host wall, and the output head's 268,346 ticks against the cudaEvent
        // segment span's 12.26 ms; the 0.5612 ns/cycle of the AMD path made every stage read 81x too small.
        return 45.72;
#else
        return 0.5612;
#endif
    }();
    return v;
}
static const double g_prof_ns_per_cycle = prof_ns_per_cycle();

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "hc-read1+router", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up", "  hc1 norm", "  hc1 down"};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] * g_prof_ns_per_cycle / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total * g_prof_ns_per_cycle / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    if (prof_shared_ != nullptr) {   // the shared expert block, per layer (ms): the steps inside s17..s18
        static const char* sn[8] = {"quant", "gate", "up", "swiglu", "down", "gate_dot", "scale", "tail"};
        for (int k = 0; k < 2; ++k) {
            double sum = 0;
            for (int i = 0; i < 8; ++i) sum += prof_sh_sum_[k][i];
            if (sum <= 0) continue;
            out += k == 0 ? " | shared GDN (ms/layer):" : " | shared QSA (ms/layer):";
            for (int i = 0; i < 8; ++i) {
                std::snprintf(b, sizeof b, " %s %.3f", sn[i], prof_sh_sum_[k][i] * g_prof_ns_per_cycle / 1e6 / (double) prof_windows_);
                out += b;
            }
            std::snprintf(b, sizeof b, " = %.3f", sum * g_prof_ns_per_cycle / 1e6 / (double) prof_windows_);
            out += b;
        }
        for (auto& r : prof_sh_sum_) for (double& d : r) d = 0;
    }
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

bool Verifier::capture_one(int T, int slot, std::string& err) {
#if defined(STRATA_USE_MUSA)
    // A MUSA stream that captured a graph wants its status queried before it captures again: without this
    // the next BeginCapture "succeeds" and nothing the window records reaches the graph.
    (void) cudaGetLastError();
    (void) cudaStreamQuery(cs_);
#endif
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    const bool ok = record_window(T, cs_, rerr);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
#if !defined(STRATA_USE_HIP)   // a CUDA/MUSA debug listing (node types, kernel names)
    if (std::getenv("MAYA_VERIFY_NODES") != nullptr) {   // what the window graph holds
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            cudaGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams kp{};
                if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
                    const char* fn = nullptr;
                    // cudaFuncGetName arrived in CUDA 12.3; 12.0/12.2 still list the node type.
#if CUDART_VERSION >= 12030
                    if (cudaFuncGetName(&fn, kp.func) == cudaSuccess && fn) name = fn;
#else
                    (void) fn;
#endif
                }
            } else if (ty == cudaGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == cudaGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "maya verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 40; ++i) std::fprintf(stderr, " %d x %.60s;", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n");
    }
#endif
    musaGraphExec_t* const slot_ptr = slot < 0 ? (musaGraphExec_t*) &exec_[T] : (musaGraphExec_t*) &seg_exec_[T][slot];
    (void) cudaGetLastError();   // (an earlier call's stale error would be reported as this one's refusal)
    musaGraphInstantiateParams ip{};
    ip.result_out = musaGraphInstantiateSuccess;
    const cudaError_t ie = (cudaError_t) musaGraphInstantiateWithParams(slot_ptr, (musaGraph_t) graph, &ip);
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess && std::getenv("STRATA_MUSA_NO_VERIFY_GRAPH") != nullptr) {
        nograph_ = true;   // (diagnostic: replay the window without a graph)
        return true;
    }
    if (ie != cudaSuccess) {
        err = std::string("verify: instantiate: ") + cudaGetErrorString(ie);
        return false;
    }
    // MUSA answers "operation not supported" for cudaGraphUpload; the launch uploads the graph itself.
    const cudaError_t us = cudaStreamSynchronize(cs_);
    if (slot < 0)
        std::fprintf(stderr, "maya verify: captured the %d-token window (sync %s)\n", T, cudaGetErrorString(us));
    return true;
}

bool Verifier::capture(int T, std::string& err) {
    if (nograph_) return true;   // (MUSA: run() replays the recorded window)
    if (exec_[T] != nullptr || seg_n_[T] > 0) return true;
    if (seg_layers_ <= 0 || le_ - lb_ <= seg_layers_) {
        seg_last_ = le_ - 1;
        seg_first_layer_ = (int) lb_;
        return capture_one(T, -1, err);
    }
    seg_n_[T] = 0;
    seg_first_layer_ = (int) lb_;
    for (int64_t a = lb_; a < le_; a += seg_layers_) {
        const int64_t b = std::min<int64_t>(le_, a + seg_layers_) - 1;    // this segment's last layer
        if (seg_n_[T] >= kMaxSegs) { lb_ = seg_first_layer_; err = "verify: too many window segments"; return false; }
        seg_last_ = (int) b;
        seg_last_of_[T][seg_n_[T]] = (int) b;
        if (!capture_one(T, seg_n_[T], err)) { lb_ = seg_first_layer_; return false; }
        ++seg_n_[T];
        lb_ = b + 1;                 // the next segment starts after this one's last layer
    }
    lb_ = seg_first_layer_;
    seg_last_ = le_ - 1;
    dump_layer3_kv(*ss_, "after_capture");
    return true;
}

bool Verifier::record_commit(std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    // (the caller owns the capture: capture_commit() began it, or the no-graph replay has none.  A capture
    //  begun inside a capture is refused by MUSA.)
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = ss.gdn_state + (size_t) gdn_index * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                const float* qkv = qkv_L_ + (size_t) gdn_index * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C, (int) C, gate_L_ + (size_t) gdn_index * MT * HV,
                                    beta_L_ + (size_t) gdn_index * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_);
                ++gdn_index;
            } else {
                const QsaState& st = ss.qsa_states[qsa_index];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * TS, TS, cs_);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                for (int64_t t = 0; t < MT; ++t)
                    native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + t) * ID, commit_ + 2 + t, 0,
                                              (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                              (float) qsa_freq_base(), cs_);
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    return ok;
}

bool Verifier::capture_commit(std::string& err) {
    if (nograph_) return true;   // (MUSA: commit() replays record_commit instead of a graph)
    if (commit_exec_ != nullptr) return true;
    (void) cudaGetLastError();   // (the window's capture may have left an error set; report this call's own)
#if defined(STRATA_USE_MUSA)
    (void) cudaStreamQuery(cs_);
#endif
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    if (!record_commit(err)) {
        cudaGraph_t g2 = nullptr;
        cudaStreamEndCapture(cs_, &g2);
        if (g2) cudaGraphDestroy(g2);
        return false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (ce != cudaSuccess) { err = std::string("verify: end commit capture: ") + cudaGetErrorString(ce); return false; }
    if (cudaGraphInstantiate(&commit_exec_, graph, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        commit_exec_ = nullptr;
        nograph_ = true;   // no graphs on this device: commit() replays the sequence
        return true;
    }
    cudaGraphDestroy(graph);
    return true;
}

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    using namespace strata::kernels;
    struct WbTotal {
        double* acc;
        Clock::time_point t0;
        ~WbTotal() { if (g_wb_on && acc != nullptr) *acc += std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
    } wb_total_guard{g_wb_on ? &wb_total : nullptr, Clock::now()};
    const OnDevice on_device(device_);
    cuda_error_probe("Verifier::run entry");
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[0].max_cells) { err = "verify: the window runs past the context"; return false; }
    // (v1.1.32) Windows' HIP runtime submits queued GPU work only at a host wait (#133's lesson): a window that does
    // not continue the last committed one - the first after a prompt was read, a conversation taken back - waits for
    // the device first, so it reads what the prompt path and the expert-cache refills wrote.  MAYA_QWEN_SYNC: 0 off,
    // 1 that (the default on Windows + HIP), 2 before every window (a diagnosis arm)
    static const int sync_mode = [] {
        if (const char* v = std::getenv("MAYA_QWEN_SYNC")) return std::atoi(v);
#if defined(_WIN32) && (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
        return 1;
#else
        return 0;
#endif
    }();
    if (sync_mode >= 2 || (sync_mode == 1 && pos0 != next_pos_)) {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) { err = std::string("verify: device sync: ") + cudaGetErrorString(se); return false; }
    }
    const Clock::time_point wb_cap0 = Clock::now();
    if (!capture(T, err) || !capture_commit(err)) return false;
    if (g_wb_on) wb_pre += ms_since(wb_cap0);
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    const Clock::time_point wb_st0 = Clock::now();
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) (pos0 + t);
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) (pos0 + t);
    }
    if (g_wb_on) wb_stage += ms_since(wb_st0);
    if (ss.ple.ready() && ple_stage()) {
        uint32_t rows[kVerifyMaxT * PLE_N_HEADS];
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        const Clock::time_point wb_pl0 = Clock::now();
        if (!ss.ple.table->gather_batch(rows, (size_t) T, h_ple_, err)) return false;
        if (g_wb_on) wb_ple += ms_since(wb_pl0);
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    ms_host += ms_since(t0);
    VDBG("staged; launching\n");
    std::string rerr;
    int seg_next = 0;   // the next segment to launch
    if (nograph_) {
        seg_last_ = (int) le_ - 1;   // (the replay is one pass over the whole window)
        seg_first_layer_ = (int) lb_;
        if (!record_window(T, cs_, rerr)) { err = rerr; return false; }
    }
    // The segments are launched one after another from the host loop below, when it has served a segment's
    // last layer: by then nothing in that segment waits on the host any more, and the next segment's first
    // layers are about to.  Launching them all here is what deadlocks - the launch queue fills, and the host
    // blocks before it can serve the first wait the queued kernels are stuck on.
    static double g_launch_ms = 0, g_launch_max = 0, g_wall = 0;   // (diagnostic) cudaGraphLaunch's host time
    static int g_launch_n = 0, g_win = 0;
    // (diagnostic) one event after each segment launch, created per DEVICE: an event belongs to the context it was
    // created in, so a split's stages cannot share them.
    static const bool g_ev_on = std::getenv("MAYA_LAUNCH_TIMING") != nullptr;
    static cudaEvent_t g_ev_dev[8][kMaxSegs + 1] = {};
    static bool g_ev_ok = false;
    if (g_ev_on && !g_ev_ok) {
        g_ev_ok = true;
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev < 0 || dev >= 8) g_ev_ok = false;
        else if (g_ev_dev[dev][0] == nullptr)
            for (auto& e : g_ev_dev[dev]) if (cudaEventCreate(&e) != cudaSuccess) { g_ev_ok = false; break; }
    }
    int g_dev = 0;
    cudaGetDevice(&g_dev);
    cudaEvent_t* const g_ev = (g_ev_ok && g_dev >= 0 && g_dev < 8) ? g_ev_dev[g_dev] : nullptr;
    const double _win_ms0 = ms_since(t0);
    auto _lt = Clock::now();
    cudaError_t le = cudaSuccess;
    if (wb_ev_on_) (void) cudaEventRecord(wb_ev_[0], cs_);
    if (!nograph_) {
        if (seg_n_[T] == 0) {
            le = cudaGraphLaunch(exec_[T], cs_);
        } else {
            le = cudaGraphLaunch(seg_exec_[T][0], cs_);
            seg_next = 1;
        }
    }
    if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    if (!nograph_) {
        const double _m = ms_since(_lt); g_launch_ms += _m; if (_m > g_launch_max) g_launch_max = _m; ++g_launch_n;
        if (g_ev != nullptr) cudaEventRecord(g_ev[0], cs_);
        if (g_wb_on) { wb_launch0 += _m; ++wb_launch_n; }
        if (wb_ev_on_ && seg_n_[T] >= 1 && seg_n_[T] < 65) (void) cudaEventRecord(wb_ev_[1], cs_);
    }
    (void) cudaStreamQuery(cs_);
    VDBG("launched\n");
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const Clock::time_point wb_loop0 = Clock::now();
    if (no_doorbell_) {   // nothing in the window waits on the host: launch the segments, wait once
        while (seg_next < seg_n_[T]) {
            const Clock::time_point wb_l0 = Clock::now();
            le = cudaGraphLaunch(seg_exec_[T][seg_next], cs_);
            if (le != cudaSuccess) { err = "verify: segment launch: " + std::string(cudaGetErrorString(le)); return false; }
            if (g_wb_on) { wb_launch += ms_since(wb_l0); ++wb_launch_n; }
            if (wb_ev_on_ && seg_next < 65) (void) cudaEventRecord(wb_ev_[1 + seg_next], cs_);
            ++seg_next;
        }
        const cudaError_t se0 = cudaStreamSynchronize(cs_);
        if (se0 != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se0); return false; }
        cur_layer_ = (int) (le_ - lb_);
    } else
    for (int64_t k = 0; k < (le_ - lb_) * G; ++k) {
        const int64_t l = lb_ + k / G;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify window: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            strata_cpu_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            static const std::chrono::microseconds wb_query_us(
                (long long) (std::getenv("MAYA_VERIFY_QUERY_MS") ? std::atoll(std::getenv("MAYA_VERIFY_QUERY_MS")) * 1000 : 2000));
            if (now - last_flush > wb_query_us) {
                last_flush = now;
                const Clock::time_point wb_q0 = Clock::now();
                const cudaError_t q = cudaStreamQuery(cs_);
                if (g_wb_on) { wb_query += ms_since(wb_q0); ++wb_query_n; }
                if (q != cudaErrorNotReady && *seq < want) {
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) { err = "verify: timed out at layer " + std::to_string(l); return false; }
        }
        const Clock::time_point b = Clock::now();
        if (std::getenv("MAYA_MUSA_TRACE"))
            std::fprintf(stderr, "maya dbg: wait l=%lld %.1f ms\n", (long long) l,
                         std::chrono::duration<double, std::milli>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        cur_layer_ = want - 1;
        if (std::getenv("MAYA_PROBE_HOSTIDS") != nullptr) {   // (diagnostic) the host's view of this doorbell
            if (g_host_probe.empty()) g_host_probe.assign((size_t) g.n_layers * 16, 0.0f);
            float* hp = &g_host_probe[(size_t) l * 16];
            const int tb0 = gtb[grp];
            for (int e = 0; e < (int) ss.k && e < 10; ++e) { const int32_t v = h_ids_[(size_t) tb0 * ss.k + e]; std::memcpy(hp + e, &v, 4); }
            for (int e = 0; e < 4; ++e) hp[10 + e] = h_x_[(size_t) tb0 * g.n_embd + e];
            hp[14] = (float) (int32_t) *seq;   // how far the GPU is when the host starts serving this layer
            if (g_flag_probe.empty()) g_flag_probe.assign((size_t) g.n_layers * 4, 0u);
            g_flag_probe[(size_t) l * 4] = *seq; g_flag_probe[(size_t) l * 4 + 1] = *(volatile uint32_t*) h_flagA_;
            g_flag_probe[(size_t) l * 4 + 2] = *(volatile uint32_t*) h_flagB_; g_flag_probe[(size_t) l * 4 + 3] = *(volatile uint32_t*) flag;
        }
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        VDBG("layer %lld served\n", (long long) l);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        *flag = want;
        const double wb_d_wait = std::chrono::duration<double, std::milli>(b - a).count();
        const double wb_d_pool = ms_since(b);
        ms_wait += wb_d_wait;
        ms_pool += wb_d_pool;
        if (g_wb_on && l >= 0 && l < 64) {
            wb_wait_l[l] += wb_d_wait; wb_pool_l[l] += wb_d_pool; ++wb_l_n[l];
        }
        if (seg_next < seg_n_[T] && grp == G - 1 && l == seg_last_of_[T][seg_next - 1]) {
            // this layer ends segment seg_next - 1 and its flag is up: the next one can go in
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _lt = Clock::now();
            le = cudaGraphLaunch(seg_exec_[T][seg_next], cs_);
            if (le != cudaSuccess) {
                err = std::string("verify: segment launch: ") + cudaGetErrorString(le);
                return false;
            }
            { const double _m = ms_since(_lt); g_launch_ms += _m; if (_m > g_launch_max) g_launch_max = _m; ++g_launch_n;
              if (g_wb_on) { wb_launch += _m; ++wb_launch_n; } }
            if (g_ev != nullptr && seg_next < kMaxSegs) cudaEventRecord(g_ev[seg_next], cs_);
            if (wb_ev_on_ && seg_next < 65) (void) cudaEventRecord(wb_ev_[1 + seg_next], cs_);
            ++seg_next;
        }
    }
    if (g_wb_on) wb_loop += ms_since(wb_loop0);
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    const Clock::time_point wb_sy0 = Clock::now();
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (g_wb_on) wb_sync += ms_since(wb_sy0);
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
    if (const char* lf = std::getenv("MAYA_DUMP_LOGITS"); lf != nullptr && next_ == nullptr && T >= 2) {
        // (diagnostic) the first multi-token window's head logits, for a bitwise / tolerance comparison of a
        // rewritten head or dense path against the baseline binary: one file per run, {T, n_vocab} then floats.
        static int dumped = 0;
        if (dumped++ == 0) {
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            if (cudaMemcpy(h.data(), head_logits_, h.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
                if (FILE* f = std::fopen(lf, "wb")) {
                    const int32_t hdr[2] = {(int32_t) T, (int32_t) n_vocab_};
                    std::fwrite(hdr, 4, 2, f);
                    std::fwrite(h.data(), 4, h.size(), f);
                    std::fclose(f);
                    std::fprintf(stderr, "maya dbg: dumped %d x %lld head logits to %s\n", T, (long long) n_vocab_, lf);
                }
            }
        }
    }
    const Clock::time_point wb_tail0 = Clock::now();
    if (wb_ev_on_ && !nograph_) {
        const int ns = seg_n_[T];
        if (ns > 0 && ns < 65) {
            float tot = 0.f;
            for (int i = 0; i < ns; ++i) {
                float msv = 0.f;
                if (cudaEventElapsedTime(&msv, wb_ev_[i], wb_ev_[i + 1]) == cudaSuccess) {
                    if (ns <= 3 && i < 3) wb_seg[i] += (double) msv;
                    tot += msv;
                    if (g_segprof != nullptr)
                        std::fprintf(g_segprof, "%d %d %lld %d %d %d %.3f\n", (int) device_, T, (long long) pos0, i,
                                     (int) (lb_ + i * (seg_layers_ > 0 ? seg_layers_ : 0)), seg_last_of_[T][i], msv);
                }
            }
            if (g_segprof != nullptr) std::fflush(g_segprof);
            wb_seg[3] += (double) tot; wb_gpu += (double) tot;
            ++wb_ev_windows;
            (void) cudaGetLastError();
        }
    }
    if (std::getenv("MAYA_LAUNCH_TIMING") != nullptr) {   // (diagnostic) the launches against the window's wall time
        ++g_win; g_wall += ms_since(t0);
        if (g_ev != nullptr && g_win % 4 == 0 && !nograph_) {
            cudaEventRecord(g_ev[seg_n_[T] < kMaxSegs ? seg_n_[T] : kMaxSegs], cs_);
            (void) cudaEventSynchronize(g_ev[seg_n_[T] < kMaxSegs ? seg_n_[T] : kMaxSegs]);
            float seg_ms[kMaxSegs + 1] = {};
            for (int i = 0; i <= seg_n_[T] && i < kMaxSegs; ++i) (void) cudaEventElapsedTime(&seg_ms[i], g_ev[i], g_ev[i + 1]);
            std::fprintf(stderr, "      segments on the GPU timeline (ms, launch to launch):");
            for (int i = 0; i < seg_n_[T] && i < kMaxSegs; ++i) std::fprintf(stderr, " %d:%.1f", i, seg_ms[i]);
            std::fprintf(stderr, "  | whole window wall %.1f ms\n", ms_since(t0));
        }
        if (g_win % 4 == 0)
            std::fprintf(stderr, "      window timing: last window %.1f ms wall, of which the prologue before the launch %.1f ms; cudaGraphLaunch host time per window %.1f ms over %d launches (slowest single launch %.1f ms); T %d, segments %d, nograph %d; windows since the last print %d, launches %d, segments launched in this window %d\n",
                         ms_since(t0), _win_ms0, g_launch_ms / 4, g_launch_n / 4, g_launch_max, T, seg_n_[T], (int) nograph_, g_win, g_launch_n, seg_next);
        g_launch_ms = 0; g_launch_max = 0; g_launch_n = 0;
    }
    if (rs_snap_ != nullptr && T == 1) {   // (diagnostic) R at every layer's entry; layers 0/1 at every stamp
        static int shown = 0;
        if (shown++ < 1) {
            const ModelGeometry& gd = *g_;
            dump_layer3_kv(*ss_, "after_first_window");
            if (flags_dev_ != nullptr) {   // (diagnostic) the flags right after each layer's first wait: below the ring means it did not wait
                std::vector<uint32_t> fl((size_t) g.n_layers * 16);
                if (cudaMemcpy(fl.data(), flags_dev_, fl.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
                    for (int l = 7; l < 15 && l < (int) g.n_layers; ++l) {
                        const uint32_t* f = fl.data() + (size_t) l * 16;
                        std::fprintf(stderr, "      layer %2d (ring %u): BEFORE the first wait: counter %u, A %u, B %u | AFTER it: A %u B %u M %u | at stamp 22: A %u B %u M %u | counter after the doorbell %u, at the end of post %u\n",
                                     l, (unsigned) l + 1, f[4], f[5], f[6], f[0], f[1], f[2], f[8], f[9], f[10], f[3], f[7]);
                    }
                    int nowait = 0;
                    for (int l = 0; l < (int) g.n_layers; ++l) {
                        const uint32_t ring = (uint32_t) l + 1;
                        if (l < 11 && fl[(size_t) l * 16] < ring) {
                            ++nowait;
                            if (nowait <= 12) std::fprintf(stderr, "      layer %2d: after its first wait the flags were A %u, B %u, M %u (ring %u) - it did not wait\n", l, fl[(size_t) l * 16], fl[(size_t) l * 16 + 1], fl[(size_t) l * 16 + 2], ring);
                        }
                    }
                    std::fprintf(stderr, "      layers whose first wait did not wait: %d of %d\n", nowait, (int) g.n_layers);
                }
            }
            if (!g_host_probe.empty()) {   // (diagnostic) the host's doorbell view against the device's
                int bad = 0;
                for (int l = 0; l < 11 && l < (int) g.n_layers; ++l) {
                    const float* st = rs_snap_ + ((size_t) (g.n_layers + l * kStampSlots + 24)) * kRsSnapFloats;
                    const int32_t* dev_ids = (const int32_t*) (st + 38);
                    const int32_t* host_ids = (const int32_t*) &g_host_probe[(size_t) l * 16];
                    bool same = true;
                    for (int e = 0; e < (int) ss.k && e < 10; ++e) same = same && dev_ids[e] == host_ids[e];
                    const float* mx = rs_snap_ + ((size_t) (g.n_layers + l * kStampSlots + 18)) * kRsSnapFloats + 8;
                    const int32_t* bell_ids = (const int32_t*) (rs_snap_ + ((size_t) (g.n_layers + l * kStampSlots + 17)) * kRsSnapFloats + 40);
                    const int32_t* dev_ids2 = (const int32_t*) (rs_snap_ + ((size_t) (g.n_layers + l * kStampSlots + 24)) * kRsSnapFloats + 40);
                    bool bell_same = true;
                    for (int e = 0; e < (int) ss.k && e < 10; ++e) bell_same = bell_same && bell_ids[e] == dev_ids[e] && dev_ids2[e] == dev_ids[e];
                    if (!bell_same)
                        std::fprintf(stderr, "      the ids on the device changed after the doorbell of layer %d: at the doorbell %d %d %d %d %d | stamp 24 %d %d %d %d %d\n", l,
                                     bell_ids[0], bell_ids[1], bell_ids[2], bell_ids[3], bell_ids[4], dev_ids2[0], dev_ids2[1], dev_ids2[2], dev_ids2[3], dev_ids2[4]);
                    if (!same)
                        std::fprintf(stderr, "      doorbell view differs at layer %d: host ids %d %d %d %d %d | device ids %d %d %d %d %d | host x[0..2] %g %g %g | device %g %g %g\n",
                                     l, host_ids[0], host_ids[1], host_ids[2], host_ids[3], host_ids[4], dev_ids[0], dev_ids[1], dev_ids[2], dev_ids[3], dev_ids[4],
                                     g_host_probe[(size_t) l * 16 + 10], g_host_probe[(size_t) l * 16 + 11], g_host_probe[(size_t) l * 16 + 12], mx[0], mx[1], mx[2]);
                    else if (std::fabs(g_host_probe[(size_t) l * 16 + 10] - mx[0]) > 1e-6f)
                        std::fprintf(stderr, "      doorbell x differs at layer %d (ids same): host x[0..2] %g %g %g | device %g %g %g\n", l,
                                     g_host_probe[(size_t) l * 16 + 10], g_host_probe[(size_t) l * 16 + 11], g_host_probe[(size_t) l * 16 + 12], mx[0], mx[1], mx[2]), ++bad;
                    bad += same ? 0 : 1;
                }
                for (int l = 7; l < 14 && l < (int) g.n_layers; ++l)
                    std::fprintf(stderr, "      layer %2d: when the host began serving, counter %u, flag A %u, flag B %u, flag M %u\n", l,
                                 g_flag_probe[(size_t) l * 4], g_flag_probe[(size_t) l * 4 + 1], g_flag_probe[(size_t) l * 4 + 2], g_flag_probe[(size_t) l * 4 + 3]);
                std::fprintf(stderr, "      doorbell view: %d of 11 layers differ; GPU counter when the host began serving layers 8..10: %d %d %d\n", bad, (int) g_host_probe[8 * 16 + 14], (int) g_host_probe[9 * 16 + 14], (int) g_host_probe[10 * 16 + 14]);
            }
            if (const char* mf = std::getenv("MAYA_PROBE_MOE_FILE")) {   // (diagnostic) the stamp slots of layers 0..6, raw
                if (FILE* f = std::fopen(mf, "wb")) { for (int l = 0; l < 11; ++l) std::fwrite(rs_snap_ + ((size_t) (gd.n_layers + l * kStampSlots)) * kRsSnapFloats, 4, (size_t) kStampSlots * kRsSnapFloats, f); std::fclose(f); }
            }
            if (const char* qf = std::getenv("MAYA_PROBE_QSA_FILE")) {   // (diagnostic) layer 3's attention internals
                if (qsa_snap_) if (FILE* f = std::fopen(qf, "wb")) { std::fwrite(qsa_snap_, 4, 22528, f); std::fclose(f); }
            }
            if (const char* rf = std::getenv("MAYA_PROBE_RS_FILE")) {   // (diagnostic) every layer's entry snapshot, raw
                if (FILE* f = std::fopen(rf, "wb")) { std::fwrite(rs_snap_, 4, (size_t) gd.n_layers * kRsSnapFloats, f); std::fclose(f); }
            }
            for (int64_t l = 0; l < gd.n_layers; ++l) {
                const float* q = rs_snap_ + (size_t) l * kRsSnapFloats;
                const int hc = (int) gd.hc;
                int bad = 0; double mx = 0;
                for (int i = 0; i < hc; ++i) if (!std::isfinite(q[i])) ++bad;
                for (int i = hc; i < hc + 64; ++i) { const double v = std::fabs((double) q[i]); if (std::isfinite(v)) mx = std::fmax(mx, v); else ++bad; }
                std::fprintf(stderr, "maya dbg: L%02lld entry: rs=%s%.4g R[0..3]=%.4g %.4g %.4g %.4g max|.| %.3g %s\n", (long long) l, bad ? "NaN(" : "",
                             (double) q[0], (double) q[hc], (double) q[hc + 1], (double) q[hc + 2], (double) q[hc + 3], mx, bad ? ")" : "");
            }
            {   // (diagnostic) what prefill left in layer 0's GDN state and conv history
                SessionState& s0 = *ss_;
                const int64_t S = gd.ssm_state_size, HVv = gd.ssm_v_heads, Cc = gd.ssm_conv_channels, DC = gd.ssm_d_conv;
                const size_t nst = (size_t) S * HVv * (size_t) S, ncv = (size_t) Cc * (size_t) (DC - 1);
                std::vector<float> a(nst + ncv);
                if (cudaMemcpy(a.data(), s0.gdn_state, a.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
                    int bad = 0; double mx = 0;
                    for (size_t i = 0; i < nst; ++i) { if (!std::isfinite(a[i])) ++bad; else mx = std::fmax(mx, std::fabs((double) a[i])); }
                    int badc = 0; double mxc = 0;
                    for (size_t i = nst; i < a.size(); ++i) { if (!std::isfinite(a[i])) ++badc; else mxc = std::fmax(mxc, std::fabs((double) a[i])); }
                    std::fprintf(stderr, "maya dbg: L0 gdn state after the window: nonfinite %d of %zu, max|.| %.4g, first %.4g %.4g %.4g %.4g | conv history: nonfinite %d, max|.| %.4g, first %.4g %.4g\n",
                                 bad, nst, mx, (double) a[0], (double) a[1], (double) a[2], (double) a[3], badc, mxc, (double) a[nst], (double) a[nst + 1]);
                } else {
                    std::fprintf(stderr, "maya dbg: L0 gdn state read failed: %s\n", cudaGetErrorString(cudaGetLastError()));
                }
            }
            for (int l = 0; l < 11; ++l)
                for (int i = 1; i < kStampSlots; ++i) {
                    const float* c = rs_snap_ + ((size_t) (gd.n_layers + l * kStampSlots + i)) * kRsSnapFloats;
                    double sum = 0; for (int j = 0; j < 28; ++j) sum += std::fabs((double) c[j]);
                    if (sum == 0) continue;
                    std::fprintf(stderr, "   L%d stamp %2d: w=%.4g %.4g | shared=%.4g %.4g | mixed=%.4g %.4g | logits=%.4g %.4g | hit_out=%.4g | parts=%.4g | bo=%.4g\n",
                                 l, i, (double) c[0], (double) c[1], (double) c[4], (double) c[5], (double) c[8], (double) c[9], (double) c[12], (double) c[13],
                                 (double) c[16], (double) c[20], (double) c[24]);
                    if (false && i == 24) {
                        std::fprintf(stderr, "      w[0..9]:"); for (int e = 0; e < 10; ++e) std::fprintf(stderr, " %.4f", (double) c[28 + e]);
                        std::fprintf(stderr, "\n      ids[0..9]:"); for (int e = 0; e < 10; ++e) { int32_t id; std::memcpy(&id, &c[38 + e], 4); std::fprintf(stderr, " %d", id); }
                        std::fprintf(stderr, "\n      parts first value by slot[0..9]:"); for (int e = 0; e < 10; ++e) std::fprintf(stderr, " %.4g", (double) c[48 + e]);
                        std::fprintf(stderr, "\n      hit_out first value by slot[0..9]:"); for (int e = 0; e < 10; ++e) std::fprintf(stderr, " %.4g", (double) c[58 + e]);
                        std::fprintf(stderr, "\n");
                    }
                    if (l == 0 && i == 6)
                        std::fprintf(stderr, "      GDN given/produced: mixed=%.4g %.4g | qkv=%.4g %.4g | h(conv)=%.4g %.4g | gate=%.4g %.4g | beta=%.4g %.4g | z=%.4g %.4g | y=%.4g %.4g | gamma=%.4g %.4g\n",
                                     (double) c[52], (double) c[53], (double) c[48], (double) c[49], (double) c[44], (double) c[45], (double) c[36], (double) c[37],
                                     (double) c[40], (double) c[41], (double) c[32], (double) c[33], (double) c[28], (double) c[29], (double) c[56], (double) c[57]);
                }
            std::fflush(stderr);
        }
    }
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    if (const cudaError_t q = cudaStreamQuery(cs_); q != cudaSuccess && q != cudaErrorNotReady) {   // (diagnostic)
        int dev = -1; cudaGetDevice(&dev);
        std::fprintf(stderr, "maya dbg: window end: cudaStreamQuery(cs_) -> %s (device %d, verifier device %d, cs_ %p)\n",
                     cudaGetErrorString(q), dev, device_, (void*) cs_);
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_); ce != cudaSuccess) {   // (diagnostic)
        int dev = -1; cudaGetDevice(&dev);
        std::fprintf(stderr, "maya dbg: window end: cudaStreamSynchronize(copy_) -> %s (device %d, verifier device %d, copy_ %p)\n",
                     cudaGetErrorString(ce), dev, device_, (void*) copy_);
    }
    if (prof_on_ && G == 1) {       // the window's GPU stage stamps
        cudaMemcpy(prof_h_.data(), prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost);
        const int64_t L = g.n_layers;
        if (g_profdump != nullptr) {   // raw stamps: header "W dev T pos0 window", then "layer stamp cycles"
            std::fprintf(g_profdump, "W %d %d %lld %lld\n", (int) device_, T, (long long) pos0, (long long) windows);
            for (int64_t l = 0; l <= L; ++l)
                for (int i = 0; i < kProfPer; ++i)
                    std::fprintf(g_profdump, "%lld %d %llu\n", (long long) l, i,
                                 (unsigned long long) prof_h_[(size_t) (l * kProfPer + i)]);
            std::fflush(g_profdump);
        }
        auto at = [&](int64_t l, int i) { return prof_h_[(size_t) (l * kProfPer + i)]; };
        auto ats = [&](int64_t l, int i) { return prof_sh_h_[(size_t) (l * 8 + i)]; };
        if (prof_shared_ != nullptr) {
            cudaMemcpy(prof_sh_h_.data(), prof_shared_, prof_sh_h_.size() * 8, cudaMemcpyDeviceToHost);
            if (g_profdump != nullptr)
                for (int64_t l = lb_; l < le_ && l < L; ++l)
                    for (int i = 0; i < 8; ++i)
                        std::fprintf(g_profdump, "S %lld %d %llu\n", (long long) l, i,
                                     (unsigned long long) prof_sh_h_[(size_t) (l * 8 + i)]);
        }
        // this stage's own layers only: a layer split's stage 1 has no stamps for 0..lb_-1 (a report over all
        // 48 read its l=23 gap as at(24,0) - a stamp stage 1 did write - minus its own 0, and printed ~1.9e8 ms)
        for (int64_t l = lb_; l < le_ && l < L; ++l) {
            const int kind = is_qsa_layer(g, l) ? 1 : 0;
            if (prof_shared_ != nullptr) {   // the shared expert block: s17 .. 0..7 (8 steps) .. s18
                const unsigned long long sh[8] = {ats(l, 0), ats(l, 1), ats(l, 2), ats(l, 3),
                                                  ats(l, 4), ats(l, 5), ats(l, 6), ats(l, 7)};
                // sh[0] is just before quant; sh[1..7] after quant/gate/up/swiglu/down/gate_dot/scale; s18 after tail
                const unsigned long long src[9] = {at(l, 17), sh[0], sh[1], sh[2], sh[3], sh[4], sh[5], sh[6], sh[7]};
                const unsigned long long dst[9] = {sh[0], sh[1], sh[2], sh[3], sh[4], sh[5], sh[6], sh[7], at(l, 18)};
                const int map[9] = {8, 0, 1, 2, 3, 4, 5, 6, 7};   // [s17->sh0: drop, quant, gate, up, swiglu, down, gate_dot, scale, tail]
                for (int i = 1; i < 9; ++i) {
                    if (dst[i] == 0 || dst[i] < src[i]) continue;
                    prof_sh_sum_[kind][map[i]] += (double) (dst[i] - src[i]);
                }
            }
            unsigned long long prev = at(l, 0);
            for (int i = 1; i <= 24; ++i) {
                const unsigned long long x = at(l, i);
                if (x == 0 || x < prev) continue;
                prof_sum_[kind][i] += (double) (x - prev);
                prev = x;
            }
            // (every delta guarded against a non-monotonic read: a slot a layer did not write is 0, and a raw
            //  unsigned subtraction then wraps to ~2^64 cycles and swamps the table with ~1e13 ms.  A layer's
            //  first/last stamps are skipped when a later layer did not write its start (stage 0 has no layer 24).)
            if (l + 1 < le_ && at(l + 1, 0) > at(l, 24))
                prof_sum_[kind][25] += (double) (at(l + 1, 0) - at(l, 24));
            if (at(l, 27) > at(l, 0)) prof_sum_[kind][27] += (double) (at(l, 27) - at(l, 0));    // hc0: norm
            if (at(l, 28) > at(l, 27)) prof_sum_[kind][28] += (double) (at(l, 28) - at(l, 27)); //      down
            if (at(l, 1) > at(l, 28)) prof_sum_[kind][29] += (double) (at(l, 1) - at(l, 28));   //      up
            if (at(l, 1) > at(l, 0)) prof_sum_[kind][1] -= (double) (at(l, 1) - at(l, 0));      // (shown split)
            if (at(l, 30) > at(l, 16)) prof_sum_[kind][30] += (double) (at(l, 30) - at(l, 16)); // hc1: norm
            if (at(l, 31) > at(l, 30)) prof_sum_[kind][31] += (double) (at(l, 31) - at(l, 30)); //      down
        }
        if (le_ >= L && at(L, 1) > at(L, 0)) prof_sum_[0][26] += (double) (at(L, 1) - at(L, 0));
        ++prof_windows_;
    }
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (g_wb_on) wb_tail += ms_since(wb_tail0);
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        if (next_ == nullptr) return true;
        const Clock::time_point wb_n0 = Clock::now();
        const bool nok = next_->run(T, tokens, pos0, pool, next_user_, out, err);
        if (g_wb_on) wb_next += ms_since(wb_n0);
        return nok;
    }
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (head_sampling_ && (sampled || hist_d_ != nullptr)) {
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (static const bool dbg = std::getenv("MAYA_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            cudaMemcpy(h.data(), head_logits_, h.size() * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "maya dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    VDBG("window done\n");
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    const int G = groups_[last_t_] > 0 ? groups_[last_t_] : 1;
    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
    sink_.staging = (unsigned long long) (staging_ + (size_t) (grp * per) * strata::kernels::cpu::expert_layout().max_blob);
    sink_.staging_cap = per;
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
    volatile long* f = (volatile long*) flag;
#if defined(_WIN32)
    long cur = *f;
    while ((uint32_t) cur < value) {
        const long prev = _InterlockedCompareExchange(f, (long) value, cur);
        if (prev == cur) break;
        cur = prev;
    }
#else
    uint32_t cur = __atomic_load_n((uint32_t*) flag, __ATOMIC_SEQ_CST);
    while (cur < value && !__atomic_compare_exchange_n((uint32_t*) flag, &cur, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
#endif
}

// Plan v0.3 P6: the PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) { raise_flag(v->h_flagB_, want); return; }
    uint8_t* stage = (uint8_t*) v->sink_.staging;                  // this group's half in a split window
    for (int i = 0; i < n; ++i) cudaMemcpyAsync(stage + (size_t) i * bytes, src[i], bytes, cudaMemcpyHostToDevice, v->copy_);
    FlagSet& fs = v->flag_sets_[v->cur_layer_ % (sizeof v->flag_sets_ / sizeof v->flag_sets_[0])];
    fs.flag = v->h_flagB_;
    fs.value = want;
    cudaLaunchHostFunc(v->copy_, [](void* p) { FlagSet* s = (FlagSet*) p; raise_flag(s->flag, s->value); }, &fs);
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    strata_store_fence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

bool Verifier::commit(int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    cuda_error_probe("Verifier::commit entry");
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    const Clock::time_point t0 = Clock::now();
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (nograph_ && !record_commit(err)) return false;
    const cudaError_t le = nograph_ ? cudaSuccess : cudaGraphLaunch(commit_exec_, cs_);
    if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
    if (g_wb_on) wb_commit_host += ms_since(t0);
    const Clock::time_point wb_cm0 = Clock::now();
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (g_wb_on) wb_commit_sync += ms_since(wb_cm0);
    if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    next_pos_ = last_pos0_ + n_keep;
    if (ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit(n_keep, err);
}

}  // namespace strata::core
