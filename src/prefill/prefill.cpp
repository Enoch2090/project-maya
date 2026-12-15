// src/prefill/prefill.cpp - see include/strata/prefill/prefill.hpp.
#include "strata/prefill/prefill.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/on_device.hpp"

#include "strata/core/layout.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/prefill/qsa_dense.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#ifndef STRATA_PREFILL_MMQ
// A build without the llama.cpp sources (no STRATA_NATIVE_EXPERTS): no MMQ, the FP16 expert path everywhere.
namespace strata::prefill::mmq {
bool built() { return false; }
bool supported(int) { return false; }
size_t matrix_bytes(int, int64_t, int64_t) { return 0; }
size_t q8_bytes(int64_t, int64_t) { return 0; }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*) {}
Context::Context() {}
Context::~Context() {}
void Context::run(const Product&, void*) {}
void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*) {}
void gather_strata_q2(const uint8_t*, void*, void*, void*) {}
void swiglu(const float*, float*, int64_t, int64_t, bool, void*) {}
void iota(int32_t*, int64_t, void*) {}
bool set_whole_tiles(bool) { return false; }
bool whole_tiles() { return false; }
}  // namespace strata::prefill::mmq
#endif

namespace strata::prefill {
namespace {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
constexpr int64_t N = 2560, HC = 4, D = N * HC, LR = 320, K = 10, NE = 512;
constexpr int64_t C = 10240, ZV = 6144, HV = 48;
// plan v0.3 P6: staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) strata::kernels::cpu::expert_layout().max_blob; }
constexpr int STAGE = 8;           // host->device expert staging ring (chunks below STREAM_ALL_MIN)
// Step 3: from this chunk size on, every non-resident expert of every layer streams in a fixed order through a
// RING_MAX-slot ring (nearly all 512 are routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
constexpr int RING_MAX = 512;           // the arrays; the ring itself is ring_slots()
constexpr int64_t STREAM_ALL_MIN = 2048;
double g_pinned_share = 1.0;
// The streamed ring: 384 slots when (nearly) every streamed expert is DMA'd from pinned RAM - measured on Q2_0,
// 8192-token chunks: 96 slots 1153 tok/s, 384 1294 (the next layer's experts arrive during its attention half) -
// and 96 when a large share goes through host copies (IQ3_S on 64 GB, a third unpinned: 96 slots 1216, 256 1070 -
// the host copies are the limit and the bigger ring only takes cache slots).  MAYA_PREFILL_RING overrides.
inline int ring_slots(size_t T) {
    const char* v = std::getenv("MAYA_PREFILL_RING");
    const int r = v ? std::atoi(v) : (g_pinned_share >= 0.9 ? 384 : 96);
    const int big = r < 16 ? 16 : r > RING_MAX ? RING_MAX : r;
    return (int64_t) T >= STREAM_ALL_MIN ? big : STAGE;
}
constexpr int DQ = 2;              // dequantized-expert ring (FP16 gate/up + down)
constexpr int MOE_BATCH = kMoeBatchMax;
constexpr int64_t MOE_PAD_CAP = 8192;
inline bool moe_batch_on() {
#if defined(STRATA_USE_MUSA)
    static const bool on = [] {
        const char* v = std::getenv("MAYA_PREFILL_MOE_BATCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#else
    return false;
#endif
}

// F-1: MAYA_GR_UNFUSED=1 keeps the FP32 copy of the normalized rows (gr_norm + gr_mix), the A/B arm
inline bool gr_unfused() {
    static const bool v = [] { const char* e = std::getenv("MAYA_GR_UNFUSED"); return e && e[0] == '1'; }();
    return v;
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    bool count_only = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        const uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull;
        if (count_only) { used += bytes; return nullptr; }
        if (base != nullptr) {
            if (used + bytes > cap) { ok = false; return nullptr; }
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; return nullptr; }
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

}  // namespace

// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by these threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // D-5: the pinned ring's depth (MAYA_STAGER_RING, default 16) - how far the host copies can run ahead of the
    // DMAs of the unpinned experts' blobs
    int kRing = 16;
    // v1.1.32: `src` null = an expert a staging source assembles on demand (GgufExpertSource): copied by `from`
    struct Job { const uint8_t* src; size_t bytes; int32_t l = -1, e = -1; };
    core::ExpertSource* from = nullptr;
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one - the expert pool's issue #29 lesson)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;
    // MAYA_PREFILL_TIMING diagnostics: where the host copies of unpinned experts spend their time (microseconds,
    // summed over the stager threads): waiting for the DMA of the buffer's previous job, the DMA itself, and the
    // copy into the pinned buffer
    std::atomic<long long> us_gate{0}, us_dma{0}, us_copy{0}, us_jobs{0};

    bool init(size_t blob_bytes, int nthreads) {
        if (const char* v = std::getenv("MAYA_STAGER_RING")) kRing = std::clamp(std::atoi(v), 2, 256);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        for (int i = 0; i < kRing; ++i) {
            pinned[i] = cudaHostAlloc((void**) &buf[i], blob_bytes, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            if (cudaEventCreateWithFlags(&dma_done[i], cudaEventDisableTiming) != cudaSuccess) return false;
        }
        cudaGetDevice(&device);
        for (int t = 0; t < nthreads; ++t) threads.emplace_back([this] { work(); });
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        for (int i = 0; i < kRing; ++i) {
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
            if (buf[i] && pinned[i]) cudaFreeHost(buf[i]);
        }
    }
    void work() {
        cudaSetDevice(device);
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                const int j = claim(seen);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                const int b = j % kRing;
                if (j >= kRing) {
                    const auto tg = Clock::now();
                    while (issued.load(std::memory_order_acquire) <= j - kRing) std::this_thread::yield();
                    const auto td = Clock::now();
                    us_gate.fetch_add((long long) std::chrono::duration_cast<std::chrono::microseconds>(td - tg).count(),
                                      std::memory_order_relaxed);
                    cudaEventSynchronize(dma_done[b]);
                    us_dma.fetch_add((long long) std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - td).count(),
                                     std::memory_order_relaxed);
                }
                const auto tc = Clock::now();
                const Job& jb = jobs[(size_t) j];
                if (jb.src != nullptr) std::memcpy(buf[b], jb.src, jb.bytes);
                else if (from == nullptr || !from->copy_blob(jb.l, jb.e, buf[b])) std::memset(buf[b], 0, jb.bytes);
                us_copy.fetch_add((long long) std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - tc).count(),
                                  std::memory_order_relaxed);
                us_jobs.fetch_add(1, std::memory_order_relaxed);
                ready[(size_t) j].store(1, std::memory_order_release);
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) ready[i].store(0, std::memory_order_relaxed);
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).
    const uint8_t* wait(int j) {
        while (!ready[(size_t) j].load(std::memory_order_acquire)) std::this_thread::yield();
        return buf[j % kRing];
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, cudaStream_t copy) {
        cudaEventRecord(dma_done[j % kRing], copy);
        issued.store(j + 1, std::memory_order_release);
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
        issued.store(1 << 30, std::memory_order_release);
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};

struct Prefill::Impl {
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* g = nullptr;
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0;
    bool borrowed = false;
    cudaStream_t cs = nullptr, copy = nullptr;
    Gemm gemm;
    std::vector<void*> owned;
    // chunk buffers
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr;
    float* grs = nullptr;                    // F-1: the hyper-connection read's row scales (T x 4)
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    float* bo = nullptr;
    // GDN
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    uint8_t* gdn_wy_ws = nullptr;
    size_t gdn_wy_ws_bytes = 0;
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    int32_t* sel_ids = nullptr;
    uint8_t* dense_ws = nullptr;         // dense-base prompt attention workspace (carved from the region)
    size_t dense_ws_bytes = 0;
    float* sel_scores = nullptr;          // [sel_batch, max_blocks]
    float* sel_tmp = nullptr;             // [sel_batch, max_blocks]: the dense-GEMM scores' one-head temporary
    int64_t sel_batch = 256, max_blocks = 0;
    float* attn_scratch = nullptr;
    int64_t attn_batch = 32, cap = 0;
    // MoE
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr,
          *shared = nullptr, *sg = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr;
    // step 2b (MMQ): the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    float* H = nullptr;
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    std::vector<int32_t> bounds_host;
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<int32_t> ids_host, slot_host, src_host, cnt, off;
    // The grouping tables in mapped pinned memory, [ids | slot | src] of T_max * K each, then the MMQ bounds: kernels
    // read and write them in place.  A cudaMemcpyAsync of them queues behind the expert blobs the copy stream already
    // holds (up to `ring` of them, ~70 us each), and the GPU idles meanwhile - measured 4.2 s of a 128K prompt's
    // 70 s at the default ring, 0.7 s with a 16-slot one.  MAYA_GROUP_COPY=1: the copies (the A/B arm).
    int32_t* grp_host = nullptr;
    int32_t* grp_dev = nullptr;          // its device alias
    size_t grp_n = 0, grp_tk = 0;        // int32s allocated; T_max * K (the offset of slot, and of src past it)
    uint16_t* dq_gu[DQ] = {};
    uint16_t* dq_d[DQ] = {};
    uint16_t* dq_buf = nullptr;
    uint16_t* Xpad = nullptr;
    float* Dmpad = nullptr;
    int64_t pad_cap = 0;
    // MAYA_DEQ_OVERLAP: the experts' dequantization on its own stream, double-buffered (DQ slots), so it runs while
    // the muBLAS products of earlier experts execute.  The FP16 path reads the blob once, writes 9.8 MB of F16 and
    // has the GEMMs read that back: the dequant pass is serial otherwise.  MAYA_DEQ_OVERLAP=0: the old, same-stream
    // order (the A/B arm).
    cudaStream_t dq = nullptr;
    cudaEvent_t dq_gu_ready[DQ] = {}, dq_d_ready[DQ] = {}, dq_free[DQ] = {};
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    std::unique_ptr<Stager> stager;          // the unpinned experts' host copies (step 4)
    cudaEvent_t copied[RING_MAX] = {}, used[RING_MAX] = {};
    bool stage_live[RING_MAX] = {};
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    cudaEvent_t ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    strata::kernels::KvHostPools stage;
    int32_t* ident_table = nullptr;
    // layer split: the device, and the hand-off to the next stage (two pinned chunk buffers, used in turn)
    int device = -1;
    float* hand[2] = {};
    // the next stage's read of the last chunk handed on (it runs on a thread while this stage reads the next chunk),
    // and which of the two hand-off buffers the next chunk goes to.  They outlive a `run` call: a stage that is
    // called once per chunk by the stage before it hands its chunk on and returns, so every stage of the chain
    // works on a different chunk at the same time.
    std::future<bool> next_run;
    std::string next_err;
    int hand_buf = 0;
    // C-4: the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
};

namespace {
// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
// MAYA_KV_STAGE_OWN (A/B only): the staging pool gets its own allocation instead of borrowed expert slots, so a
// streamed run lends the prompt path exactly the slots a resident one does (a lent expert runs on the CPU, which
// rounds differently: without this an A/B compares two expert placements as well as two KV placements)
bool stage_own() { static const bool v = std::getenv("MAYA_KV_STAGE_OWN") != nullptr; return v; }
void take_stage(Alloc& o_borrowed, const core::SessionState& ss, const strata::kernels::QsaShapes& s,
                strata::kernels::KvHostPools& st, bool& ok) {
    const core::QsaState& q0 = ss.qsa_states[0];
    if (q0.kv_mode != 1) return;
    if (stage_own() && o_borrowed.count_only) return;
    Alloc own;
    own.owned = o_borrowed.owned;
    Alloc& o = stage_own() ? own : o_borrowed;
    const size_t rows = (size_t) q0.n_pages * s.n_head_kv * s.page_size;
    if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
}
strata::kernels::QsaAttnPools pools_of(const strata::kernels::KvHostPools& h, const int32_t* table) {
    strata::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.page_table = table;
    return p;
}
}  // namespace

Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() {
    if (!impl_) return;
    if (impl_->cs) cudaStreamSynchronize(impl_->cs);
    if (impl_->copy) cudaStreamSynchronize(impl_->copy);
    if (impl_->dq) cudaStreamSynchronize(impl_->dq);
    for (int i = 0; i < RING_MAX; ++i) {
        if (impl_->copied[i]) cudaEventDestroy(impl_->copied[i]);
        if (impl_->used[i]) cudaEventDestroy(impl_->used[i]);
    }
    for (int b = 0; b < 2; ++b) {
        if (impl_->hand[b]) cudaFreeHost(impl_->hand[b]);
        if (impl_->ple_copied[b]) cudaEventDestroy(impl_->ple_copied[b]);
        if (impl_->ple_emb_host[b] && impl_->ple_pageable[b].empty()) cudaFreeHost(impl_->ple_emb_host[b]);
    }
    if (impl_->copy) cudaStreamDestroy(impl_->copy);
    for (int i = 0; i < DQ; ++i) {
        if (impl_->dq_gu_ready[i]) cudaEventDestroy(impl_->dq_gu_ready[i]);
        if (impl_->dq_d_ready[i]) cudaEventDestroy(impl_->dq_d_ready[i]);
        if (impl_->dq_free[i]) cudaEventDestroy(impl_->dq_free[i]);
    }
    if (impl_->dq) cudaStreamDestroy(impl_->dq);
    if (impl_->grp_host) cudaFreeHost(impl_->grp_host);
    for (void* p : impl_->owned) cudaFree(p);
}

namespace {
constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is ~260 KB of the ~680 KB a prompt token cost - which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
uint64_t gdn_set_bytes(size_t T) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<uint16_t>(T * ZV, ok);
    a.take<uint8_t>(gdn_wy_ws_bytes(T), ok);
    return a.used;
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const strata::kernels::QsaShapes& s) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * 512, ok); a.take<float>(T * 512, ok); a.take<float>(T * 12288, ok); a.take<float>(T * ZV, ok);
    a.take<float>(T * 128, ok); a.take<float>(T * 512, ok); a.take<float>(T * ZV, ok); a.take<uint16_t>(T * ZV, ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);   // sel_tmp (the dense-GEMM scores)
    a.take<float>((size_t) attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    a.take<uint8_t>((size_t) strata::prefill::qsa_dense_workspace_bytes((int64_t) T), ok);
    return a.used;
}
// Step 2b: which layers' experts go through MMQ (both weight types covered; the Strata Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.  MAYA_PREFILL_MMQ=0: the FP16 path everywhere (the A/B).
constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
constexpr size_t MMQ_TAIL = 4096;
// the id table carries readable entries after its T * K: MMQ reads whole tiles of ids past the last row (see IDS_PAD)
constexpr size_t MMQ_IDS_PAD = (size_t) mmq::IDS_PAD;
bool deq_overlap_on() {
    // DEFAULT OFF: measured NEGATIVE on this card - the per-expert cross-stream events cost more than the dequant
    // pass they hide (32K gguf: prompt 19,398 ms with the serial order -> 21,360 ms with the overlap on; dequant
    // 1,031 -> 1,738 ms, gemm down 979 -> 2,298 ms: the down product waited for the gu head on the other stream and
    // the two streams did not overlap as hoped).  MAYA_DEQ_OVERLAP=1 keeps the A/B arm.
    static const bool on = [] {
        const char* v = std::getenv("MAYA_DEQ_OVERLAP");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    size_t gu_max = 0, d_max = 0;
};
const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        MmqPlan p;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const char* env = std::getenv("MAYA_PREFILL_MMQ");
        const bool on = mmq::built() && (env == nullptr || std::atoi(env) != 0);
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fallback = !on || layers <= 0;
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            // (+ Q5_0 here only: unsloth's Qwen3.8 UD-IQ2_XS keeps blk.4's routed down experts in it; mmq::supported()
            //  leaves it out, so the GLM / DeepSeek prompt paths take the same route as before for every pack)
            const auto ok = [](int t) { return mmq::supported(t) || t == 6; };   // 6: GGML_TYPE_Q5_0
            if (!ok(gt) || !ok(dt)) { p.fallback = true; continue; }
            // a mixed layer (gate and up of two types: one MMQ product cannot read both) takes the FP16 route
            if (lay.native && lay.fmt[(size_t) l].mixed()) { p.fallback = true; continue; }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, 1280, N));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, 640));
        }
        return p;
    }();
    return plan;
}
// The Volta grouped-WMMA prompt experts (MAYA_PF_WMMA): requested, this pack's layers all in the kernel's format
// set (gate/up IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS, down IQ4_NL / Q2_0 - the 640-column down needs a block size that
// divides it), and the current device strict Volta (sm_70).  When on, the MoE products skip the q8_1 quantization:
// the activations stay FP16 (mixed_h, gathered by src; H reused as FP16), so Xq and Hq are not sized and H is a
// view of xn16 (T * D uint16 >= T * 640).
bool wmma_buffers() {
#if (defined(STRATA_USE_HIP) || defined(STRATA_USE_MUSA))
    return false;
#else
    static const bool covered = [] {
        const char* e = std::getenv("MAYA_PF_WMMA");
        if (!e || std::atoi(e) == 0 || !mmq_plan().any || mmq_plan().fallback) return false;
        const auto& lay = strata::kernels::cpu::expert_layout();
        if (!lay.native || lay.fmt.empty()) return false;
        for (const auto& f : lay.fmt)
            if ((f.gu_type != 18 && f.gu_type != 21 && f.gu_type != 22 && f.gu_type != 23) ||
                (f.d_type != 20 && f.d_type != 42)) return false;
        return true;
    }();
    if (!covered) return false;
    static thread_local int cached_device = -1;
    static thread_local bool volta = false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    if (device != cached_device) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) return false;
        volta = major == 7 && minor == 0;
        cached_device = device;
        if (volta) std::fprintf(stderr, "prefill: Volta grouped-WMMA prompt experts on (CUDA%d)\n", device);
    }
    return volta;
#endif
}
uint64_t moe_set_bytes(size_t T, int64_t n_expert) {
    const MmqPlan& mp = mmq_plan();
    const bool wmma = wmma_buffers();
    if (wmma) static_assert(D >= K * 640, "the WMMA path's H view needs xn16 to cover T * 640 rows");
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    if (mp.fallback) a.take<uint16_t>(T * K * N, ok);
    a.take<float>(T * K * 1280, ok);
    if (mp.fallback) a.take<uint16_t>(T * K * 640, ok);
    a.take<float>(T * K * N, ok);
    if (mp.fallback && moe_batch_on()) {
        const size_t pcap = std::min<size_t>(T * K, (size_t) MOE_PAD_CAP);
        a.take<uint16_t>(pcap * N, ok);
        a.take<float>(pcap * N, ok);
    } a.take<float>(T * 640, ok);
    a.take<float>(T * 640, ok); a.take<uint16_t>(T * 640, ok); a.take<float>(T * N, ok); a.take<float>(T, ok);
    if (mp.any && !wmma) {
        a.take<uint8_t>(mmq::q8_bytes((int64_t) (T * K), N), ok);
        a.take<float>(T * K * 640, ok);
        a.take<uint8_t>(mmq::q8_bytes((int64_t) (T * K), 640), ok);
    }
    return a.used;
}
}

bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes) {
    Impl& m = *impl_;
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
    m.T = chunk; m.cs = (cudaStream_t) stream; m.stats = &stats_;
    if (g.n_embd != N || g.hc != HC || g.hc_lr != LR || g.n_expert < 1 || ss.k != K) {
        err = "prefill: geometry differs from the artifact's"; return false;
    }
    cudaGetDevice(&m.device);
    if (stage_le_ < 0) stage_le_ = g.n_layers;
    if (stage_lb_ < 0 || stage_lb_ >= stage_le_ || stage_le_ > g.n_layers || (stage_le_ < g.n_layers) != (next_ != nullptr)) {
        err = "prefill: the stage's layer range is wrong";
        return false;
    }
    for (int b = 0; next_ != nullptr && b < 2; ++b)
        if (!m.hand[b] && cudaHostAlloc((void**) &m.hand[b], (size_t) chunk * D * 4, cudaHostAllocPortable) != cudaSuccess) {
            err = "prefill: the layer split's hand-off buffers";
            return false;
        }
    if (m.tok_dev == nullptr) {
        if (cudaMalloc((void**) &m.tok_dev, (size_t) chunk * sizeof(int32_t)) != cudaSuccess) {
            err = "prefill: the token id buffer";
            return false;
        }
        m.owned.push_back(m.tok_dev);
        m.tok_host.resize((size_t) chunk);
    }
    if (cudaStreamCreateWithFlags(&m.copy, cudaStreamNonBlocking) != cudaSuccess) { err = "prefill: copy stream"; return false; }
    const size_t T = (size_t) chunk;
    m.T_max = chunk;
    m.borrowed = borrow != nullptr;
    bool ok = true;
    // one-time: events, the stager, the host buffers (for the largest chunk), the identity page table
    for (int i = 0; i < RING_MAX; ++i) {
        if (cudaEventCreateWithFlags(&m.copied[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (cudaEventCreateWithFlags(&m.used[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (cudaStreamCreateWithFlags(&m.dq, cudaStreamNonBlocking) != cudaSuccess) { err = "prefill: dequant stream"; return false; }
    for (int i = 0; i < DQ; ++i) {
        if (cudaEventCreateWithFlags(&m.dq_gu_ready[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&m.dq_d_ready[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&m.dq_free[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (!m.stager) {
        m.stager = std::make_unique<Stager>();
        m.stager->from = src;
        const int hw = (int) std::thread::hardware_concurrency();
        const char* stv = std::getenv("MAYA_STAGER_THREADS");   // D-5: the host copy threads of unpinned blobs
        if (!m.stager->init((size_t) MAXBLOB(), stv ? std::clamp(std::atoi(stv), 1, 32) : std::max(2, std::min(4, hw / 4))))
            ok = false;
    }
    m.steps_host.resize(T * strata::kernels::kStepCount);
    m.ids_host.resize(T * K); m.slot_host.resize(T * K); m.src_host.resize(T * K); m.cnt.resize(m.g->n_expert); m.off.resize(m.g->n_expert + 1);
    {
        const size_t need = 3 * T * K + (size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2));
        const char* gc = std::getenv("MAYA_GROUP_COPY");
        if (m.grp_n < need && !(gc && gc[0] == '1')) {
            if (m.grp_host) cudaFreeHost(m.grp_host);
            m.grp_host = m.grp_dev = nullptr;
            m.grp_n = m.grp_tk = 0;
            void *h = nullptr, *d = nullptr;
            if (cudaHostAlloc(&h, need * 4, cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) {
                m.grp_host = (int32_t*) h;
                m.grp_dev = (int32_t*) d;
                m.grp_n = need;
                m.grp_tk = T * K;
            } else {                              // the copies, as before
                if (h) cudaFreeHost(h);
                cudaGetLastError();
            }
        }
    }
    for (int b = 0; b < 2; ++b) {
        if (!m.ple_emb_host[b] &&
            cudaHostAlloc((void**) &m.ple_emb_host[b], (size_t) T * N * 4, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            m.ple_pageable[b].resize(T * N);          // pageable: the upload is staged before it returns
            m.ple_emb_host[b] = m.ple_pageable[b].data();
        }
        if (!m.ple_copied[b] && cudaEventCreateWithFlags(&m.ple_copied[b], cudaEventDisableTiming) != cudaSuccess)
            ok = false;
        m.ple_rows[b].resize(T * strata::kernels::PLE_N_HEADS);
    }
    if (ss.qsa_states[0].kv_mode == 1) {   // KV streaming: the staging pool's identity page table
        const int64_t pages = ss.qsa_states[0].n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &m.ident_table, ident.size() * 4) != cudaSuccess ||
            cudaMemcpy(m.ident_table, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
        else
            m.owned.push_back(m.ident_table);
    }
    if (!ok) { err = "prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens"; return false; }
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    {
        uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
        void* ws = o.take<uint8_t>(GEMM_WS, ok);
        if (!ok) { err = "prefill: GEMM scratch does not fit"; return false; }
        if (!m.gemm.init_external(stream, gs, GEMM_SCRATCH, ws, GEMM_WS, err)) return false;
    }
    if (!carve(T, &o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    return true;
}

// Every device buffer of a chunk of T tokens, from the Alloc `alloc` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.
bool Prefill::carve(size_t T, void* alloc) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    m.emb = o.take<float>(T * N, ok); m.R = o.take<float>(T * D, ok);
    m.xn = gr_unfused() ? o.take<float>(T * D, ok) : nullptr;   // F-1: not needed (gr_mix_r reads R)
    m.grs = o.take<float>(T * HC, ok);
    m.xn16 = o.take<uint16_t>(T * D, ok); m.lo = o.take<float>(T * LR, ok); m.lo16 = o.take<uint16_t>(T * LR, ok);
    m.gated = o.take<float>(T * D, ok); m.inj = o.take<float>(T * HC, ok);
    m.mixed = o.take<float>(T * N, ok); m.mixed_bf = o.take<uint16_t>(T * N, ok);
    m.mixed_h = o.take<uint16_t>(T * N, ok); m.bo = o.take<float>(T * N, ok);
    m.steps_dev = o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    m.cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[0].max_cells / s.idx_block + 2;
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const uint64_t region = std::max({gdn_set_bytes(T), qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch,
                                                                           m.attn_batch, s), moe_set_bytes(T, m.g->n_expert)});
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        m.region = base;
        m.region_bytes = region;
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        m.qkv = a.take<float>(T * C, ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * C, ok);
        m.y = a.take<float>(T * ZV, ok); m.y_h = a.take<uint16_t>(T * ZV, ok);
        m.gdn_wy_ws_bytes = gdn_wy_ws_bytes(T);
        m.gdn_wy_ws = a.take<uint8_t>(m.gdn_wy_ws_bytes, ok);
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        m.Kc = b.take<float>(T * 512, ok); m.Vc = b.take<float>(T * 512, ok); m.Qf = b.take<float>(T * 12288, ok);
        m.q = b.take<float>(T * ZV, ok); m.idx_raw = b.take<float>(T * 128, ok); m.q_idx = b.take<float>(T * 512, ok);
        m.attn = b.take<float>(T * ZV, ok); m.attn_h = b.take<uint16_t>(T * ZV, ok);
        m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
        m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        m.sel_tmp = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        m.attn_scratch = b.take<float>((size_t) m.attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        m.dense_ws = b.take<uint8_t>((size_t) strata::prefill::qsa_dense_workspace_bytes(T), ok);
        m.dense_ws_bytes = (size_t) strata::prefill::qsa_dense_workspace_bytes(T);
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan();
        m.Xs = mp.fallback ? c.take<uint16_t>(T * K * N, ok) : nullptr;
        m.GU = c.take<float>(T * K * 1280, ok);
        m.Hh = mp.fallback ? c.take<uint16_t>(T * K * 640, ok) : nullptr;
        m.Dm = c.take<float>(T * K * N, ok);
        if (mp.fallback && moe_batch_on()) {
            const size_t pcap = std::min<size_t>(T * K, (size_t) MOE_PAD_CAP);
            m.pad_cap = (int64_t) pcap;
            m.Xpad = c.take<uint16_t>(pcap * N, ok);
            m.Dmpad = c.take<float>(pcap * N, ok);
        } else {
            m.pad_cap = 0;
            m.Xpad = nullptr;
            m.Dmpad = nullptr;
        }
        m.sgate = c.take<float>(T * 640, ok); m.sup = c.take<float>(T * 640, ok); m.sh_h = c.take<uint16_t>(T * 640, ok);
        m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
        if (mp.any) {
            // the WMMA path keeps the activations FP16: no q8_1 row tables, and H is a view of xn16 (T * D uint16
            // >= T * K * 640 float).  The order and sizes must match moe_set_bytes exactly.
            const bool wmma = wmma_buffers();
            m.Xq = wmma ? nullptr : c.take<uint8_t>(mmq::q8_bytes((int64_t) (T * K), N), ok);
            m.H = wmma ? reinterpret_cast<float*>(m.xn16) : c.take<float>(T * K * 640, ok);
            m.Hq = wmma ? nullptr : c.take<uint8_t>(mmq::q8_bytes((int64_t) (T * K), 640), ok);
        }
        if (base == nullptr) ok = false;
    }
    if (mmq_plan().fallback && moe_batch_on()) {
        m.dq_buf = o.take<uint16_t>((size_t) MOE_BATCH * 1280 * 2560, ok);
        for (int i = 0; i < DQ; ++i) {
            m.dq_gu[i] = m.dq_buf + (size_t) i * 1280 * 2560;
            m.dq_d[i]  = m.dq_buf + (size_t) DQ * 1280 * 2560 + (size_t) i * 2560 * 640;
        }
    } else {
        m.dq_buf = nullptr;
        for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>(1280 * 2560, ok); m.dq_d[i] = o.take<uint16_t>(2560 * 640, ok); }
    }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        m.ids_identity = o.take<int32_t>(T * K + MMQ_IDS_PAD, ok);
        m.bounds_dev = o.take<int32_t>((size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2)), ok);
        m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    m.ring = ring_slots(T);
    for (int i = 0; i < m.ring; ++i) {
        m.stage_dev[i] = o.take<uint8_t>((size_t) MAXBLOB(), ok);
        m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
    }
    m.ple_emb = o.take<float>(T * N, ok);
    m.ple_norm = o.take<float>((size_t) strata::kernels::NG_HC_DIM, ok);
    take_stage(o, ss, s, m.stage, ok);
    m.T = (int64_t) T;
    return ok;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err) {
    Impl& m = *impl_;
    // A test hook: MAYA_PREALLOC_FAIL=<tokens> makes the layout of a chunk bigger than that fail, so the
    // recovery (the request is read again with a smaller chunk) can be checked.
    static const int64_t fail_above = [] {
        const char* v = std::getenv("MAYA_PREALLOC_FAIL");
        return v ? std::atoll(v) : 0;
    }();
    if (fail_above > 0 && chunk > fail_above) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (!ok || !carve((size_t) chunk, &o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }

bool Prefill::draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                       std::string& err) {
    Impl& m = *impl_;
    // OFF BY DEFAULT, and that is the finding, not a preference: this batched pass computes the draft layer's K/V
    // from its own Q8_0/FP16 products, and measured on a 4095-token prompt it writes garbage - the drafter's pool
    // comes out as one repeated fp16 pattern (0x7e00) and its attention then has no history at all, so its draft is
    // never right and the acceptance is 0 of N for every window.  With this off the drafter falls back to its own
    // MtpDrafter::prefill and the pool holds real K/V (k_pool ad4b 333d 2f3c c277), the attention output becomes
    // non-zero (0.1421 1.11) and the whole attention path is alive.  MAYA_MTP_BATCH=1 opts back in.
    static const bool off = [] { const char* v = std::getenv("MAYA_MTP_BATCH"); return v == nullptr || v[0] != '1'; }();
    core::QsaState& st = mtp.kv_state_rw();
    if (off || n <= 0 || m.g == nullptr || m.region == nullptr || st.kv_mode != 0 || st.kv_hybrid ||
        mtp.device() != m.device) {
        if (std::getenv("MAYA_MTP_WHY") != nullptr)
            std::fprintf(stderr, "draft_kv decline: off %d n %lld g %d region %d kv_mode %d hybrid %d dev %d/%d\n",
                         (int) off, (long long) n, (int) (m.g != nullptr), (int) (m.region != nullptr), (int) st.kv_mode,
                         (int) st.kv_hybrid, mtp.device(), m.device);
        return false;
    }
    const auto t0 = Clock::now();
    const core::ModelGeometry& g = *m.g;
    const int64_t Nn = g.n_embd, HCN = g.hc * g.n_embd, KV = g.n_head_kv * g.head_dim;
    constexpr int kQ8_0 = 8;   // GGML_TYPE_Q8_0
    const float* w_ne = mtp.tensor_f32("pre_fc_norm_embedding.weight");
    const void* w_fe = mtp.tensor_q8("fc_embedding.weight");
    const float* w_nh = mtp.tensor_f32("pre_fc_norm_hidden.weight");
    const void* w_fh = mtp.tensor_q8("fc_hidden.weight");
    const float* w_hn = mtp.tensor_f32("attn_hyper_connection.hc_norm.weight");
    const uint16_t* w_dn = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_down.weight");
    const uint16_t* w_up = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_up.weight");
    const void* w_k = mtp.tensor_q8("self_attn.k_proj.weight");
    const void* w_v = mtp.tensor_q8("self_attn.v_proj.weight");
    const float* w_kn = mtp.tensor_f32("self_attn.k_norm.weight");
    if (!w_ne || !w_fe || !w_nh || !w_fh || !w_hn || !w_dn || !w_up || !w_k || !w_v || !w_kn) return false;
    const core::NativeEmbed* nemb = core::native_embed();
    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (!nemb && (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                  (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        return false;
    // the cells the drafter's window can still reach
    const int64_t r0 = std::max<int64_t>(0, mtp.first_needed() - cell0);
    if (std::getenv("MAYA_MTP_WHY") != nullptr)
        std::fprintf(stderr, "draft_kv enter: n %lld cell0 %lld first_needed %lld r0 %lld\n", (long long) n,
                     (long long) cell0, (long long) mtp.first_needed(), (long long) r0);
    if (r0 >= n) {
        if (std::getenv("MAYA_MTP_WHY") != nullptr) std::fprintf(stderr, "draft_kv: nothing to do, returning true\n");
        return true;
    }
    // per row: emb/e2 (N), en16 (N half), hn/h2/Rm/gated (HCN), hn16/xn16 (HCN half), lo (LR) + lo16, grs, mixed (N) +
    // mixed_h, K and V (KV each), the token id
    // E-9: the drafter's Q8_0 matrices through Q8_1 x Q8_0 MMQ - its own pass's integer dot products (mmvq), so
    // its K/V stay close to what the drafter computes itself; MAYA_MTP_BATCH_F16=1: FP16 GEMMs (the A/B)
    static const bool f16_only = [] { const char* v = std::getenv("MAYA_MTP_BATCH_F16"); return v && v[0] == '1'; }();
    const bool q8 = !f16_only && mmq::built() && mmq::supported(kQ8_0);
    const uint64_t per_row = 4 * (2 * Nn + 4 * HCN + LR + HC + Nn + 2 * KV + 1) + 2 * (Nn + 2 * HCN + LR + Nn) + 64 +
                             (q8 ? (uint64_t) mmq::q8_bytes(g.hc, Nn) + 4 * g.hc : 0);
    const int64_t B = std::min<int64_t>(n - r0, (int64_t) (m.region_bytes / per_row) & ~(int64_t) 63);
    if (std::getenv("MAYA_MTP_WHY") != nullptr)
        std::fprintf(stderr, "draft_kv: B %lld (region %zu bytes, per row %llu)\n", (long long) B, (size_t) m.region_bytes,
                     (unsigned long long) per_row);
    if (B < 64) return false;
    uint8_t* q = m.region;
    auto carve = [&](size_t bytes) { void* p = q; q += (bytes + 255) & ~(size_t) 255; return p; };
    float* emb = (float*) carve((size_t) B * Nn * 4);
    float* e2 = (float*) carve((size_t) B * Nn * 4);
    uint16_t* en16 = (uint16_t*) carve((size_t) B * Nn * 2);
    float* hn = (float*) carve((size_t) B * HCN * 4);
    float* h2 = (float*) carve((size_t) B * HCN * 4);
    float* Rm = (float*) carve((size_t) B * HCN * 4);
    float* gated = (float*) carve((size_t) B * HCN * 4);
    uint16_t* hn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    uint16_t* xn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    float* lo = (float*) carve((size_t) B * LR * 4);
    uint16_t* lo16 = (uint16_t*) carve((size_t) B * LR * 2);
    float* grs = (float*) carve((size_t) B * HC * 4);
    float* mixed = (float*) carve((size_t) B * Nn * 4);
    uint16_t* mixed_h = (uint16_t*) carve((size_t) B * Nn * 2);
    float* Kc = (float*) carve((size_t) B * KV * 4);
    float* Vc = (float*) carve((size_t) B * KV * 4);
    int32_t* tok = (int32_t*) carve((size_t) B * 4);
    void* xq = q8 ? carve(mmq::q8_bytes(B * g.hc, Nn)) : nullptr;
    int32_t* ident = q8 ? (int32_t*) carve((size_t) B * g.hc * 4) : nullptr;
    int32_t* bnd = q8 ? (int32_t*) carve(16) : nullptr;
    if ((uint64_t) (q - m.region) > m.region_bytes) return false;
    if (!mtp.idle(err)) return false;   // the drafter's own stream (its graph uploads) before this writes its K/V
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    std::vector<int32_t> tk((size_t) B);
    if (q8) {
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
        mmq::iota(ident, B * g.hc, m.cs);
    }
    // y[rows, n_out] = x[rows, k] . w^T for a Q8_0 matrix: MMQ from the FP32 rows (bounds slot 0: rows, 1: rows*hc)
    auto proj = [&](const float* x, const uint16_t* x16, const void* w, float* y, int64_t rows, int64_t n_out,
                    int64_t k, int slot) {
        if (!q8) { m.gemm.native(x16, kQ8_0, w, y, rows, n_out, k); return; }
        mmq::quantize(x, nullptr, xq, kQ8_0, k, k, rows, m.cs);
        mmq::Product p;
        p.w = w; p.type = kQ8_0; p.w_rows = n_out; p.w_cols = k; p.expert_bytes = mmq::matrix_bytes(kQ8_0, n_out, k);
        p.n = 1; p.xq = xq; p.bounds = bnd + 2 * slot; p.ids = ident; p.total_rows = rows; p.max_rows = rows;
        p.dst = y; p.ld_dst = n_out;
        m.mmq_ctx->run(p, m.cs);
    };
    for (int64_t b0 = r0; b0 < n; b0 += B) {
        const int64_t nb = std::min(B, n - b0), c0 = cell0 + b0;
        for (int64_t i = 0; i < nb; ++i) tk[(size_t) i] = next_tokens[b0 + i];
        const int32_t bh[4] = {0, (int32_t) nb, 0, (int32_t) (nb * g.hc)};
        if (q8 && cudaMemcpyAsync(bnd, bh, sizeof bh, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            err = "prefill: the draft bounds' upload failed";
            return false;
        }
        if (cudaMemcpyAsync(tok, tk.data(), (size_t) nb * 4, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            err = "prefill: the draft tokens' upload failed";
            return false;
        }
        // the input branches: the next token's embedding, and this cell's final residual rows
        if (nemb) {
            nemb->gather_dev(tok, nb, emb, m.cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            strata::kernels::embedding_gather_dev(codes, scales, offsets, tok, (int) nb, wemb->ne0, wemb->code_bits,
                                                  wemb->code_bias, wemb->group_elems,
                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), emb, m.cs);
        }
        rms_rows(emb, w_ne, nb, Nn, Nn, EPS, m.cs);
        if (!q8) to_f16(emb, en16, nb * Nn, m.cs);
        proj(emb, en16, w_fe, e2, nb, Nn, Nn, 0);
        cudaMemcpyAsync(hn, R_rows + (size_t) b0 * HCN, (size_t) nb * HCN * 4, cudaMemcpyDeviceToDevice, m.cs);
        rms_rows(hn, w_nh, nb, HCN, HCN, EPS, m.cs);
        if (!q8) to_f16(hn, hn16, nb * HCN, m.cs);
        proj(hn, hn16, w_fh, h2, nb * g.hc, Nn, Nn, 1);   // every stream through fc_hidden
        strata::kernels::add_streams_broadcast(h2, e2, Rm, Nn, (int) g.hc, (int) nb, m.cs);
        // the attention hyper-connection's read (its mixed input only: this pass writes nothing back)
        gr_norm_rs(Rm, w_hn, EPS, grs, xn16, nb, m.cs);
        m.gemm.bf16(xn16, w_dn, lo, nb, LR, HCN);
        gr_silu(lo, lo16, nb, m.cs);
        m.gemm.bf16(lo16, w_up, gated, nb, HCN, LR);
        gr_mix_r(Rm, grs, w_hn, gated, mixed, nullptr, nb, m.cs, mixed_h);
        // K and V into the drafter's cache, as the prompt path's QSA layers append theirs
        proj(mixed, mixed_h, w_k, Kc, nb, KV, Nn, 0);
        proj(mixed, mixed_h, w_v, Vc, nb, KV, Nn, 0);
        rms_rows(Kc, w_kn, nb * g.n_head_kv, g.head_dim, g.head_dim, EPS, m.cs);
        rope(Kc, nb, g.n_head_kv, g.head_dim, KV, c0, (float) strata::kernels::qsa_freq_base(), m.cs);
        if (st.kv_q4) {
            strata::kernels::fwht256_inplace_cuda(Kc, nb * g.n_head_kv, m.cs);
            strata::kernels::fwht256_inplace_cuda(Vc, nb * g.n_head_kv, m.cs);
            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
        } else {
            kv_append(Kc, Vc, nb, c0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host);
        }
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: the draft layer's K/V: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (std::getenv("MAYA_MTP_WHY") != nullptr) {   // (diagnostic) did the append land in the pool the attention reads?
        uint16_t k0[4] = {0, 0, 0, 0};
        if (st.k_pool != nullptr && cudaMemcpy(k0, st.k_pool, sizeof k0, cudaMemcpyDeviceToHost) == cudaSuccess)
            std::fprintf(stderr, "draft_kv wrote: k_pool[0..3] %04x %04x %04x %04x (pool %p, kv_int8 %d)\n", k0[0], k0[1],
                         k0[2], k0[3], (void*) st.k_pool, (int) st.kv_int8);
        std::fflush(stderr);
    }
    mtp.ms_prefill += ms_since(t0);
    return true;
}
void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
double Prefill::pinned_share() { return g_pinned_share; }

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk) {
    // the same allocation sequence as `init`, counted
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    f(T * N); f(T * D); f(T * D); o.take<uint16_t>(T * D, ok); f(T * LR); o.take<uint16_t>(T * LR, ok);
    f(T * D); f(T * HC); f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok); f(T * N);
    o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = ss.qsa_states[0].max_cells / s.idx_block + 2;
    o.take<uint8_t>((size_t) std::max({gdn_set_bytes(T), qsa_set_bytes(T, cap, max_blocks, 256, 32, s),
                                       moe_set_bytes(T, g.n_expert)}), ok);
    if (mmq_plan().fallback && moe_batch_on()) {
        o.take<uint16_t>((size_t) MOE_BATCH * 1280 * 2560, ok);
    } else {
        for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(1280 * 2560, ok); o.take<uint16_t>(2560 * 640, ok); }
    }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        o.take<int32_t>(T * K + MMQ_IDS_PAD, ok);
        o.take<int32_t>((size_t) (2 * (g.n_expert + g.n_expert / MMQ_GROUP + 2)), ok);
        o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
    }
    for (int i = 0; i < ring_slots(T); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    f(T * N);
    f((size_t) strata::kernels::NG_HC_DIM);
    strata::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, ok);
    return o.used + (8u << 20);   // alignment slack
}

namespace {

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (run with --native)"; return false; }
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy = 0) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    return true;
}

}  // namespace

namespace {
// MAYA_PREFILL_TIMING=1: the prompt path's GPU time by phase.  Events are recorded on the compute stream in order;
// the time between two consecutive marks is charged to the phase of the first, so a gap where the GPU waits (for the
// host's expert grouping, or for an expert's copy) lands on the phase that was waiting.  Events are reused: the marks
// are folded at every MoE layer's host sync, after which all of them have completed.
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaQ, kPfQsaIdxProj, kPfQsaNorm, kPfQsaNormK, kPfQsaSplit,
               kPfQsaNormQ, kPfQsaQRope, kPfQsaIdx, kPfQsaSel, kPfQsaSelTopk, kPfQsaAttn, kPfQsaOut, kPfRouter, kPfHostGroup,
               kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut,
               // the chunk's bookkeeping, split out of "embed+steps" (which used to hold the hand-off wait too): the
               // tokens' embedding, the PLE rows' read + upload, the QSA step table, the expert stream plan, the
               // layer split's hand-off (D2H + the wait for the next stage's previous chunk), and the drain at the
               // end of a prompt; "chunk end" is the issuer's join and the last combine before the hand-off.
               // "wait copy gpu": the streamed walk's two waits split: host (for the issuer thread) and GPU (for the
               // copy of the expert's blob on the copy stream).
               kPfPleWait, kPfSteps, kPfPlan, kPfHandoff, kPfDrain, kPfChunkEnd, kPfWaitCopyGpu,
               kPfCount };
const char* const kPfNames[kPfCount] = {"embed", "hc read", "gdn", "qsa proj k", "qsa proj v", "qsa proj q", "qsa proj idx",
                                        "qsa norm k", "qsa split q", "qsa norm q", "qsa rope q", "qsa indexer", "qsa sel scores",
                                        "qsa sel topk", "qsa attn", "qsa out", "router+shared", "host grouping", "gather", "wait copy",
                                        "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj", "ple wait", "steps", "plan", "handoff",
                                        "drain", "chunk end", "wait copy gpu"};
struct PfTimer {
    bool on = std::getenv("MAYA_PREFILL_TIMING") != nullptr;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPfCount] = {};
    void mark(int phase, cudaStream_t s) {
        if (!on) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        cudaEventRecord(ev[used], s);
        ++used;
    }
    // every recorded mark has completed (the stream was synchronized): charge the gaps, keep the last mark
    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PfTimer() {
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
    }
};
}  // namespace

// Waits for every chunk this stage handed on, then for the stages after it (their own hand-offs), in the order of the
// chain: a stage launches its next hand-off only from its own task, which is finished by the time it is waited for.
// Everything has finished before the first result is read, so a task's exception (rethrown by `get`) leaves no thread
// running.  false with `err` when one of them failed.
bool Prefill::drain_pipe(std::string& err) {
    for (Prefill* p = this; p != nullptr; p = p->next_)
        if (p->impl_->next_run.valid()) p->impl_->next_run.wait();
    bool ok = true;
    for (Prefill* p = this; p != nullptr; p = p->next_)
        if (p->impl_->next_run.valid() && !p->impl_->next_run.get() && ok) {
            ok = false;
            err = p->impl_->next_err;
        }
    return ok;
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_, LE = stage_le_;
    // The next stage reads chunk c on a thread while this one reads chunk c + 1.  The first stage of the chain (the
    // one `run` is called on from outside) waits for all of them before it returns, an early return too, before
    // anything they read goes away; a later stage, called once per chunk by the one before it, returns as soon as it
    // has handed its chunk on.
    std::string& next_err = m.next_err;
    std::future<bool>& next_run = m.next_run;
    int& hand_buf = m.hand_buf;
    struct PipeEnd {
        Prefill* p;
        ~PipeEnd() {
            if (p != nullptr) {
                try {
                    std::string e;
                    p->drain_pipe(e);
                } catch (...) {   // (a task's exception: the caller is already leaving this call)
                }
            }
        }
    } pipe_end{hand_in_ == nullptr ? this : nullptr};
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;   // MAYA_PREFILL_TIMING: the host's share
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    PfTimer pt;
    const cudaStream_t cs = (cudaStream_t) m.cs;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K + (int64_t) MMQ_IDS_PAD, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    const bool ple_on = ss.ple.ready() && LB <= 1 && 1 < LE;
    // the PLE block batched over the chunk: the pinned postops and a BF16 or GGUF-native key (else token by token);
    // MAYA_PLE_BATCH=0 keeps the per-token block (the A/B)
    static const bool ple_batch_env = [] {
        const char* v = std::getenv("MAYA_PLE_BATCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * strata::kernels::NG_HC_DIM + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    // A chunk's size: m.T, except the two ends of a prompt when asked for.  A bigger chunk lowers the per-token
    // cost (every chunk dequantizes and streams the experts it routes once), but a split pipeline pays its first
    // chunk (only the first stage runs it) and its last chunk (the other stage runs it alone after the first one
    // is done): a small first chunk shortens the fill, a small last chunk shortens the drain.
    // MAYA_PREFILL_FIRST=<tokens> / MAYA_PREFILL_TAIL=<tokens> (off: 0, the default; both clamped to m.T).
    // A later stage is handed chunks by the stage before it and reads each as one chunk: no schedule of its own.
    int64_t pf_first = 0, pf_tail = 0;
    if (hand_in_ == nullptr) {
        if (const char* v = std::getenv("MAYA_PREFILL_FIRST")) pf_first = std::max<int64_t>(0, std::atoll(v));
        if (const char* v = std::getenv("MAYA_PREFILL_TAIL")) pf_tail = std::max<int64_t>(0, std::atoll(v));
        pf_first = std::min(pf_first, m.T);
        pf_tail = std::min(pf_tail, m.T);
    }
    const int64_t kMinSplit = 256;
    // MAYA_PREFILL_TAILSPLIT=1 (A/B, off by default): the tail that would be one chunk larger than m.T - i.e. the
    // last two chunks - is split into two halves (the penultimate 52%, the last 48%) instead of the natural
    // (m.T, rem - m.T): a stage split pays the last chunks time on the second stage alone, so the pipelines
    // tail is one card-1 chunk minus how much the last chunk overlaps it; two balanced end chunks cut that wait.
    int64_t pf_tailsplit = 0;
    if (hand_in_ == nullptr && std::getenv("MAYA_PREFILL_TAILSPLIT") != nullptr)
        pf_tailsplit = std::max<int64_t>(1, std::atoll(std::getenv("MAYA_PREFILL_TAILSPLIT")));
    auto chunk_len = [&](int64_t at) -> int64_t {
        const int64_t rem = n - at;
        if (rem <= 0) return 0;
        if (at == 0 && pf_first > 0 && pf_first < rem) return std::min<int64_t>(pf_first, m.T);
        if (pf_tail > 0 && rem > pf_tail && rem - pf_tail >= kMinSplit) return std::min<int64_t>(m.T, rem - pf_tail);
        if (pf_tailsplit > 0 && rem > m.T && rem <= 2 * m.T && rem >= 2 * kMinSplit) {
            int64_t last = rem * 47 / 100;
            last = (last + 64) / 128 * 128;                 // the last chunk, a multiple of 128 tokens
            if (last < kMinSplit) last = kMinSplit;
            if (last >= rem - kMinSplit) last = rem / 2;
            return rem - last;                             // the penultimate chunk; the next call returns `last`
        }
        return std::min<int64_t>(m.T, rem);
    };
    const int32_t prev0[2] = {prev[0], prev[1]};
    auto ple_gather = [&m, &ss, tokens, n, prev0, &chunk_len](int64_t c0, int buf, std::string& e) -> bool {
        const int64_t T = chunk_len(c0);
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            strata::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts,
                                        m.ple_rows[buf].data() + t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;
    // MAYA_PREFILL_TIMING diagnostics of the streamed expert walk: the issuer thread's waits (ring gate, host copy,
    // DMA issue) and the consumer thread's wait for the issuer
    double stream_gate_ms = 0, stream_stager_ms = 0, stream_api_ms = 0, host_wait_issue_ms = 0;
    long long stream_entries = 0, host_wait_issue_n = 0;
    // the streamed expert plan (built once per prompt; see the comment at its build)
    struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; };
    std::vector<StreamEntry> stream_seq;
    std::vector<size_t> stream_start;
    std::vector<Stager::Job> stream_jobs;
    bool stream_planned = false;

    int64_t last_T = 0;
    for (int64_t c0 = 0; c0 < n; ) {
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        if (std::getenv("MAYA_TRACE")) { std::fprintf(stderr, "maya trace: prompt chunk %lld of %lld\n", (long long) c0, (long long) n); std::fflush(stderr); }
        const int64_t T = chunk_len(c0), p0 = pos0 + c0;
        last_T = T;
        ++stats_.chunks;
        pt.mark(kPfStart, cs);
        const auto tsetup = Clock::now();
        // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
        // previous stage handed on
        if (hand_in_ != nullptr) {
            if (cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs) !=
                cudaSuccess) {
                err = "prefill: the layer split's hand-off upload failed";
                return false;
            }
        }
        // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
        // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
        bool batched = hand_in_ == nullptr && m.tok_dev != nullptr;
        const core::NativeEmbed* nemb = core::native_embed();
        const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
        if (batched && nemb == nullptr &&
            (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
             (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
            batched = false;
        for (int64_t t = 0; batched && t < T; ++t) {
            const int64_t tok = tokens[c0 + t];
            if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
            else m.tok_host[(size_t) t] = (int32_t) tok;
        }
        if (batched) {
            if (cudaMemcpyAsync(m.tok_dev, m.tok_host.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice,
                                m.cs) != cudaSuccess) {
                err = "prefill: the token id upload failed";
                return false;
            }
            if (nemb) {
                nemb->gather_dev(m.tok_dev, T, m.emb, m.cs);
            } else {
                const auto* codes = (const uint8_t*) wemb->data;
                const auto* scales = (const float*) (codes + wemb->codes_bytes);
                const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                       : nullptr;
                strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                      wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                      (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, m.cs);
            }
        }
        for (int64_t t = 0; hand_in_ == nullptr && !batched && t < T; ++t) {
            const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
            if (row) {
                if (cudaMemcpyAsync(m.emb + t * N, row, (size_t) N * 4, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                    err = "prefill: the image embedding upload failed";
                    return false;
                }
            } else if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) {
                return false;
            }
        }
        if (hand_in_ == nullptr) gr_broadcast(m.emb, m.R, T, m.cs);
        pt.mark(kPfPleWait, cs);
        // ---- the PLE rows of the whole chunk, one batched SSD request (read ahead on a thread, see ple_gather):
        // the first chunk's read is started here; a later chunk's was started at this one's PLE block (ple_load).
        // Neither is waited for here: the wait and the upload happen at the PLE block of layer 1, after layer 0.
        if (ple_on && !ple_next.valid()) {
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c0, b = ple_buf] {
                return ple_gather(c0, b, ple_next_err);
            });
        }
        pt.mark(kPfSteps, cs);
        for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
        // ---- the QSA step records of every position in the chunk
        for (int64_t t = 0; t < T; ++t) strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
        cudaMemcpyAsync(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount * 4,
                        cudaMemcpyHostToDevice, m.cs);
        pt.mark(kPfPlan, cs);

        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < LB; ++l) (core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const strata::kernels::cpu::ExpertLayout& lay0 = strata::kernels::cpu::expert_layout();
        const bool stream_all = m.ring > STAGE && T >= STREAM_ALL_MIN && m.src != nullptr;
        size_t issued = 0, consumed = 0;
        if (stream_all) {
            // the stage's non-resident experts do not change within a prompt (the cache is refilled after it, and
            // the source's blobs are stable): the stream plan is built once, not per chunk - building it cost
            // ~30-40 ms of host time per chunk and per stage (the "plan" phase of MAYA_PREFILL_TIMING).
            if (!stream_planned) {
                stream_start.assign((size_t) g.n_layers + 1, 0);
                for (int64_t l = LB; l < LE; ++l) {
                    stream_start[(size_t) l] = stream_seq.size();
                    for (int32_t e = 0; e < m.g->n_expert; ++e) {
                        if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                        // (an expert a staging source assembles on demand has no lasting pointer: the stager copies it)
                        const bool lasting = m.src->stable(l, e);
                        const uint8_t* b = lasting ? m.src->blob(l, e) : nullptr;
                        if (lasting && !b) { err = "prefill: expert source has no blob"; return false; }
                        int job = -1;
                        if (!lasting || !m.src->pinned(l, e)) {
                            job = (int) stream_jobs.size();
                            stream_jobs.push_back({b, (size_t) lay0.blob_bytes(l), (int32_t) l, e});
                        }
                        stream_seq.push_back({(int32_t) l, e, b, job});
                    }
                }
                for (int64_t l = LE; l <= g.n_layers; ++l) stream_start[(size_t) l] = stream_seq.size();
                stream_planned = true;
            }
            m.stager->start(std::vector<Stager::Job>(stream_jobs));
        }
        const std::vector<StreamEntry>& seq = stream_seq;
        const std::vector<size_t>& seq_start = stream_start;
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } chunk_stager_done{stream_all ? m.stager.get() : nullptr};
        auto issue_until = [&](size_t limit) {
            limit = std::min(limit, seq.size());
            while (issued < limit) {
                const StreamEntry& en = seq[issued];
                const int sl = (int) (issued % (size_t) m.ring);
                const auto th = Clock::now();
                const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);
                if (en.job < 0) {
                    cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                    ++stats_.experts_dma;
                } else {
                    const uint8_t* hb = m.stager->wait(en.job);
                    cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                    m.stager->issued_one(en.job, m.copy);
                }
                cudaEventRecord(m.copied[sl], m.copy);
                m.stage_live[sl] = true;
                stats_.ms_experts_host += ms_since(th);
                ++stats_.experts_streamed;
                ++issued;
            }
        };
        // D-5: the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
        // behind a host copy of an unpinned blob (that wait left the GPU idle: the 'wait copy' / 'dequant' time of the
        // i-quant prompts).  The same copies in the same order into the same slots, and a slot is refilled only once
        // the compute stream has recorded that it is done with it: the same results.  MAYA_PREFILL_ISSUER=0: inline.
        static const bool issuer_on = [] {
            const char* v = std::getenv("MAYA_PREFILL_ISSUER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        std::atomic<size_t> a_issued{0}, a_consumed{0};
        std::atomic<bool> a_stop{false};
        double iss_ms = 0;
        int64_t iss_streamed = 0, iss_dma = 0;
        std::thread issuer;
        struct IssuerJoin {
            std::atomic<bool>* stop;
            std::thread* t;
            ~IssuerJoin() { if (t->joinable()) { stop->store(true); t->join(); } }
        } issuer_join{&a_stop, &issuer};
        const bool threaded_issue = stream_all && issuer_on;
        if (threaded_issue) {
            issuer = std::thread([&] {
                const core::OnDevice od(m.device);
                for (size_t idx = 0; idx < seq.size(); ++idx) {
                    const auto tg = Clock::now();
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                    stream_gate_ms += ms_since(tg);
                    const StreamEntry& en = seq[idx];
                    const int sl = (int) (idx % (size_t) m.ring);
                    const auto th = Clock::now();
                    const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                    double stager_this = 0;
                    if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);
                    if (en.job < 0) {
                        cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                        ++iss_dma;
                    } else {
                        const auto tw = Clock::now();
                        const uint8_t* hb = m.stager->wait(en.job);
                        stager_this = ms_since(tw);
                        stream_stager_ms += stager_this;
                        cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                        m.stager->issued_one(en.job, m.copy);
                    }
                    cudaEventRecord(m.copied[sl], m.copy);
                    m.stage_live[sl] = true;
                    const double el = ms_since(th);
                    iss_ms += el;
                    stream_api_ms += el - stager_this;
                    ++iss_streamed;
                    a_issued.store(idx + 1, std::memory_order_release);
                }
            });
            stream_entries += (long long) seq.size();
        } else if (stream_all) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) return;
            const auto tw = Clock::now();
            while (a_issued.load(std::memory_order_acquire) <= k) std::this_thread::yield();
            const double el = ms_since(tw);
            if (el > 0.01) { host_wait_issue_ms += el; ++host_wait_issue_n; }
        };
        auto give_back = [&](size_t upto) {
            if (threaded_issue) a_consumed.store(upto, std::memory_order_release);
            else issue_until(upto + (size_t) m.ring);
        };
        host_setup_ms += ms_since(tsetup);
        pt.mark(kPfHc, cs);    // the plan is ready; the first layer's weights are looked up next (the gap is tiny)
        bool normed = false;   // F-2: the previous half's write already normed R for this half (grs, xn16)
        // The rows of this chunk: wait for their read (started at the chunk's start, or at the previous chunk's PLE
        // block), upload them on the compute stream (behind layer 0's kernels, already queued), and start the
        // next chunk's read into the other buffer.  Called once, at the PLE block of layer 1.
        auto ple_load = [&]() -> bool {
            if (!ple_next.get()) { err = ple_next_err; return false; }
            cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cudaMemcpyHostToDevice, m.cs);
            cudaEventRecord(m.ple_copied[ple_buf], m.cs);
            if (c0 + T < n) {
                cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]);   // the other buffer's upload (a chunk ago) is done
                ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = c0 + T, b = ple_buf ^ 1] {
                    return ple_gather(c1, b, ple_next_err);
                });
            }
            ple_buf ^= 1;
            return true;
        };
        const bool deq_ov = deq_overlap_on() && m.dq != nullptr;
        int64_t dq_seq = 0;   // experts dequantized in this chunk (the DQ-slot sequence)
        for (int64_t l = LB; l < LE; ++l) {
            core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
            const core::LayerView v(*m.wt, l);
            // ---- the PLE block at layer 1
            if (l == 1 && ple_on) {
                // the rows of this chunk: the wait for their read, the upload, the next chunk's read (ple_load)
                pt.mark(kPfPleWait, cs);
                const auto tp = Clock::now();
                if (!ple_load()) return false;
                pt.mark(kPfPle, cs);
                if (ple_batch) {
                    // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
                    // projections as GEMMs (a token at a time they re-read ~52 MB of BF16 key per token on the IQ
                    // files), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
                    const strata::kernels::PleWeights& pw = ss.ple.w;
                    constexpr int64_t HD = strata::kernels::NG_HC_DIM;
                    const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * 2 + 4096;
                    const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
                    for (int64_t s0 = 0; s0 < T; s0 += SB) {
                        const int64_t nb = std::min(SB, T - s0);
                        uint8_t* q = m.region;
                        auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
                        float* key = carve_f((size_t) nb * HD);
                        float* qn = carve_f((size_t) nb * HD);
                        float* gated = carve_f((size_t) nb * HD);
                        float* val = carve_f((size_t) nb * N);
                        float* gate = carve_f((size_t) nb * 4);
                        uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
                        const float* emb = m.ple_emb + s0 * N;
                        if (pw.key_bf16 != nullptr) {
                            to_bf16(emb, e16, nb * N, m.cs);
                            m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                        } else {
                            to_f16(emb, e16, nb * N, m.cs);
                            m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                            to_bf16(emb, e16, nb * N, m.cs);
                        }
                        m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
                        try {
                            strata::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ss.ple.hist, pw, qn, gated,
                                                                      gate, (int) nb, m.cs);
                        } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    }
                } else {
                    for (int64_t t = 0; t < T; ++t) {
                        strata::kernels::PleOut po;
                        po.normalized = m.ple_norm;
                        po.result = m.R + t * D;
                        try {
                            strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ss.ple.hist, ss.ple.w, po,
                                                       ss.ple.scratch, m.cs);
                        } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                        strata::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, m.cs);
                    }
                }
                stats_.ms_ple += ms_since(tp);
            }
            auto pfchk = [&](const char* what, const float* d, int64_t n) {   // (diagnostic) MAYA_PF_DBG=1: layer 0, step by step
                static int prints = 0;
                if (std::getenv("MAYA_PF_DBG") == nullptr || l != 0 || prints > 16) return;
                ++prints;
                cudaStreamSynchronize(m.cs);
                const int64_t take = std::min<int64_t>(n, 1 << 22);
                std::vector<float> h((size_t) take);
                if (cudaMemcpy(h.data(), d, (size_t) take * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    std::fprintf(stderr, "pf dbg L0: %s: read failed: %s\n", what, cudaGetErrorString(cudaGetLastError())); return;
                }
                int64_t bad = 0; double mx = 0, sum = 0;
                for (float v : h) { if (!std::isfinite(v)) ++bad; else { const double a = std::fabs((double) v); mx = std::max(mx, a); sum += a; } }
                std::fprintf(stderr, "pf dbg L0: %-16s nonfinite %lld of %lld, max|.| %.4g, mean|.| %.4g, first %.4g %.4g %.4g %.4g\n", what, (long long) bad,
                             (long long) take, mx, sum / (double) take, (double) h[0], (double) h[1], (double) h[2], (double) h[3]);
                std::fflush(stderr);
            };
            for (int half = 0; half < 2; ++half) {
                // ---- the hyper-connection read of this half
                const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                  su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                      *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
                pt.mark(kPfHc, cs);
                // MAYA_HC_TIMING: per-op GPU time of one hyper-connection half (norm_rs, down, silu, up, inj, mix_r),
                // averaged over every 48 halves (one card's 24 layers).
                static const bool hc_dbg = std::getenv("MAYA_HC_TIMING") != nullptr;
                static thread_local double hc_acc[8] = {};
                static thread_local int hc_n = 0;
                cudaEvent_t hev[8];
                int hn = 0;
                if (hc_dbg) {
                    for (int i = 0; i < 8; ++i) cudaEventCreate(&hev[i]);
                    cudaEventRecord(hev[hn++], m.cs);
                }
                if (gr_unfused()) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, m.cs);
                else if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs);
                normed = false;
                if (hc_dbg) cudaEventRecord(hev[hn++], m.cs);
                if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err)) return false;
                if (hc_dbg) cudaEventRecord(hev[hn++], m.cs);
                gr_silu(m.lo, m.lo16, T, m.cs);
                if (hc_dbg) cudaEventRecord(hev[hn++], m.cs);
                if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err)) return false;
                if (hc_dbg) cudaEventRecord(hev[hn++], m.cs);
                // Inject: Y[T,4] = bf16(X[T,D]) . bf16(W[4,D])^T.  The one-pass kernel reads X (105 MB) once and
                // runs in 0.36 ms vs 0.87 ms for the BF16 GEMM (N=4); accumulation order differs, measured on the
                // 32K prompt (128-token stream identical) and ppl 7.061 -> 7.066 (+0.005, gate +/-0.02).
                // MAYA_HC_INJECT_GEMM=1: the cublas BF16 GEMM (A/B).
                static const bool inj_gemm = std::getenv("MAYA_HC_INJECT_GEMM") != nullptr;
                if (!inj_gemm) {
                    strata::prefill::gr_inject_bf16(m.xn16, (const uint16_t*) wi->data, m.inj, T, m.cs);
                } else if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err)) {
                    return false;
                }
                if (hc_dbg) cudaEventRecord(hev[hn++], m.cs);
                if (gr_unfused()) gr_mix(m.xn, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h);
                else {
                    // m.mixed (FP32) is only read by the MMQ activation quantizer and by the pfchk debug probe;
                    // with the FP16/MMQ-off path nothing reads it, so skip its 52 MB write (the bf16 and fp16
                    // images are always written).
                    static const bool keep_mixed = mmq_plan().any || std::getenv("MAYA_PF_CHECK") != nullptr;
                    gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, keep_mixed ? m.mixed : nullptr, m.mixed_bf, T,
                             m.cs, m.mixed_h);
                }
                if (hc_dbg) {
                    cudaEventRecord(hev[hn++], m.cs);
                    cudaEventSynchronize(hev[hn - 1]);
                    const int nops = hn - 1;
                    for (int i = 0; i < nops; ++i) {
                        float t = 0;
                        cudaEventElapsedTime(&t, hev[i], hev[i + 1]);
                        hc_acc[i] += t;
                    }
                    ++hc_n;
                    if (hc_n % 48 == 0) {
                        std::fprintf(stderr, "mayahc: %d halves avg ms: norm %.2f down %.2f silu %.2f up %.2f inj %.2f "
                                             "mix %.2f total %.2f\n", hc_n, hc_acc[0] / 48, hc_acc[1] / 48, hc_acc[2] / 48,
                                     hc_acc[3] / 48, hc_acc[4] / 48, hc_acc[5] / 48,
                                     (hc_acc[0] + hc_acc[1] + hc_acc[2] + hc_acc[3] + hc_acc[4] + hc_acc[5]) / 48);
                        std::fflush(stderr);
                        for (int i = 0; i < 8; ++i) hc_acc[i] = 0;
                    }
                    for (int i = 0; i < hn; ++i) cudaEventDestroy(hev[i]);
                }

                if (half == 0 && !core::is_qsa_layer(g, l)) {
                    // ======================= GDN =======================
                    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                          *wsa = need(v, "ssm_a", err);
                    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                    pt.mark(kPfGdn, cs);
                    float* state = ss.gdn_state + (size_t) gdn_index * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
                    pfchk("mixed (GR out)", m.mixed, T * g.n_embd); pfchk("qkv", m.qkv, T * g.ssm_conv_channels);
                    if (!native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
                    pfchk("z", m.z, T * g.ssm_value_dim);
                    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
                    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
                    pfchk("ab (alpha,beta)", m.ab, T * 2 * HV);
                    pt.mark(kPfGdnConv, cs);   // "gdn" is the projections in; the rest on their own lines
                    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
                    pfchk("gate", m.gate, T * HV); pfchk("beta", m.beta, T * HV);
                    gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, m.cs);
                    pfchk("hbuf (conv out)", m.hbuf, T * g.ssm_conv_channels);
                    pt.mark(kPfGdnRec, cs);
                    gdn_recurrence_wy(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, &m.gemm, m.gdn_wy_ws, m.gdn_wy_ws_bytes, m.cs);
                    pfchk("y (GDN out)", m.y, T * g.ssm_value_dim); pfchk("gdn state", state, (int64_t) g.ssm_state_size * HV * g.ssm_state_size);
                    pt.mark(kPfGdnOut, cs);
                    if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err)) return false;
                    pfchk("bo (attn out)", m.bo, T * g.n_embd);
                    ++gdn_index;
                } else if (half == 0) {
                    // ======================= QSA =======================
                    const core::QsaState& st = ss.qsa_states[qsa_index];
                    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                          *wik = need(v, "indexer.k_proj.weight", err),
                                          *wiq = need(v, "indexer.q_proj.weight", err),
                                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                          *wiqn = need(v, "indexer.q_norm.weight", err),
                                          *wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                    pt.mark(kPfQsa, cs);
                    if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, v.name("attn_k.weight"), err)) return false;
                    pt.mark(kPfQsaQ, cs);   // "qsa proj k" = wk (512 x 2,560)
                    if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, v.name("attn_v.weight"), err)) return false;
                    pt.mark(kPfQsaIdxProj, cs);   // "qsa proj v" = wv
                    if (!native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, v.name("attn_q.weight"), err)) return false;
                    pt.mark(kPfQsaNorm, cs);   // "qsa proj q" = wq (12,288 x 2,560)
                    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err)) return false;
                    if (!bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err)) return false;
                    pt.mark(kPfQsaNormK, cs);   // "qsa proj idx" = indexer k/q
                    rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, EPS, m.cs);
                    rope(m.Kc, T, 2, 256, 512, p0, (float) strata::kernels::qsa_freq_base(), m.cs);
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    const bool staged = st.kv_mode == 1;
                    if (staged) {
                        pt.mark(kPfKvStage, cs);
                        strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                                            core::qsa_kv_format(st),
                                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
                        pt.mark(kPfQsaNormK, cs);   // staged: the kv append that follows is charged to "qsa norm k"
                    }
                    if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, nullptr,   // mode 0: no host mirror
                                  staged ? &m.stage : nullptr);
                        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                                      nullptr, staged ? &m.stage : nullptr);
                    } else if (st.kv_q4) {   // Q4_0 KV (kv_q4.hpp): rotated K and V, the queries below too, the output back
                        strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
                        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                      &st.host, staged ? &m.stage : nullptr);
                    } else {
                        kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                  st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                                  &st.host, staged ? &m.stage : nullptr);
                    }
                    pt.mark(kPfQsaSplit, cs);   // "qsa norm k" = rms/rope(Kc) + kv_append
                    split_q(m.Qf, m.q, T, m.cs);
                    pt.mark(kPfQsaNormQ, cs);   // "qsa split q" = split_q (Qf 12,288 -> q 6,144)
                    rms_rows(m.q, (const float*) wqn->data, T * 24, 256, 256, EPS, m.cs);
                    pt.mark(kPfQsaQRope, cs);   // "qsa norm q" = rms_rows(q) (122,880 rows)
                    rope(m.q, T, 24, 256, 6144, p0, (float) strata::kernels::qsa_freq_base(), m.cs);
                    if (st.kv_q4) strata::kernels::fwht256_inplace_cuda(m.q, T * 24, m.cs);
                    rms_rows(m.q_idx, (const float*) wiqn->data, T * 4, 128, 128, EPS, m.cs);
                    rope(m.q_idx, T, 4, 128, 512, p0, (float) strata::kernels::qsa_freq_base(), m.cs);
                    // the indexer appends, token by token; then scores + selection for many queries at once:
                    // a query reads completed blocks (final once completed) and `dead` for its own tail block
                    const strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    pt.mark(kPfQsaIdx, cs);
                    // C-2: the chunk's appends in three launches instead of one per token (the same end state:
                    // the queries below read it only after the whole chunk is appended). MAYA_INDEXER_PER_TOKEN=1: the old
                    try {
                        static const bool per_token = std::getenv("MAYA_INDEXER_PER_TOKEN") != nullptr;
                        if (!per_token) {
                            strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                             EPS, ib, s, st.max_cells,
                                                                             (float) strata::kernels::qsa_freq_base(), m.cs);
                        }
                        for (int64_t t = 0; per_token && t < T; ++t) {
                            const int32_t* step_t = m.steps_dev + t * strata::kernels::kStepCount;
                            strata::kernels::native_qsa_indexer_append(m.idx_raw + t * 128, step_t + strata::kernels::kStepPos, 0,
                                                                       (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                                       (float) strata::kernels::qsa_freq_base(), m.cs);
                        }
                    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                    pt.mark(kPfQsaSel, cs);   // scores of the first batch; each batch marks scores/topk separately
                    for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                        const int64_t nb = std::min(m.sel_batch, T - t0);
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                                strata::kernels::kStepNBid)] + 1;
                        // the scores: the tensor-core kernel where the build has it (3xTF32, FP32-level, not bitwise);
                        // on MUSA (no mma.sync) four dense FP32 GEMMs, one per indexer head, on the same muBLAS the
                        // projections use: the pooled keys and the queries are read once per batch, where the warp
                        // kernel re-reads both for every (query, block) pair.  MAYA_SEL_GEMM=0 / MAYA_SELECT_OLD=1:
                        // the warp kernel (the A/B).
                        static const bool old_sel = std::getenv("MAYA_SELECT_OLD") != nullptr;
                        static const bool sel_gemm = [] {
                            const char* v = std::getenv("MAYA_SEL_GEMM");
                            return v == nullptr || std::atoi(v) != 0;
                        }();
                        bool scored = false;
                        if (!old_sel)
                            scored = strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512,
                                                                          steps0, nb, m.max_blocks, s, m.sel_scores,
                                                                          m.cs, active);
                        if (!scored && !old_sel && sel_gemm && m.sel_tmp != nullptr && active > 0) {
                            float* tmp = m.sel_tmp;
                            for (int h = 0; h < 4; ++h) {   // one indexer head per GEMM: the relu is per head
                                m.gemm.f32(m.q_idx + t0 * 512 + h * 128, st.idx_pooled, tmp, nb, active, 128, 512, 128,
                                           active);
                                strata::kernels::qsa_block_scores_gemm_post(tmp, m.sel_scores, nb, active, m.max_blocks,
                                                                            h > 0, m.cs);
                            }
                            strata::kernels::qsa_block_scores_gemm_tail(st.idx_dead, m.q_idx + t0 * 512, steps0, nb,
                                                                        m.max_blocks, m.sel_scores, m.cs);
                            scored = true;
                        }
                        if (!scored)
                            strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs, active);
                        pt.mark(kPfQsaSelTopk, cs);
                        strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                        m.sel_ids + t0 * m.cap, m.cs);
                        pt.mark(kPfQsaSel, cs);
                    }
                    // MAYA_SEL_OVERLAP (debug, D-1's question): how much do neighbouring queries' selections share?
                    // Per tile of 16 queries: the union of their selected cells against the sum of their widths.
                    if (static const bool ovl = std::getenv("MAYA_SEL_OVERLAP") != nullptr; ovl && qsa_index == 0) {
                        std::vector<int32_t> ids((size_t) (T * m.cap));
                        cudaMemcpyAsync(ids.data(), m.sel_ids, ids.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        double sum_w = 0, sum_u = 0;
                        for (int64_t t0 = 0; t0 + 16 <= T; t0 += 16) {
                            std::vector<int32_t> u;
                            for (int64_t t = t0; t < t0 + 16; ++t) {
                                const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                                sum_w += (double) w;
                                u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                            }
                            std::sort(u.begin(), u.end());
                            sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                        }
                        std::fprintf(stderr, "maya prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                             "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
                    }
                    // MAYA_IDX_FP16_CHECK: would FP16 pooled indexer keys select the same cells? (the KV-streaming
                    // design's last question). Every query is selected again from the pooled keys and `dead` rounded
                    // to fp16 (exactly what an fp16 store reads back); the agreement with the fp32 selection is
                    // printed cumulatively after each chunk's last QSA layer. Debug: syncs per layer.
                    if (static const bool f16chk = std::getenv("MAYA_IDX_FP16_CHECK") != nullptr; f16chk) {
                        static float *pooled16 = nullptr, *dead16 = nullptr;
                        static int32_t* ids16 = nullptr;
                        static double shared = 0, cells = 0;
                        static long long queries = 0, same = 0, sel_queries = 0;
                        const int64_t rows = st.idx_pooled_rows;
                        if (pooled16 == nullptr &&
                            (cudaMalloc((void**) &pooled16, (size_t) rows * s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &dead16, (size_t) s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &ids16, (size_t) (m.T * m.cap) * 4) != cudaSuccess)) {
                            err = "MAYA_IDX_FP16_CHECK: no room for its buffers";
                            return false;
                        }
                        round_f16(st.idx_pooled, pooled16, rows * s.idx_dim, m.cs);
                        round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                            const int64_t nb = std::min(m.sel_batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                            strata::kernels::qsa_block_scores(pooled16, dead16, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs);
                            strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            ids16 + t0 * m.cap, m.cs);
                        }
                        std::vector<int32_t> a((size_t) (T * m.cap)), b((size_t) (T * m.cap));
                        cudaMemcpyAsync(a.data(), m.sel_ids, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), ids16, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                            const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                            int64_t i = 0, j = 0, c = 0;
                            while (i < w && j < w) {
                                if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                            }
                            ++queries;
                            same += c == w;
                            if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                        }
                        if (qsa_index + 1 == g.n_qsa_layers())
                            std::fprintf(stderr, "maya prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                                 "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                         same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
                    }
                    // MAYA_QSA_DUMP=<file>: append every QSA layer's selected cells for the prompt's last
                    // MAYA_QSA_DUMP_LAST (4096) positions - records of int32 {qsa layer, pos0, T, cap} + T*cap cells,
                    // for tools/qsa_locality.py (how local the sparse attention's reads are: the KV-streaming question)
                    if (static const char* dump = std::getenv("MAYA_QSA_DUMP"); dump != nullptr) {
                        static const long long last = std::getenv("MAYA_QSA_DUMP_LAST")
                                                          ? std::atoll(std::getenv("MAYA_QSA_DUMP_LAST")) : 4096;
                        if (p0 + T > pos0 + n - last) {
                            std::vector<int32_t> h((size_t) (T * m.cap));
                            cudaMemcpyAsync(h.data(), m.sel_ids, h.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            if (std::FILE* f = std::fopen(dump, "ab")) {
                                const int32_t hdr[4] = {(int32_t) qsa_index, (int32_t) p0, (int32_t) T, (int32_t) m.cap};
                                std::fwrite(hdr, 4, 4, f);
                                std::fwrite(h.data(), 4, h.size(), f);
                                std::fclose(f);
                            }
                        }
                    }
                    const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table)
                                                                       : core::qsa_attn_pools(st);
                    pt.mark(kPfQsaAttn, cs);
                    // perf-review D-1: the whole chunk on tensor cores, one block per (query, KV head), FP32-level
                    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV, or MAYA_PROMPT_ATTN_OLD=1: the
                    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
                    // V dequantized from its q4_0 blocks to fp16 at gather)
                    static const bool old_attn = std::getenv("MAYA_PROMPT_ATTN_OLD") != nullptr;
                    // MUSA dense-base fast path (MAYA_PROMPT_ATTN_DENSE=0 disables): every full-width query selects
                    // cells 0..2047 plus 3 cells, so the shared prefix is one dense muBLAS GEMM pair with a per-query
                    // mask and a small tail kernel (src/prefill/qsa_dense.cpp).  It refuses (returns false) when the
                    // selection shape does not hold, and the tile / decode kernels run instead.
                    static const bool dense_on = [] {
                        const char* v = std::getenv("MAYA_PROMPT_ATTN_DENSE");
                        return v == nullptr || std::atoi(v) != 0;
                    }();
                    // The dense path is for long contexts: a chunk whose last query is still inside the shared
                    // base (all selections identity, positions < 2051) keeps the reference FP32 decode kernel, which
                    // is both exact and cheap for such prompts (this is also what the perplexity check exercises).
                    const bool long_ctx = (p0 + T - 1) >= 2051;
                    // MAYA_PROMPT_ATTN_DENSE_SHORT=1: also use the dense path for prompts inside the base (all
                    // identity selections); the workspace now comes from the prefill arena, so it costs no extra
                    // VRAM.  Default off: short prompts keep the reference FP32 numerics (the perplexity input).
                    static const bool dense_short = std::getenv("MAYA_PROMPT_ATTN_DENSE_SHORT") != nullptr;
                    const bool dense_ctx = long_ctx || dense_short;
                    const bool dense_ok =
                        !old_attn && dense_on && dense_ctx &&
                        strata::prefill::qsa_prompt_attn_dense(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.attn, T,
                                                               p0, m.gemm, m.cs, m.dense_ws, m.dense_ws_bytes);
                    if (!dense_ok && (old_attn || !dense_ctx ||
                                      !strata::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                            m.attn, T, m.cs)))
                        for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                            const int64_t nb = std::min(m.attn_batch, T - t0);
                            strata::kernels::qsa_decode_attn_batch(m.q + t0 * ZV, pools, m.sel_ids + t0 * m.cap,
                                                                   m.steps_dev + t0 * strata::kernels::kStepCount, m.cap,
                                                                   s, m.attn_scratch, m.attn + t0 * ZV, nb, m.cs);
                        }
                    if (st.kv_q4 || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(m.attn, T * 24, m.cs);
                    pt.mark(kPfQsaOut, cs);   // "qsa attn" = the attention (+ fwht); "qsa out" = gate_attn + attn_output + the half's HC write
                    gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs);
                    if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err)) return false;
                    ++qsa_index;
                } else {
                    // ======================= MoE =======================
                    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = need(v, "ffn_up_shexp.weight", err),
                                          *wsd = need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    pt.mark(kPfRouter, cs);
                    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err)) return false;
                    route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs);
                    // the shared expert and its scalar gate
                    if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
                    if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
                    swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
                    if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
                    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                    // group the (token, k) pairs by expert on the host
                    pt.mark(kPfHostGroup, cs);
                    // (the sync below also orders this layer's writes of slot/src/bounds after the previous
                    // layer's kernels that read them)
                    const bool grp_mapped = m.grp_host != nullptr;
                    int32_t* ids_h = grp_mapped ? m.grp_host : m.ids_host.data();
                    int32_t* slot_h = grp_mapped ? m.grp_host + m.grp_tk : m.slot_host.data();
                    int32_t* src_h = grp_mapped ? m.grp_host + 2 * m.grp_tk : m.src_host.data();
                    if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
                    else cudaMemcpyAsync(m.ids_host.data(), m.ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost, m.cs);
                    cudaStreamSynchronize(m.cs);
                    pt.fold();
                    std::fill(m.cnt.begin(), m.cnt.end(), 0);
                    for (int64_t i = 0; i < T * K; ++i) {
                        const int32_t e = ids_h[(size_t) i];
                        if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                        ++m.cnt[(size_t) e];
                    }
                    m.off[0] = 0;
                    for (int64_t e = 0; e < m.g->n_expert; ++e) m.off[(size_t) e + 1] = m.off[(size_t) e] + m.cnt[(size_t) e];
                    std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
                    for (int64_t i = 0; i < T * K; ++i) {
                        const int32_t e = ids_h[(size_t) i];
                        const int32_t p = fill[(size_t) e]++;
                        slot_h[(size_t) i] = p;
                        src_h[(size_t) p] = (int32_t) (i / K);
                    }
                    if (grp_mapped) {
                        copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
                        copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
                    } else {
                        cudaMemcpyAsync(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, m.cs);
                        cudaMemcpyAsync(m.src_dev, m.src_host.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, m.cs);
                    }
                    // the experts, in id order: resident ones from VRAM, the others through the staging ring
                    std::vector<int32_t> order;
                    int32_t max_cnt = 0;
                    for (int32_t e = 0; e < m.g->n_expert; ++e) {
                        const int32_t c = m.cnt[(size_t) e];
                        if (c > 0) {
                            order.push_back(e);
                            if (c > max_cnt) max_cnt = c;
                        }
                    }
                    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
                    const bool use_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                    const bool use_wmma = use_mmq && wmma_buffers();
                    const bool use_moe_batch = !use_mmq && !deq_ov && lay.native && moe_batch_on() &&
                                               m.dq_buf != nullptr && m.pad_cap > 0;
                    const bool fused_gather_pad = use_moe_batch && (int64_t) max_cnt <= m.pad_cap;
                    const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
                    const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                    const size_t mmq_gub = use_mmq ? mmq::matrix_bytes(mmq_gt, 1280, N) : 0;
                    const size_t mmq_db = use_mmq ? mmq::matrix_bytes(mmq_dt, N, 640) : 0;
                    pt.mark(kPfGather, cs);
                    if (use_mmq) {
                        // step 2b: the layer's activations as q8_1 rows in expert order, straight from `mixed`
                        // (the WMMA path keeps them FP16 - mixed_h read through src - and skips this)
                        if (!use_wmma) mmq::quantize(m.mixed, m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs);
                        // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
                        // reads the group's own quantized H)
                        const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                        m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                        for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
                        m.bounds_host[n] = (int32_t) (T * K);
                        for (size_t g = 0; g < ng; ++g)
                            for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                                    m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
                        if (grp_mapped) {
                            int32_t* bh = m.grp_host + 3 * m.grp_tk;
                            std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
                            copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
                        } else {
                            cudaMemcpyAsync(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4,
                                            cudaMemcpyHostToDevice, m.cs);
                        }
                    } else if (!fused_gather_pad) {
                        gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                    }
                    // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                    int stage_next = 0;
                    std::vector<int> stage_of(order.size(), -1);
                    // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                    std::vector<int> job_of(order.size(), -1);
                    if (!stream_all) {
                        std::vector<Stager::Job> js;
                        for (size_t j = 0; j < order.size(); ++j) {
                            const int32_t e = order[j];
                            if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                            if (m.src->pinned(l, e)) continue;
                            const bool lasting = m.src->stable(l, e);
                            const uint8_t* b = lasting ? m.src->blob(l, e) : nullptr;
                            if (lasting && !b) { err = "prefill: expert source has no blob"; return false; }
                            job_of[j] = (int) js.size();
                            js.push_back({b, (size_t) lay.blob_bytes(l), (int32_t) l, e});
                        }
                        m.stager->start(std::move(js));
                    }
                    StagerDone stager_done{stream_all ? nullptr : m.stager.get()};
                    auto stage_one = [&](size_t j) -> bool {
                        const int32_t e = order[j];
                        const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                        if (resident) return true;
                        const int sl = stage_next;
                        stage_next = (stage_next + 1) % STAGE;
                        const auto th = Clock::now();
                        const bool direct = m.src->pinned(l, e);   // (only a pinned blob is read here)
                        const uint8_t* b = direct ? m.src->blob(l, e) : nullptr;
                        if (direct && !b) { err = "prefill: expert source has no blob"; return false; }
                        if (direct) {
                            // DMA straight from the page-locked arena: the copy stream only waits for the slot
                            if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);
                            cudaMemcpyAsync(m.stage_dev[sl], b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                            ++stats_.experts_dma;
                        } else {
                            // copied to a pinned buffer by the stager (waits only if it is behind), then DMA
                            const uint8_t* hb = m.stager->wait(job_of[j]);
                            if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);
                            cudaMemcpyAsync(m.stage_dev[sl], hb, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                            m.stager->issued_one(job_of[j], m.copy);
                        }
                        cudaEventRecord(m.copied[sl], m.copy);
                        m.stage_live[sl] = true;
                        stage_of[j] = sl;
                        stats_.ms_experts_host += ms_since(th);
                        ++stats_.experts_streamed;
                        return true;
                    };
                    // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                    // expert) is released once the blob is read
                    auto compute = [&](size_t j, const uint8_t* blob_dev, int slot) -> bool {
                        const int32_t e = order[j];
                        pt.mark(kPfDequant, cs);
                        if (use_mmq) {
                            // gather the expert into its group slot (GGUF blocks, unchanged or converted)
                            const size_t q = j % MMQ_GROUP;
                            if (lay.native) {
                                const auto& f = lay.fmt[(size_t) l];
                                mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                   mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                            } else {
                                mmq::gather_strata_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                            }
                            if (slot >= 0) cudaEventRecord(m.used[slot], m.cs);
                            if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                            // the group's products: gate/up, swiglu, the group's H to q8_1, down
                            const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
                            const int ngx = (int) (q + 1);
                            const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
                            int64_t maxr = 0;
                            for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                            pt.mark(kPfGemmGU, cs);
                            if (use_wmma) {
                                // the Volta tensor-core grouped GEMM: FP16 activations read through `src` (no q8_1
                                // row tables, no zeroed tail - the kernel reads each expert's rows by its bounds),
                                // H kept FP16 in the xn16 view.  The launcher rejects a shape its tiles do not
                                // cover, which would be a gate bug: the formats are checked by wmma_buffers().
                                auto* h16 = reinterpret_cast<uint16_t*>(m.H);
                                if (!strata::kernels::gemm_iq_f16_grouped(mmq_gt, m.grp_gu, mmq_gub, 1280, N,
                                        m.mixed_h, N, m.bounds_dev + j0, ngx, (int) maxr, m.GU, 1280, m.cs,
                                        m.src_dev, nullptr, false)) {
                                    err = "prefill: grouped WMMA rejected the gate/up shape"; return false;
                                }
                                swiglu_split(m.GU + r0 * 1280, h16 + r0 * 640, nr, m.cs);
                                pt.mark(kPfGemmD, cs);
                                if (!strata::kernels::gemm_iq_f16_grouped(mmq_dt, m.grp_d, mmq_db, N, 640,
                                        h16 + r0 * 640, 640, m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1), ngx,
                                        (int) maxr, m.Dm + r0 * N, N, m.cs, nullptr, nullptr, true)) {
                                    err = "prefill: grouped WMMA rejected the down shape"; return false;
                                }
                                return true;
                            }
                            // the zeroed tail after the group's last expert (see MMQ_TAIL)
                            cudaMemsetAsync(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, m.cs);
                            cudaMemsetAsync(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, m.cs);
                            mmq::Product gu;
                            gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = 1280; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                            gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
                            gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = 1280;
                            m.mmq_ctx->run(gu, m.cs);
                            mmq::swiglu(m.GU + r0 * 1280, m.H + r0 * 640, nr, 640, !lay.native, m.cs);
                            pt.mark(kPfGemmD, cs);
                            mmq::quantize(m.H + r0 * 640, nullptr, m.Hq, mmq_dt, 640, 640, nr, m.cs);
                            mmq::Product dn;
                            dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = 640; dn.expert_bytes = mmq_db;
                            dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                            dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
                            dn.ld_dst = N;
                            m.mmq_ctx->run(dn, m.cs);
                            return true;
                        }
                        const int64_t ds = dq_seq++;
                        const int q = (int) (ds % DQ);
                        if (deq_ov) {
                            // the dequant on its own stream, double-buffered: the F16 copy of expert j+1 is written
                            // while the muBLAS products of expert j run on the compute stream
                            if (ds >= DQ) cudaStreamWaitEvent(m.dq, m.dq_free[q], 0);
                            if (slot >= 0) cudaStreamWaitEvent(m.dq, m.copied[slot], 0);   // the blob's copy is done
                            if (lay.native) {
                                const auto& f = lay.fmt[(size_t) l];
                                if (f.mixed())
                                    strata::kernels::iq_dequant_gu_f16_mixed(f.gu_type, f.u_type, blob_dev, blob_dev + f.up_off,
                                                                             f.n_ff, f.n_embd, m.dq_gu[q], m.dq);
                                else
                                    strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                                       m.dq_gu[q], m.dq);
                                cudaEventRecord(m.dq_gu_ready[q], m.dq);
                                strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, g.n_embd * g.n_ff, m.dq_d[q], m.dq);
                            } else {
                                blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.dq);
                                cudaEventRecord(m.dq_gu_ready[q], m.dq);
                            }
                            cudaEventRecord(m.dq_d_ready[q], m.dq);
                            const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
                            cudaStreamWaitEvent(m.cs, m.dq_gu_ready[q], 0);
                            pt.mark(kPfGemmGU, cs);
                            m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * 1280, ne, 1280, N);
                            swiglu_interleaved(m.GU + o0 * 1280, m.Hh + o0 * 640, ne, m.cs);
                            pt.mark(kPfGemmD, cs);
                            cudaStreamWaitEvent(m.cs, m.dq_d_ready[q], 0);
                            // the blob is no longer read once both dequant kernels finished (the down one reads it too)
                            if (slot >= 0) cudaEventRecord(m.used[slot], m.cs);
                            m.gemm.f16(m.Hh + o0 * 640, m.dq_d[q], m.Dm + o0 * N, ne, N, 640);
                            cudaEventRecord(m.dq_free[q], m.cs);   // the slot is free after the down product
                            return true;
                        }
                        if (lay.native) {
                            // plan v0.3 P6: a native pack's layer, dequantized by llama.cpp's own formulas
                            const auto& f = lay.fmt[(size_t) l];
                            if (f.mixed())
                                strata::kernels::iq_dequant_gu_f16_mixed(f.gu_type, f.u_type, blob_dev, blob_dev + f.up_off,
                                                                         f.n_ff, f.n_embd, m.dq_gu[q], m.cs);
                            else
                                strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                                   m.dq_gu[q], m.cs);
                            strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, g.n_embd * g.n_ff, m.dq_d[q], m.cs);
                        } else {
                            blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
                        }
                        if (slot >= 0) cudaEventRecord(m.used[slot], m.cs);
                        const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
                        pt.mark(kPfGemmGU, cs);
                        m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * 1280, ne, 1280, N);
                        swiglu_interleaved(m.GU + o0 * 1280, m.Hh + o0 * 640, ne, m.cs);
                        pt.mark(kPfGemmD, cs);
                        m.gemm.f16(m.Hh + o0 * 640, m.dq_d[q], m.Dm + o0 * N, ne, N, 640);
                        return true;
                    };
                    if (use_moe_batch) {
                        const auto& f = lay.fmt[(size_t) l];
                        struct MoeItem { int32_t e; const uint8_t* blob; int slot; };
                        auto run_items = [&](std::vector<MoeItem>& items) -> bool {
                            if (items.empty()) return true;
                            std::sort(items.begin(), items.end(), [&](const MoeItem& a, const MoeItem& b) {
                                return m.cnt[(size_t) a.e] < m.cnt[(size_t) b.e];
                            });
                            size_t idx = 0;
                            while (idx < items.size()) {
                                int cnt_b = 1;
                                int mx_ne = m.cnt[(size_t) items[idx].e];
                                if (mx_ne <= m.pad_cap) {
                                    while (cnt_b < MOE_BATCH && idx + (size_t) cnt_b < items.size()) {
                                        const int next_mx = std::max(mx_ne, m.cnt[(size_t) items[idx + (size_t) cnt_b].e]);
                                        if ((int64_t) (cnt_b + 1) * next_mx > m.pad_cap) break;
                                        mx_ne = next_mx;
                                        ++cnt_b;
                                    }
                                }
                                if (cnt_b == 1) {
                                    const MoeItem& it = items[idx];
                                    const int64_t o0 = m.off[(size_t) it.e], ne = m.cnt[(size_t) it.e];
                                    pt.mark(kPfDequant, cs);
                                    if (f.mixed())
                                        strata::kernels::iq_dequant_gu_f16_mixed(f.gu_type, f.u_type, it.blob, it.blob + f.up_off,
                                                                                 f.n_ff, f.n_embd, m.dq_gu[0], m.cs);
                                    else
                                        strata::kernels::iq_dequant_gu_f16(f.gu_type, it.blob, it.blob + f.up_off, f.n_ff, f.n_embd,
                                                                           m.dq_gu[0], m.cs);
                                    strata::kernels::iq_dequant_f16(f.d_type, it.blob + f.down_off, g.n_embd * g.n_ff, m.dq_d[0], m.cs);
                                    if (it.slot >= 0) cudaEventRecord(m.used[it.slot], m.cs);
                                    pt.mark(kPfGemmGU, cs);
                                    const uint16_t* x_in = m.Xs + o0 * N;
                                    if (fused_gather_pad) {
                                        MoeBatchSpan sp1;
                                        sp1.off[0] = (int32_t) o0;
                                        sp1.cnt[0] = (int32_t) ne;
                                        moe_gather_pad_f16(m.mixed_h, m.src_dev, m.Xpad, sp1, 1, (int) ne, N, m.cs);
                                        x_in = m.Xpad;
                                    }
                                    m.gemm.f16(x_in, m.dq_gu[0], m.GU + o0 * 1280, ne, 1280, N);
                                    swiglu_interleaved(m.GU + o0 * 1280, m.Hh + o0 * 640, ne, m.cs);
                                    pt.mark(kPfGemmD, cs);
                                    m.gemm.f16(m.Hh + o0 * 640, m.dq_d[0], m.Dm + o0 * N, ne, N, 640);
                                } else {
                                    const void* gates[MOE_BATCH];
                                    const void* ups[MOE_BATCH];
                                    const void* downs[MOE_BATCH];
                                    MoeBatchSpan span;
                                    for (int b = 0; b < cnt_b; ++b) {
                                        const MoeItem& it = items[idx + (size_t) b];
                                        gates[b] = it.blob;
                                        ups[b]   = it.blob + f.up_off;
                                        downs[b] = it.blob + f.down_off;
                                        span.off[b] = m.off[(size_t) it.e];
                                        span.cnt[b] = m.cnt[(size_t) it.e];
                                    }
                                    pt.mark(kPfDequant, cs);
                                    strata::kernels::iq_dequant_gu_batch_f16(f.gu_type, f.u_type, gates, ups, cnt_b,
                                                                             f.n_ff, f.n_embd, m.dq_buf, (size_t) 1280 * N, m.cs);
                                    pt.mark(kPfGemmGU, cs);
                                    if (fused_gather_pad)
                                        moe_gather_pad_f16(m.mixed_h, m.src_dev, m.Xpad, span, cnt_b, mx_ne, N, m.cs);
                                    else
                                        moe_pad_f16(m.Xs, m.Xpad, span, cnt_b, mx_ne, N, m.cs);
                                    m.gemm.f16_strided_batched(m.Xpad, (int64_t) mx_ne * N, m.dq_buf, (int64_t) 1280 * N,
                                                               m.GU, (int64_t) mx_ne * 1280, mx_ne, 1280, N, cnt_b);
                                    moe_swiglu_il_batched(m.GU, m.Hh, span, cnt_b, mx_ne, m.cs);
                                    pt.mark(kPfDequant, cs);
                                    strata::kernels::iq_dequant_batch_f16(f.d_type, downs, cnt_b, g.n_embd * g.n_ff,
                                                                          m.dq_buf, (size_t) N * 640, m.cs);
                                    for (int b = 0; b < cnt_b; ++b) {
                                        const int sl = items[idx + (size_t) b].slot;
                                        if (sl >= 0) cudaEventRecord(m.used[sl], m.cs);
                                    }
                                    pt.mark(kPfGemmD, cs);
                                    m.gemm.f16_strided_batched(m.Hh, (int64_t) mx_ne * 640, m.dq_buf, (int64_t) N * 640,
                                                               m.Dmpad, (int64_t) mx_ne * N, mx_ne, N, 640, cnt_b);
                                    moe_unpad_f32(m.Dmpad, m.Dm, span, cnt_b, mx_ne, N, m.cs);
                                }
                                idx += (size_t) cnt_b;
                            }
                            return true;
                        };
                        if (!stream_all) {
                            std::vector<MoeItem> res_items;
                            std::vector<size_t> stream_js;
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                                if (resident) {
                                    ++stats_.experts_resident;
                                    res_items.push_back({e, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1});
                                } else {
                                    stream_js.push_back(j);
                                }
                            }
                            if (!run_items(res_items)) return false;
                            for (size_t s0 = 0; s0 < stream_js.size(); s0 += (size_t) STAGE) {
                                const size_t s1 = std::min(stream_js.size(), s0 + (size_t) STAGE);
                                for (size_t si = s0; si < s1; ++si)
                                    if (!stage_one(stream_js[si])) return false;
                                std::vector<MoeItem> chunk_items;
                                chunk_items.reserve(s1 - s0);
                                for (size_t si = s0; si < s1; ++si) {
                                    const size_t j = stream_js[si];
                                    const int sl = stage_of[j];
                                    pt.mark(kPfWaitCopy, cs);
                                    cudaStreamWaitEvent(m.cs, m.copied[sl], 0);
                                    chunk_items.push_back({order[j], m.stage_dev[sl], sl});
                                }
                                if (!run_items(chunk_items)) return false;
                            }
                        } else {
                            size_t k = seq_start[(size_t) l];
                            const size_t kend = seq_start[(size_t) l + 1];
                            std::vector<MoeItem> res_items;
                            {
                                size_t ks = k;
                                for (size_t j = 0; j < order.size(); ++j) {
                                    const int32_t e = order[j];
                                    while (ks < kend && seq[ks].e < e) ++ks;
                                    if (ks < kend && seq[ks].e == e) {
                                        ++ks;
                                    } else {
                                        ++stats_.experts_resident;
                                        res_items.push_back({e, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1});
                                    }
                                }
                            }
                            if (!run_items(res_items)) return false;
                            const size_t chunk_slots = (size_t) std::max(1, m.ring / 2);
                            while (k < kend) {
                                const size_t k1 = std::min(kend, k + chunk_slots);
                                std::vector<MoeItem> chunk_items;
                                chunk_items.reserve(k1 - k);
                                for (size_t kk = k; kk < k1; ++kk) {
                                    const int sl = (int) (kk % (size_t) m.ring);
                                    pt.mark(kPfWaitCopy, cs);
                                    wait_issued(kk);
                                    pt.mark(kPfWaitCopyGpu, cs);
                                    cudaStreamWaitEvent(m.cs, m.copied[sl], 0);
                                    const int32_t e = seq[kk].e;
                                    if (m.cnt[(size_t) e] > 0) {
                                        chunk_items.push_back({e, m.stage_dev[sl], sl});
                                    } else {
                                        cudaEventRecord(m.used[sl], m.cs);
                                    }
                                }
                                if (!run_items(chunk_items)) return false;
                                k = k1;
                                consumed = k;
                                give_back(consumed);
                            }
                        }
                    } else if (!stream_all) {
                        size_t staged = 0;
                        const size_t lookahead = STAGE - 1;
                        for (size_t j = 0; j < order.size(); ++j) {
                            while (staged < order.size() && staged <= j + lookahead) {
                                if (!stage_one(staged)) return false;
                                ++staged;
                            }
                            const int32_t e = order[j];
                            if (stage_of[j] < 0) {
                                ++stats_.experts_resident;
                                if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1)) return false;
                            } else {
                                pt.mark(kPfWaitCopy, cs);
                                cudaStreamWaitEvent(m.cs, m.copied[stage_of[j]], 0);
                                if (!compute(j, m.stage_dev[stage_of[j]], stage_of[j])) return false;
                            }
                        }
                    } else {
                        // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                        // pick only gives its slot back
                        size_t k = seq_start[(size_t) l];
                        const size_t kend = seq_start[(size_t) l + 1];
                        auto release_to = [&](int32_t e_stop) {
                            while (k < kend && seq[k].e < e_stop) {
                                cudaEventRecord(m.used[k % (size_t) m.ring], m.cs);
                                consumed = ++k;
                                give_back(consumed);
                            }
                        };
                        for (size_t j = 0; j < order.size(); ++j) {
                            const int32_t e = order[j];
                            release_to(e);
                            if (k < kend && seq[k].e == e) {
                                const int sl = (int) (k % (size_t) m.ring);
                                pt.mark(kPfWaitCopy, cs);
                                wait_issued(k);
                                pt.mark(kPfWaitCopyGpu, cs);   // "wait copy" is now the wait for the issuer thread
                                cudaStreamWaitEvent(m.cs, m.copied[sl], 0);
                                if (!compute(j, m.stage_dev[sl], sl)) return false;
                                consumed = ++k;
                                give_back(consumed);
                            } else {
                                ++stats_.experts_resident;
                                if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1)) return false;
                            }
                        }
                        release_to(m.g->n_expert);
                    }
                    pt.mark(kPfCombine, cs);
                    moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs);
                    // debug: MAYA_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                    if (static const bool dbg = std::getenv("MAYA_DBG_NAN") != nullptr; dbg) {
                        cudaStreamSynchronize(m.cs);
                        auto bad = [&](const float* d, int64_t n) {
                            std::vector<float> h((size_t) n);
                            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
                            int64_t c = 0;
                            for (float v : h) c += !std::isfinite(v);
                            return c;
                        };
                        const int64_t bgu = bad(m.GU, T * K * 1280), bdm = bad(m.Dm, T * K * N), bbo = bad(m.bo, T * N);
                        // under WMMA, H is an FP16 view of xn16 - reading it as floats would report garbage
                        const int64_t bh = (m.H && !wmma_buffers()) ? bad(m.H, T * K * 640) : -1;
                        static int64_t reported = -1;
                        if ((bgu || bdm || bbo || bh > 0) && reported != stats_.chunks) {
                            reported = stats_.chunks;
                            std::fprintf(stderr, "maya dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                         "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                         order.size(), (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                         (long long) T);
                        }
                    }
                }
                // ---- the hyper-connection write of this half; F-2: fused with the next half's norm when nothing else
                // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
                // control vector)
                const int64_t nl = half == 0 ? l : l + 1;
                const bool fuse = !gr_unfused() && nl < LE && !(half == 1 && nl == 1 && ple_on) &&
                                  !(half == 1 && strata::kernels::cvec().covers(l));
                const core::WeightRef* wnn = nullptr;
                if (fuse) {
                    const core::LayerView vn(*m.wt, nl);
                    wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
                }
                if (wnn) {
                    gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs);
                    normed = true;
                } else {
                    gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
                }
                if (half == 1 && strata::kernels::cvec().covers(l))   // --control-vector-scaled
                    strata::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
            }
        }
        if (issuer.joinable()) {
            issuer.join();
            stats_.ms_experts_host += iss_ms;
            stats_.experts_streamed += iss_streamed;
            stats_.experts_dma += iss_dma;
        }
        stats_.tokens += T;
        pt.mark(kPfHandoff, cs);   // the chunk's compute is done; the hand-off (or the last stage's report) follows
        if (next_ != nullptr) {
            // the rows to the host buffer the next stage read two chunks ago (it has finished: waited below)
            float* h = m.hand[hand_buf];
            if (cudaMemcpyAsync(h, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            // this stage's state is at the chunk's end now (synced) and moves on with the next chunk below
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (next_run.valid() && !next_run.get()) { err = next_err; return false; }
            next_->hand_in_ = h;
            next_run = std::async(std::launch::async, [this, tokens, c0, T, p0, &next_err] {
                return next_->run(tokens + c0, T, p0, next_err);
            });
            hand_buf ^= 1;
            pt.mark(kPfChunkEnd, cs);   // the D2H + the wait for the next stage's previous chunk + the launch are done
            c0 += T;
            continue;   // the last stage reports the chunk (on_chunk)
        }
        if (const char* dump = std::getenv("MAYA_PREFILL_DUMP_R")) {   // debug: the final residuals, every 64th
            cudaStreamSynchronize(m.cs);                                  // position (A/B quality of this path)
            if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                std::vector<float> row((size_t) D);
                for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
                    cudaMemcpy(row.data(), m.R + t * D, (size_t) D * 4, cudaMemcpyDeviceToHost);
                    const int64_t pos = p0 + t;
                    std::fwrite(&pos, sizeof pos, 1, f);
                    std::fwrite(row.data(), 4, row.size(), f);
                }
                std::fclose(f);
            }
        }
        if (on_chunk || on_stage_chunk) {
            const auto toc = Clock::now();
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const auto toc2 = Clock::now();
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += ms_since(toc2);
        }
        c0 += T;
    }
    pt.mark(kPfDrain, cs);   // what follows is the drain: the wait for the stages after this one + the final syncs
    if (hand_in_ == nullptr && !drain_pipe(err)) return false;   // the first stage waits for the whole chain
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (std::getenv("MAYA_DBG_NAN") != nullptr) {   // debug: the state the prompt leaves for the token path
        cudaStreamSynchronize(m.cs);
        auto bad = [&](const float* d, int64_t n) {
            std::vector<float> h((size_t) n);
            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
            int64_t c = 0;
            double mx = 0;
            for (float v : h) { c += !std::isfinite(v); if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v)); }
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) c, mx);
        };
        const int64_t last = last_T - 1;
        std::fprintf(stderr, "maya dbg: prompt end: last residual row");
        bad(m.R + last * D, D);
        if (ss.ple.ready()) { std::fprintf(stderr, "; PLE history"); bad(ss.ple.hist, (int64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM); }
        std::fprintf(stderr, "; GDN state 0");
        bad(ss.gdn_state, 64 * 1024);
        std::fprintf(stderr, "\n");
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // (PR #121) an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    pt.mark(kPfChunkEnd, cs);   // closes the drain gap (the marks after this one are not timed)
    stats_.ms_total += ms_since(t_start);
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double v : pt.ms) total += v;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        // (the stage's layers and when it ran, in ms on the process clock: stages that overlap show it)
        static const auto t_epoch = t_start;
        std::fprintf(stderr, "maya prefill timing: layers %lld-%lld at %.0f-%.0f ms, %lld tokens, GPU timeline %.0f ms, "
                             "wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) LB, (long long) LE,
                     std::chrono::duration<double, std::milli>(t_start - t_epoch).count(),
                     std::chrono::duration<double, std::milli>(Clock::now() - t_epoch).count(), (long long) n, total,
                     ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "maya prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms\n", host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple);
        if (stream_entries > 0 && m.stager) {
            std::fprintf(stderr, "maya prefill timing: stream (%lld entries): issuer ring gate %.0f ms, host copy wait "
                                 "%.0f ms, dma issue %.0f ms; consumer host wait %.0f ms (%lld entries); stager: gate "
                                 "%.0f ms, dma %.0f ms, copy %.0f ms (%lld jobs)\n",
                         stream_entries, stream_gate_ms, stream_stager_ms, stream_api_ms, host_wait_issue_ms,
                         host_wait_issue_n, (double) m.stager->us_gate.load() / 1000.0,
                         (double) m.stager->us_dma.load() / 1000.0, (double) m.stager->us_copy.load() / 1000.0,
                         (long long) m.stager->us_jobs.load());
        }
    }
    if (std::getenv("MAYA_STATE_HASH_GDN") != nullptr) {   // debug: the GDN states as the prompt path leaves them
        cudaStreamSynchronize(m.cs);
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < g.n_gdn_layers(); ++i) {
            cudaMemcpy(b.data(), ss.gdn_state + (size_t) i * gdn_floats, b.size(), cudaMemcpyDeviceToHost);
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "maya prefill: GDN_HASH %s\n", line.c_str());
    }
    return true;
}

}  // namespace strata::prefill
