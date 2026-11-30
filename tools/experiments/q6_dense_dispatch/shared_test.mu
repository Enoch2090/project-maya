// shared_test.mu -- task-5 (Q6 dense entry): the shared expert's down, Q8_0 (type 8).
//
// One process, one GPU.  Arm A is the shipped path (MAYA_GLM_Q6_DENSE_GU=0: the shared expert's down is fused into
// the gate/up launch); arm B is the dense entry (env=1: the routed gate/up dense, the shared down as its own Q8_0
// launch).  For every case the two arms' routed q8_1 h, shared-down float rows and final FFN sum (moe_down, with
// non-uniform route weights and the CPU contribution) are compared byte for byte.
//
// Also checked: skip leaves all three untouched (0x5a sentinel), the counters name the reason of every fallback,
// taken > 0, and the shared down's rows against a CPU Q8_0 x q8_1 dot for a few rows.
//
// Built like random_test.mu (tools/experiments/q6_dense_dispatch/run_shared.py) against an independent
// glm_fast.cu.o, so the engine's frozen build is not touched.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include "strata/kernels/glm_fast.hpp"

using namespace strata::kernels::glmf;

static const int kNIn = 4096;    // n_embd
static const int kNFF = 2048;    // n_ff_exp
static const int kFFs = 2048;    // the shared expert's FF width (n_ff_exp * n_shared, n_shared = 1)
static const int kK = 8;         // experts a token routes to
static const unsigned char kSent = 0x5a;

static int g_fail = 0;
static void bad(const char* what) {
    std::printf("FAIL %s\n", what);
    ++g_fail;
}
static void ck(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::printf("CUDA error after %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// deterministic filler
static uint32_t g_rng = 1;
static uint32_t rnd() {
    g_rng = 1664525u * g_rng + 1013904223u;
    return g_rng;
}

static float hf(unsigned h) {
    int e = (h >> 10) & 31, m = h & 1023;
    float x = e ? ldexpf(1.f + m / 1024.f, e - 15) : ldexpf(m / 1024.f, -14);
    return h & 32768 ? -x : x;
}

// one value of a Q6_K block (the block's 256 values); the same decode as random_test.mu
static float q6w(const unsigned char* b, int i) {
    int n = i / 128, l = i % 32, q = (i % 128) / 32;
    const unsigned char* lo = b + n * 64;
    const unsigned char* hi = b + 128 + n * 32;
    int low = q == 0 ? (lo[l] & 15) : q == 1 ? (lo[l + 32] & 15) : q == 2 ? (lo[l] >> 4) : (lo[l + 32] >> 4);
    int code = (low | (((hi[l] >> (q * 2)) & 3) << 4)) - 32;
    int scale = (signed char) b[192 + n * 8 + l / 16 + q * 2];
    return hf(b[208] | (b[209] << 8)) * scale * code;
}
// one value of a Q8_0 block (32 values): half d, then 32 int8
static float q8w(const unsigned char* b, int i) { return hf(b[0] | (b[1] << 8)) * (signed char) b[2 + (i & 31)]; }
// one value of a q8_1 activation block (32 values): d, s, then 32 int8
static float q8a(const unsigned char* b, int i) { return hf(b[0] | (b[1] << 8)) * (signed char) b[4 + (i & 31)]; }

static void fill_rand(uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t) (rnd() >> 24);
}
// legal Q6_K: every 6-bit code and signed scale is legal, the super-block scale is a finite positive half
static void fill_q6k(uint8_t* p, size_t n) {
    fill_rand(p, n);
    for (size_t off = 0; off + 210 <= n; off += 210) {
        p[off + 208] = 0x00;
        p[off + 209] = 0x18;   // 2^-9
    }
}
// legal Q8_0: random int8 codes, a finite positive half scale (2^-9)
static void fill_q8_0(uint8_t* p, size_t n) {
    fill_rand(p, n);
    for (size_t off = 0; off + 34 <= n; off += 34) {
        p[off] = 0x00;
        p[off + 1] = 0x18;
    }
}

static std::vector<float> make_act(int n, uint32_t seed, float amp) {
    g_rng = seed;
    std::vector<float> x(n);
    for (int i = 0; i < n; ++i) x[i] = amp * (int(rnd() % 2001) - 1000) / 1000.f;
    return x;
}

static size_t hq_bytes(int n_ff) { return (size_t) kK * (size_t) (n_ff / 32) * 36; }

struct Pool {
    uint8_t* d = nullptr;
    size_t per = 0;       // one expert's blob: gate rows | up rows | down rows
    size_t off_down = 0;  // the down rows inside it
    int d_type = 14;
};

static Pool make_pool(int gu, int d_type, int n_embd, int n_ff, uint32_t seed) {
    Pool p;
    p.d_type = d_type;
    const size_t rg = row_bytes(gu, n_embd), rd = row_bytes(d_type, n_embd);
    p.per = 2ull * (size_t) n_ff * rg + (size_t) n_ff * rd;
    p.off_down = 2ull * (size_t) n_ff * rg;
    std::vector<uint8_t> h(p.per * kK);
    g_rng = seed;
    if (gu == 14 || d_type == 14)
        fill_q6k(h.data(), h.size());
    else
        fill_rand(h.data(), h.size());
    if (cudaMalloc((void**) &p.d, h.size()) != cudaSuccess) {
        std::printf("cudaMalloc pool %zu failed\n", h.size());
        std::exit(1);
    }
    cudaMemcpy(p.d, h.data(), h.size(), cudaMemcpyHostToDevice);
    ck("pool");
    return p;
}

// ---------------------------------------------------------------- one arm
struct Ctx {
    int gu = 14;
    Pool pool;
    const uint8_t* sh8 = nullptr;    // shared down weights (Q8_0), 4096 rows x kFFs
    const uint8_t* sh13 = nullptr;   // ... Q5_K, for the unsupported-type fallback
    const std::vector<uint8_t>* sh8_host = nullptr;
    void* xq = nullptr;
    void* shq = nullptr;
    float* scratch = nullptr;
    float planw[8] = {0.01f, 0.04f, 0.08f, 0.12f, 0.15f, 0.17f, 0.19f, 0.24f};
    std::vector<float> cpu_part_host;
};

struct Arm {
    std::vector<uint8_t> hq, sh, ffn;
    Q6DenseStats before, after;
};

struct Case {
    const char* name;
    int gu = 14;
    int mask = 0;       // bit e: plan_ptr[e] = 0 (a null expert)
    int kind = 0;       // 0 none, 8 Q8_0, 13 Q5_K, -1 only sh_down, -2 only sh_out
    int skip = 0;
    int cpu = 0;
    int unsafe = 0;
    int use_scratch = 1;
    int n_ff = kNFF;
    int wset = 0;
    int expect = 1;     // the q6stats reason index the env=1 call must take (1 taken, 2..8 fallbacks)
    float limit = 10.f;
};

static Arm run_arm(const Ctx& ctx, const Case& c, bool env_on) {
    Arm a;
    const size_t hqb = hq_bytes(c.n_ff);
    void* hq = nullptr;
    float *sh_out = nullptr, *ffn = nullptr, *planw = nullptr, *cpu_part = nullptr;
    unsigned long long* plan = nullptr;
    int *cpu_flag = nullptr, *skipf = nullptr;
    cudaMalloc(&hq, hqb);
    cudaMalloc((void**) &sh_out, kNIn * 4);
    cudaMalloc((void**) &ffn, kNIn * 4);
    cudaMalloc((void**) &plan, 8 * sizeof(unsigned long long));
    cudaMalloc((void**) &planw, 8 * 4);
    cudaMalloc((void**) &cpu_flag, 4);
    cudaMalloc((void**) &cpu_part, kNIn * 4);
    cudaMalloc((void**) &skipf, 4);

    unsigned long long ph[8];
    for (int e = 0; e < 8; ++e)
        ph[e] = ((c.mask >> e) & 1) ? 0ull : (unsigned long long) (ctx.pool.d + (size_t) e * ctx.pool.per);
    cudaMemcpy(plan, ph, sizeof(ph), cudaMemcpyHostToDevice);
    cudaMemcpy(planw, ctx.planw, sizeof(ctx.planw), cudaMemcpyHostToDevice);
    const int cpu = c.cpu ? 1 : 0;
    cudaMemcpy(cpu_flag, &cpu, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(cpu_part, ctx.cpu_part_host.data(), kNIn * 4, cudaMemcpyHostToDevice);
    const int sk = c.skip ? 1 : 0;
    cudaMemcpy(skipf, &sk, 4, cudaMemcpyHostToDevice);

    cudaMemset(hq, kSent, hqb);
    cudaMemset(sh_out, kSent, kNIn * 4);
    cudaMemset(ffn, kSent, kNIn * 4);

    MoeDev md{};
    md.plan_ptr = plan;
    md.plan_w = planw;
    md.q6_gu = c.use_scratch ? ctx.scratch : nullptr;
    md.q6_unsafe = c.unsafe != 0;
    md.cpu_flag = cpu_flag;
    md.cpu_part = cpu_part;

    const void* sh_down = nullptr;
    const void* sh_hq = nullptr;
    float* sh_out_arg = nullptr;
    int sh_type = 0;
    switch (c.kind) {
        case 8: sh_down = ctx.sh8; sh_type = 8; sh_hq = ctx.shq; sh_out_arg = sh_out; break;
        case 13: sh_down = ctx.sh13; sh_type = 13; sh_hq = ctx.shq; sh_out_arg = sh_out; break;
        case -1: sh_down = ctx.sh8; sh_type = 8; sh_hq = ctx.shq; break;   // the pair incomplete
        case -2: sh_type = 8; sh_hq = ctx.shq; sh_out_arg = sh_out; break; // the pair incomplete
        default: break;
    }
    set_skip(sk ? skipf : nullptr);
    setenv("MAYA_GLM_Q6_DENSE_GU", env_on ? "1" : "0", 1);

    a.before = q6_dense_stats();
    moe_gate_up(c.gu, md, kK, kNIn, c.n_ff, c.limit, ctx.xq, hq, sh_down, sh_type, sh_hq, kFFs, sh_out_arg,
                nullptr);
    moe_down(ctx.pool.d_type, md, kK, kNIn, c.n_ff, ctx.pool.off_down, hq, sh_down ? sh_out : nullptr, ffn,
             nullptr);
    cudaDeviceSynchronize();
    ck("case calls");
    a.after = q6_dense_stats();

    a.hq.resize(hqb);
    a.sh.resize(kNIn * 4);
    a.ffn.resize(kNIn * 4);
    cudaMemcpy(a.hq.data(), hq, hqb, cudaMemcpyDeviceToHost);
    cudaMemcpy(a.sh.data(), sh_out, kNIn * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(a.ffn.data(), ffn, kNIn * 4, cudaMemcpyDeviceToHost);

    set_skip(nullptr);
    cudaFree(hq);
    cudaFree(sh_out);
    cudaFree(ffn);
    cudaFree(plan);
    cudaFree(planw);
    cudaFree(cpu_flag);
    cudaFree(cpu_part);
    cudaFree(skipf);
    ck("case free");
    return a;
}

static uint64_t reason_count(const Q6DenseStats& s, int idx) {
    switch (idx) {
        case 1: return s.taken;
        case 2: return s.format;
        case 3: return s.shape;
        case 4: return s.scratch;
        case 5: return s.plan;
        case 6: return s.shared;
        case 7: return s.unsafe;
        case 8: return s.shared_type;
        default: return 0;
    }
}

static size_t memdiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t n = std::min(a.size(), b.size());
    size_t d = (a.size() == b.size()) ? 0 : 1;
    for (size_t i = 0; i < n; ++i) d += a[i] != b[i];
    return d;
}
static size_t not_sentinel(const std::vector<uint8_t>& a) {
    size_t n = 0;
    for (uint8_t v : a) n += v != kSent;
    return n;
}

static const char* reason_name(int idx) {
    switch (idx) {
        case 1: return "taken";
        case 2: return "format";
        case 3: return "shape";
        case 4: return "scratch";
        case 5: return "plan";
        case 6: return "shared";
        case 7: return "unsafe";
        case 8: return "shared_type";
        default: return "?";
    }
}

static void check_case(const Ctx& ctx, const Case& c) {
    Arm A = run_arm(ctx, c, false);
    Arm B = run_arm(ctx, c, true);
    char what[256];

    // env off: the entry is not even offered, nothing is counted
    if (A.after.requested != A.before.requested) bad("env off counted a request");

    // the counter must say why the env=1 call did not (or did) enter
    std::snprintf(what, sizeof what, "%s: requested delta", c.name);
    if (B.after.requested != B.before.requested + 1) bad(what);
    std::snprintf(what, sizeof what, "%s: reason %s not counted", c.name, reason_name(c.expect));
    if (reason_count(B.after, c.expect) != reason_count(B.before, c.expect) + 1) bad(what);

    const bool has_sh_out = c.kind == 8 || c.kind == 13 || c.kind == -2;
    size_t hq_d = memdiff(A.hq, B.hq);
    size_t sh_d = has_sh_out ? memdiff(A.sh, B.sh) : 0;
    size_t ffn_d = memdiff(A.ffn, B.ffn);
    size_t sent = 0;
    if (c.skip) {
        // every output of both arms must still be the sentinel: neither kernel may write
        sent = not_sentinel(A.hq) + not_sentinel(B.hq) + not_sentinel(A.ffn) + not_sentinel(B.ffn);
        if (has_sh_out) sent += not_sentinel(A.sh) + not_sentinel(B.sh);
        if (sent) bad("skip wrote an output");
    }
    if (hq_d) bad("routed h differs");
    if (sh_d) bad("shared down rows differ");
    if (ffn_d) bad("final ffn differs");
    std::printf("case %-20s expect=%-11s hq_diff=%zu sh_diff=%zu ffn_diff=%zu%s\n", c.name, reason_name(c.expect),
                hq_d, sh_d, ffn_d, c.skip ? (sent ? " skip_wrote" : " skip_clean") : "");

    // the shared down's own arithmetic: a Q8_0 x q8_1 row dot on the CPU (taken cases with shared type 8)
    if (c.kind == 8 && !c.skip && c.mask == 0 && c.wset == 0) {
        const size_t rb8 = row_bytes(8, kFFs);
        const uint8_t* sh8h = ctx.sh8_host->data();
        const std::vector<uint8_t> shq_host = [&] {
            std::vector<uint8_t> v(kFFs / 32 * 36);
            cudaMemcpy(v.data(), ctx.shq, v.size(), cudaMemcpyDeviceToHost);
            return v;
        }();
        for (int r : {0, 17, 2047, 4095}) {
            double ref = 0.0;
            for (int i = 0; i < kFFs; ++i)
                ref += (double) q8w(sh8h + (size_t) r * rb8 + (size_t) (i / 32) * 34, i) *
                       (double) q8a(shq_host.data() + (size_t) (i / 32) * 36, i);
            float got = 0.f;
            std::memcpy(&got, B.sh.data() + (size_t) r * 4, 4);
            if (!std::isfinite(got) || std::fabs(ref - (double) got) > 2e-3 * (1.0 + std::fabs(ref))) {
                std::printf("FAIL %s: shared row %d cpu_ref=%g got=%g\n", c.name, r, ref, (double) got);
                ++g_fail;
            }
        }
    }
}

// ---------------------------------------------------------------- CPU contribution
static void check_cpu(const Ctx& ctx) {
    Case c;
    c.name = "cpu contribution";
    c.kind = 8;
    c.cpu = 0;
    Arm o0 = run_arm(ctx, c, false);
    c.cpu = 1;
    Arm o1 = run_arm(ctx, c, false);
    Arm n1 = run_arm(ctx, c, true);

    if (o1.hq != o0.hq) bad("cpu changed routed h");
    size_t ffn_d = memdiff(n1.ffn, o1.ffn);
    if (ffn_d) bad("cpu case: new arm ffn differs");
    size_t moved = 0;
    double worst = 0.0;
    for (int i = 0; i < kNIn; ++i) {
        float y0 = 0.f, y1 = 0.f, p = 0.f;
        std::memcpy(&y0, o0.ffn.data() + (size_t) i * 4, 4);
        std::memcpy(&y1, o1.ffn.data() + (size_t) i * 4, 4);
        p = ctx.cpu_part_host[i];
        if (y0 != y1) ++moved;
        const double got = (double) y1 - (double) y0;
        worst = std::max(worst, std::fabs(got - (double) p) / (1.0 + std::fabs((double) p) + std::fabs((double) y0)));
    }
    if (moved < kNIn / 2) bad("cpu part did not reach the ffn");
    if (worst > 1e-4) bad("cpu part reached the ffn with the wrong value");
    std::printf("cpu: rows_moved=%zu worst_rel=%.3g new_arm_ffn_diff=%zu\n", moved, worst, ffn_d);
}

// ---------------------------------------------------------------- timing
static void bench(Ctx& ctx) {
    const size_t hqb = hq_bytes(kNFF);
    void* hq = nullptr;
    float* sh_out = nullptr;
    unsigned long long* plan = nullptr;
    float* planw = nullptr;
    cudaMalloc(&hq, hqb);
    cudaMalloc((void**) &sh_out, kNIn * 4);
    cudaMalloc((void**) &plan, 8 * sizeof(unsigned long long));
    cudaMalloc((void**) &planw, 8 * 4);
    unsigned long long ph[8];
    for (int e = 0; e < 8; ++e) ph[e] = (unsigned long long) (ctx.pool.d + (size_t) e * ctx.pool.per);
    cudaMemcpy(plan, ph, sizeof(ph), cudaMemcpyHostToDevice);
    cudaMemcpy(planw, ctx.planw, sizeof(ctx.planw), cudaMemcpyHostToDevice);
    MoeDev md{};
    md.plan_ptr = plan;
    md.plan_w = planw;
    md.q6_gu = ctx.scratch;
    set_skip(nullptr);

    double med[2][4];
    for (int shared = 0; shared < 2; ++shared) {
        for (int slot = 0; slot < 4; ++slot) {
            const int mode = (slot == 0 || slot == 3) ? 0 : 1;   // ABBA
            setenv("MAYA_GLM_Q6_DENSE_GU", mode ? "1" : "0", 1);
            std::vector<double> v;
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            for (int rep = -5; rep < 30; ++rep) {
                cudaEventRecord(a);
                moe_gate_up(14, md, kK, kNIn, kNFF, 10.f, ctx.xq, hq, shared ? ctx.sh8 : nullptr,
                            shared ? 8 : 0, shared ? ctx.shq : nullptr, kFFs, shared ? sh_out : nullptr, nullptr);
                cudaEventRecord(b);
                cudaEventSynchronize(b);
                float ms = 0.f;
                cudaEventElapsedTime(&ms, a, b);
                if (rep >= 0) v.push_back((double) ms);
            }
            std::sort(v.begin(), v.end());
            med[shared][slot] = v[v.size() / 2];
            cudaEventDestroy(a);
            cudaEventDestroy(b);
            std::printf("timing shared=%d slot=%d mode=%d med_ms=%.9g\n", shared, slot, mode, med[shared][slot]);
            std::fflush(stdout);
        }
    }
    const double old_nosh = 0.5 * (med[0][0] + med[0][3]), new_nosh = 0.5 * (med[0][1] + med[0][2]);
    const double old_sh = 0.5 * (med[1][0] + med[1][3]), new_sh = 0.5 * (med[1][1] + med[1][2]);
    std::printf("benchmark noshared old=%.9g new=%.9g speedup=%.3f\n", old_nosh, new_nosh, old_nosh / new_nosh);
    std::printf("benchmark shared   old=%.9g new=%.9g speedup=%.3f\n", old_sh, new_sh, old_sh / new_sh);
    std::printf("shared_down_cost old_fused=%.9g new_own_launch=%.9g extra=%.9g ms\n", old_sh - old_nosh,
                new_sh - new_nosh, (new_sh - new_nosh) - (old_sh - old_nosh));
    if (!(new_sh < old_sh)) bad("entry with shared not faster");
    cudaFree(hq);
    cudaFree(sh_out);
    cudaFree(plan);
    cudaFree(planw);
    ck("bench free");
}

int main() {
    std::printf("shared_test: Q6 dense entry with a Q8_0 shared expert down\n");
    std::fflush(stdout);

    Ctx ctx;
    ctx.pool = make_pool(14, 14, kNIn, kNFF, 101);
    Pool pool21 = make_pool(21, 13, kNIn, kNFF, 202);
    Pool pool1024 = make_pool(14, 14, kNIn, 1024, 303);

    // shared down weights: Q8_0 (the models' type) and Q5_K (a type the fused tail can dot, the dense entry not)
    const size_t sh8_bytes = (size_t) kNIn * row_bytes(8, kFFs);
    std::vector<uint8_t> sh8h(sh8_bytes);
    g_rng = 404;
    fill_q8_0(sh8h.data(), sh8h.size());
    uint8_t* sh8 = nullptr;
    cudaMalloc((void**) &sh8, sh8_bytes);
    cudaMemcpy(sh8, sh8h.data(), sh8_bytes, cudaMemcpyHostToDevice);
    const size_t sh13_bytes = (size_t) kNIn * row_bytes(13, kFFs);
    std::vector<uint8_t> sh13h(sh13_bytes);
    g_rng = 505;
    fill_rand(sh13h.data(), sh13h.size());
    uint8_t* sh13 = nullptr;
    cudaMalloc((void**) &sh13, sh13_bytes);
    cudaMemcpy(sh13, sh13h.data(), sh13_bytes, cudaMemcpyHostToDevice);

    const std::vector<float> xh = make_act(kNIn, 606, 1.f);
    const std::vector<float> xsh = make_act(kFFs, 707, 1.f);
    float* xf = nullptr;
    cudaMalloc((void**) &xf, kNIn * 4);
    cudaMemcpy(xf, xh.data(), kNIn * 4, cudaMemcpyHostToDevice);
    void* xq = nullptr;
    cudaMalloc(&xq, (size_t) (kNIn / 32) * 36);
    quantize_q8_1(xf, xq, kNIn, nullptr);
    float* xshf = nullptr;
    cudaMalloc((void**) &xshf, kFFs * 4);
    cudaMemcpy(xshf, xsh.data(), kFFs * 4, cudaMemcpyHostToDevice);
    void* shq = nullptr;
    cudaMalloc(&shq, (size_t) (kFFs / 32) * 36);
    quantize_q8_1(xshf, shq, kFFs, nullptr);
    ck("activations");

    float* scratch = nullptr;
    cudaMalloc((void**) &scratch, 8 * 4096 * 4);

    ctx.sh8 = sh8;
    ctx.sh13 = sh13;
    ctx.sh8_host = &sh8h;
    ctx.xq = xq;
    ctx.shq = shq;
    ctx.scratch = scratch;
    g_rng = 808;
    ctx.cpu_part_host.resize(kNIn);
    for (int i = 0; i < kNIn; ++i) ctx.cpu_part_host[i] = (int(rnd() % 2001) - 1000) / 1000.f;

    const float w0[8] = {0.01f, 0.04f, 0.08f, 0.12f, 0.15f, 0.17f, 0.19f, 0.24f};
    const float w1[8] = {0.31f, 0.02f, 0.05f, 0.01f, 0.11f, 0.23f, 0.13f, 0.14f};
    std::memcpy(ctx.planw, w0, sizeof w0);

    {
        Case c;
        c.name = "q6 no shared";               check_case(ctx, c);
        c.name = "q6 no shared mask"; c.mask = 0x55; check_case(ctx, c);
        c.name = "q6 no shared skip"; c.mask = 0; c.skip = 1; check_case(ctx, c);
        c.skip = 0;
        c.name = "q6 shared8"; c.kind = 8;      check_case(ctx, c);
        c.name = "q6 shared8 mask"; c.mask = 0x8a; check_case(ctx, c);
        c.name = "q6 shared8 allnull"; c.mask = 0xff; check_case(ctx, c);
        c.name = "q6 shared8 skip"; c.mask = 0; c.skip = 1; check_case(ctx, c);
        c.skip = 0;
        c.name = "q6 shared8 wset1"; std::memcpy(ctx.planw, w1, sizeof w1); c.wset = 1; check_case(ctx, c);
        std::memcpy(ctx.planw, w0, sizeof w0);
        c.wset = 0;
    }
    // CPU contribution: it rides moe_down, which the entry does not touch
    check_cpu(ctx);
    // fallbacks: each must leave the shipped behaviour and be counted
    {
        Case c;
        c.name = "q6 shared8 unsafe"; c.kind = 8; c.unsafe = 1; c.expect = 7; check_case(ctx, c);
        c.name = "q6 shared13"; c.unsafe = 0; c.kind = 13; c.expect = 8; check_case(ctx, c);
        c.name = "q6 only-down"; c.kind = -1; c.expect = 6; check_case(ctx, c);
        c.name = "q6 only-out"; c.kind = -2; c.expect = 6; check_case(ctx, c);
        c.name = "q6 no scratch"; c.kind = 8; c.use_scratch = 0; c.expect = 4; check_case(ctx, c);
        c.name = "q6 shape nff1024"; c.kind = 0; c.use_scratch = 1; c.n_ff = 1024; c.expect = 3;
        ctx.pool = pool1024;  // this arm's weights and down offset are the 1024-wide ones
        check_case(ctx, c);
        c.n_ff = kNFF;
        c.name = "iq3 gu21"; c.gu = 21; c.kind = 8; c.expect = 2;
        ctx.pool = pool21;
        check_case(ctx, c);
    }
    // timing on the production shape, shared present and absent
    ctx.pool = make_pool(14, 14, kNIn, kNFF, 101);   // fresh copy (the one above is still alive)
    ctx.gu = 14;
    bench(ctx);

    const Q6DenseStats s = q6_dense_stats();
    std::printf("counters requested=%llu taken=%llu format=%llu shape=%llu scratch=%llu plan=%llu shared=%llu "
                "shared_type=%llu unsafe=%llu\n",
                (unsigned long long) s.requested, (unsigned long long) s.taken, (unsigned long long) s.format,
                (unsigned long long) s.shape, (unsigned long long) s.scratch, (unsigned long long) s.plan,
                (unsigned long long) s.shared, (unsigned long long) s.shared_type, (unsigned long long) s.unsafe);
    if (s.taken == 0) bad("taken stayed 0");
    if (s.shared_type == 0) bad("shared_type was never counted");
    if (s.format == 0) bad("format was never counted");
    if (s.shape == 0) bad("shape was never counted");
    if (s.scratch == 0) bad("scratch was never counted");
    if (s.shared == 0) bad("shared was never counted");
    if (s.unsafe == 0) bad("unsafe was never counted");
    if (launch_errors() != 0) bad("launch errors");
    std::printf("launch_errors=%d\n", launch_errors());
    std::printf("RESULT %s (failures=%d)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
