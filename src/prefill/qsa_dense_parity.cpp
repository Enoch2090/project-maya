// src/prefill/qsa_dense_parity.cpp - the MUSA dense-base prompt attention path against the FP32 decode kernel
// (`qsa_decode_attn_batch`) and an FP64 host reference (GPU, synthetic pools, no model), plus its timing.
//
// Usage: qsa_dense_parity [pos0=8192] [nq=5120] [reps=5] [mode=0|1 or real ids file]
//   mode 0: full-width selections shaped like the prompt's (0..2047 + 3 cells from {2048,2049,2050} and
//           {pos-2,pos-1,pos}), alternating mask/tail patterns;
//   mode 1: short context (pos0 + nq <= 2048): identity selections 0..pos (base = pos_last + 1);
//   or a real ids file (int32 p0, nq, cap + nq*cap int32, e.g. from MAYA_QSA_DUMP) - then pos0 comes from it.
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/prefill/qsa_dense.hpp"
#include "strata/prefill/gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
using strata::prefill::Gemm;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
float h2f(uint16_t b) {
    const uint32_t s = (uint32_t)(b & 0x8000u) << 16, e = (b >> 10) & 0x1f, m = b & 0x3ff;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else return ((b & 0x8000u) ? -1.0f : 1.0f) * (float)m * (1.0f / 16777216.0f);
    } else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}
uint16_t f2h(float x) {
    uint32_t f;
    std::memcpy(&f, &x, 4);
    const uint32_t s = (f >> 16) & 0x8000u;
    int e = (int)((f >> 23) & 0xff) - 127 + 15;
    uint32_t m = f & 0x7fffffu;
    if (((f >> 23) & 0xff) == 0xff) return (uint16_t)(s | 0x7c00u | (m ? 0x200u : 0));
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t r = m >> sh;
        if ((m >> (sh - 1)) & 1) r += 1;
        return (uint16_t)(s | r);
    }
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    uint32_t r = m >> 13;
    if (m & 0x1000u) r += 1;
    if (r == 0x400u) { r = 0; ++e; if (e >= 31) return (uint16_t)(s | 0x7c00u); }
    return (uint16_t)(s | ((uint32_t)e << 10) | r);
}
}  // namespace

int main(int argc, char** argv) {
    int64_t pos0 = argc > 1 ? std::atoll(argv[1]) : 8192;
    int64_t nq = argc > 2 ? std::atoll(argv[2]) : 5120;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
    const char* mode_arg = argc > 4 ? argv[4] : "0";
    const bool real_ids = mode_arg[0] == '/';
    const int mode = (real_ids || std::atoi(mode_arg) == 0) ? 0 : 1;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t cap = k::qsa_selection_width(4096, s);

    std::vector<int32_t> ids((size_t)(nq * cap), 0), steps((size_t)(nq * k::kStepCount), 0);
    if (real_ids) {
        std::FILE* f = std::fopen(mode_arg, "rb");
        int32_t hdr[3] = {0, 0, 0};
        if (f == nullptr || std::fread(hdr, 4, 3, f) != 3 || hdr[1] != nq || hdr[2] != cap) {
            std::fprintf(stderr, "bad ids file %s\n", mode_arg);
            return 2;
        }
        pos0 = hdr[0];
        if (std::fread(ids.data(), 4, (size_t)(nq * cap), f) != (size_t)(nq * cap)) return 2;
        std::fclose(f);
        for (int64_t i = 0; i < nq; ++i)
            steps[i * k::kStepCount + k::kStepWidth] = (int32_t)k::qsa_selection_width(pos0 + i + 1, s);
    } else if (mode == 1) {
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t pos = pos0 + i, w = k::qsa_selection_width(pos + 1, s);
            for (int64_t c = 0; c < w; ++c) ids[(size_t)(i * cap + c)] = (int32_t)c;
            steps[i * k::kStepCount + k::kStepWidth] = (int32_t)w;
        }
    } else {
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t pos = pos0 + i;
            const int64_t w = k::qsa_selection_width(pos + 1, s);
            int32_t* sel = ids.data() + i * cap;
            steps[i * k::kStepCount + k::kStepWidth] = (int32_t)w;
            if (w < 2051) {   // identity while the position is inside the base
                for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t)c;
                continue;
            }
            int pat = (int)(i % 4);
            int64_t np = 2048;
            for (int64_t c = 0; c < np; ++c) sel[c] = (int32_t)c;
            // the 3 cells beyond the base: from {2048,2049,2050} u {pos-2,pos-1,pos}, ascending
            int32_t tail[3];
            if (pat == 0) tail[0] = 2048, tail[1] = 2049, tail[2] = 2050;
            else if (pat == 1) tail[0] = 2048, tail[1] = 2049, tail[2] = (int32_t)(pos - 1);
            else if (pat == 2) tail[0] = 2048, tail[1] = (int32_t)(pos - 2), tail[2] = 2050;
            else tail[0] = 2049, tail[1] = 2050, tail[2] = (int32_t)pos;
            std::sort(tail, tail + 3);
            for (int t = 0; t < 3; ++t) sel[np++] = tail[t];
            steps[i * k::kStepCount + k::kStepWidth] = (int32_t)np;
        }
    }
    int64_t max_pos = pos0 + nq;
    for (int64_t i = 0; i < nq; ++i) max_pos = std::max(max_pos, pos0 + i + 1);
    const int64_t ctx = ((max_pos + 4095) / 4096) * 4096;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> kh((size_t)(rows * HD)), vh((size_t)(rows * HD));
    for (auto& x : kh) x = f2h(nd(rng) * 1.5f);
    for (auto& x : vh) x = f2h(nd(rng));
    std::vector<int32_t> table((size_t)pages);
    for (int64_t i = 0; i < pages; ++i) table[(size_t)i] = (int32_t)i;
    std::shuffle(table.begin(), table.end(), rng);
    std::vector<float> q((size_t)(nq * NH * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;

    k::QsaAttnPools pl;
    pl.k_pool = up(kh);
    pl.v_pool = up(vh);
    pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    const int64_t batch = 32;
    ck(cudaMalloc(&d_old, (size_t)(nq * NH * HD * 4)), "malloc");
    ck(cudaMalloc(&d_new, (size_t)(nq * NH * HD * 4)), "malloc");
    ck(cudaMalloc(&scratch, (size_t)(batch * k::qsa_decode_attn_scratch_floats(cap, s) * 4)), "malloc");
    auto old_run = [&]() {
        for (int64_t t0 = 0; t0 < nq; t0 += batch)
            k::qsa_decode_attn_batch(d_q + t0 * NH * HD, pl, d_ids + t0 * cap, d_steps + t0 * k::kStepCount, cap, s,
                                     scratch, d_old + t0 * NH * HD, std::min(batch, nq - t0), nullptr);
    };
    Gemm gm;
    std::string err;
    if (!gm.init(nullptr, 0, err)) { std::fprintf(stderr, "gemm init: %s\n", err.c_str()); return 2; }
    const size_t ws_bytes = strata::prefill::qsa_dense_workspace_bytes(nq);
    void* ws = nullptr;
    ck(cudaMalloc(&ws, ws_bytes), "ws");
    bool refused = false;
    auto new_run = [&]() {
        if (!strata::prefill::qsa_prompt_attn_dense(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, pos0, gm, nullptr, ws,
                                                    ws_bytes)) {
            refused = true;
        }
    };
    old_run();
    new_run();
    ck(cudaDeviceSynchronize(), "run");
    if (refused) {
        std::printf("dense REFUSED (pos0 %lld, nq %lld, mode %d)\n", (long long)pos0, (long long)nq, mode);
        return 2;
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms_old = 0, ms_new = 0;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) old_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_old, e0, e1);
    ms_old /= reps;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) new_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_new, e0, e1);
    ms_new /= reps;

    std::vector<float> o((size_t)(nq * NH * HD)), nw(o.size());
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    // FP64 reference on a sample of queries
    double err_old = 0, err_new = 0, ref_scale = 0, diff_max = 0, diff_sq = 0, osq = 0;
    for (size_t i = 0; i < o.size(); ++i) {
        const double d = (double)o[i] - (double)nw[i];
        diff_max = std::max(diff_max, std::fabs(d));
        diff_sq += d * d;
        osq += (double)o[i] * (double)o[i];
    }
    const int64_t nq_sample = 3;
    for (int64_t ks_i = 0; ks_i < nq_sample; ++ks_i) {
        const int64_t i = nq - 1 - (ks_i * nq) / nq_sample;
        const int64_t w = steps[(size_t)i * k::kStepCount + k::kStepWidth];
        const int32_t* sel = ids.data() + i * cap;
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            std::vector<double> sco((size_t)w);
            double mx = -1e300;
            for (int64_t c = 0; c < w; ++c) {
                const int64_t cell = sel[c], row = ((int64_t)table[(size_t)(cell / PS)] * NKV + kvh) * PS + cell % PS;
                double a = 0;
                for (int64_t d = 0; d < HD; ++d) a += (double)q[(size_t)((i * NH + h) * HD + d)] * h2f(kh[(size_t)(row * HD + d)]);
                sco[(size_t)c] = a / 16.0;
                mx = std::max(mx, sco[(size_t)c]);
            }
            double l = 0;
            for (auto& x : sco) { x = std::exp(x - mx); l += x; }
            for (int64_t d = 0; d < HD; ++d) {
                double a = 0;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t)table[(size_t)(cell / PS)] * NKV + kvh) * PS + cell % PS;
                    a += sco[(size_t)c] * h2f(vh[(size_t)(row * HD + d)]);
                }
                const double r = a / l;
                const size_t at = (size_t)((i * NH + h) * HD + d);
                ref_scale = std::max(ref_scale, std::fabs(r));
                err_old = std::max(err_old, std::fabs((double)o[at] - r));
                err_new = std::max(err_new, std::fabs((double)nw[at] - r));
            }
        }
    }
    const double rms = std::sqrt(diff_sq / (double)o.size()), oscale = std::sqrt(osq / (double)o.size());
    std::printf("dense pos0 %5lld nq %5lld (%s): old %.3f ms  dense %.3f ms (%.2fx); vs FP64 old %.3g dense %.3g "
                "(scale %.3g); dense-old max %.3g (%.2g of scale), rms %.3g\n",
                (long long)pos0, (long long)nq, real_ids ? "real-ids" : (mode == 0 ? "full" : "short"),
                ms_old, ms_new, ms_old / ms_new, err_old, err_new, ref_scale, diff_max, diff_max / std::max(oscale, 1e-9),
                rms);
    return (err_new <= std::max(4.0 * err_old, 1e-5 * ref_scale) && diff_max <= 1e-4 * std::max(oscale, 1e-9)) ? 0 : 1;
}
