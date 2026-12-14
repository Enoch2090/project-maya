// src/kernels/qsa_prompt_attn_parity.cpp - perf-review D-1: the tensor-core prompt attention (qsa_prompt_attn.hpp)
// against the FP32 kernel it replaces (`qsa_decode_attn_batch`) and an FP64 host reference (GPU, synthetic, no model).
//
// Int8 and FP16 pools with random codes, scales and queries; selections shaped like the prompt path's (the 2,051
// widest, a recent window plus older cells that drift slowly from one query to the next, so neighbours share most
// of them as they do in a real prompt; short contexts take every cell). Checks:
//   1. against FP64, the new kernel's error is no larger than a small multiple of the old kernel's (both FP32 math);
//   2. the new and old outputs agree to a relative 1e-4 of the output scale;
// then times both over a prompt chunk (the old one in batches of 32, as prefill.cpp calls it) and prints the
// logical K/V bandwidth each one reaches (the per-query 2,051-cell selections' bytes over the chunk's time).
//
// Also: `real_ids_file` (bin: int32 p0, nq, cap + nq*cap int32, e.g. extracted from MAYA_QSA_DUMP) replaces the
// synthetic selections with real ones (identical neighbours -> the tile kernel's union fast path); and on MUSA the
// int8 case reports that the FP16-only tile kernel refuses (the old kernel runs there, as the engine does).
// Usage: qsa_prompt_attn_parity [context=32768] [queries=2048] [reps=5] [real_ids_file]
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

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
// portable half <-> float (the parity tool's host pass has no __half on MUSA/CUDA builds alike)
float h2f(uint16_t b) {
    const uint32_t s = (uint32_t) (b & 0x8000u) << 16, e = (b >> 10) & 0x1f, m = b & 0x3ff;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else return ((b & 0x8000u) ? -1.0f : 1.0f) * (float) m * (1.0f / 16777216.0f);   // subnormal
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
    int e = (int) ((f >> 23) & 0xff) - 127 + 15;
    uint32_t m = f & 0x7fffffu;
    if (((f >> 23) & 0xff) == 0xff) return (uint16_t) (s | 0x7c00u | (m ? 0x200u : 0));
    if (e <= 0) {
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t r = m >> sh;
        if ((m >> (sh - 1)) & 1) r += 1;
        return (uint16_t) (s | r);
    }
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    uint32_t r = m >> 13;
    if (m & 0x1000u) r += 1;
    if (r == 0x400u) { r = 0; ++e; if (e >= 31) return (uint16_t) (s | 0x7c00u); }
    return (uint16_t) (s | ((uint32_t) e << 10) | r);
}

int run(int fmt, int64_t ctx, int64_t nq, int reps, const char* ids_file) {   // fmt 1 int8, 0 fp16
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(1234 + fmt);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    // pools; page table a shuffled permutation (the readers must follow it)
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs, kh, vh;
    if (fmt == 1) {
        kq.resize(rows * HD); vq.resize(rows * HD); ks.resize(rows * 4); vs.resize(rows * 4);
        for (auto& x : kq) x = (int8_t) code(rng);
        for (auto& x : vq) x = (int8_t) code(rng);
        for (auto& x : ks) x = f2h(sc(rng));
        for (auto& x : vs) x = f2h(sc(rng));
    } else {
        kh.resize(rows * HD); vh.resize(rows * HD);
        for (auto& x : kh) x = f2h(nd(rng) * 1.5f);
        for (auto& x : vh) x = f2h(nd(rng));
    }
    std::vector<int32_t> table(pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    const int64_t cap = k::qsa_selection_width(4096, s);   // 2051: the widest selection (ctx 32K and below)
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    std::vector<float> q((size_t) (nq * NH * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;
    int64_t total_cells = 0;
    if (ids_file == nullptr) {
        std::vector<int32_t> old_cells;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t pos = ctx - nq + i, nkv = pos + 1;
            const int64_t w = k::qsa_selection_width(nkv, s);
            int32_t* sel = ids.data() + i * cap;
            steps[i * k::kStepCount + k::kStepWidth] = (int32_t) w;
            total_cells += w;
            if (w == nkv) {
                for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t) c;
                continue;
            }
            const int64_t recent = 512, older = w - recent;
            if ((int64_t) old_cells.size() != older) {   // the older cells: a set that drifts ~3% per query
                std::vector<int32_t> all((size_t) (nkv - recent));
                for (int64_t c = 0; c < nkv - recent; ++c) all[c] = (int32_t) c;
                std::shuffle(all.begin(), all.end(), rng);
                old_cells.assign(all.begin(), all.begin() + older);
            } else {
                std::uniform_int_distribution<int64_t> pick(0, older - 1), any(0, nkv - recent - 1);
                for (int r = 0; r < older / 32; ++r) {
                    const int32_t c = (int32_t) any(rng);
                    if (std::find(old_cells.begin(), old_cells.end(), c) == old_cells.end()) old_cells[pick(rng)] = c;
                }
            }
            std::vector<int32_t> v(old_cells);
            for (int64_t c = nkv - recent; c < nkv; ++c) v.push_back((int32_t) c);
            std::sort(v.begin(), v.end());
            std::copy(v.begin(), v.end(), sel);
        }
    } else {
        std::FILE* f = std::fopen(ids_file, "rb");
        if (f == nullptr) { std::fprintf(stderr, "cannot open %s\n", ids_file); std::exit(2); }
        int32_t hdr[3] = {0, 0, 0};
        if (std::fread(hdr, 4, 3, f) != 3 || hdr[1] != nq || hdr[2] != cap) {
            std::fprintf(stderr, "%s: header says nq %d cap %d (expected %lld %lld)\n", ids_file, hdr[1], hdr[2],
                         (long long) nq, (long long) cap);
            std::exit(2);
        }
        if (std::fread(ids.data(), 4, (size_t) (nq * cap), f) != (size_t) (nq * cap)) {
            std::fprintf(stderr, "%s: short read\n", ids_file);
            std::exit(2);
        }
        std::fclose(f);
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = k::qsa_selection_width(hdr[0] + i + 1, s);
            steps[i * k::kStepCount + k::kStepWidth] = (int32_t) w;
            total_cells += w;
        }
    }
    const int64_t cell_kvh_bytes = fmt == 1 ? 528 : 1024;   // K row + V row (+ scales for int8)
    const double logical_bytes = (double) total_cells * (double) NKV * (double) cell_kvh_bytes;
    k::QsaAttnPools pl;
    if (fmt == 1) { pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs); }
    else { pl.k_pool = up(kh); pl.v_pool = up(vh); }
    pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    const int64_t batch = 32;
    ck(cudaMalloc(&d_old, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&d_new, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&scratch, batch * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc");
    auto old_run = [&]() {
        for (int64_t t0 = 0; t0 < nq; t0 += batch)
            k::qsa_decode_attn_batch(d_q + t0 * NH * HD, pl, d_ids + t0 * cap, d_steps + t0 * k::kStepCount, cap, s,
                                     scratch, d_old + t0 * NH * HD, std::min(batch, nq - t0), nullptr);
    };
    bool refused = false;
    auto new_run = [&]() {
        if (!k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, nullptr)) { refused = true; return; }
    };
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    old_run();
    new_run();
    ck(cudaDeviceSynchronize(), "run");
    float ms_old = 0, ms_new = 0;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) old_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_old, e0, e1);
    ms_old /= reps;
    if (refused) {
        std::printf("%-14s ctx %5lld, %5lld queries: new kernel REFUSED (old path runs); old %.3f ms, logical %.1f GB/s\n",
                    ids_file ? "fp16-real-ids" : (fmt == 1 ? "int8" : "fp16"), (long long) ctx, (long long) nq, ms_old,
                    logical_bytes / (ms_old * 1e-3) / 1e9);
        cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree(d_old); cudaFree(d_new);
        cudaFree(scratch);
        cudaFree((void*) pl.k_q); cudaFree((void*) pl.v_q); cudaFree((void*) pl.k_scale); cudaFree((void*) pl.v_scale);
        cudaFree((void*) pl.k_pool); cudaFree((void*) pl.v_pool); cudaFree((void*) pl.page_table);
        return 0;
    }
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) new_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_new, e0, e1);
    ms_new /= reps;
    std::vector<float> o((size_t) (nq * NH * HD)), nw(o.size());
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    // 1. FP64 reference on a sample of queries
    double err_old = 0, err_new = 0, ref_scale = 0;
    const int64_t nq_sample = ids_file ? 8 : 16;
    for (int64_t ks_i = 0; ks_i < nq_sample; ++ks_i) {
        const int64_t i = ids_file ? (nq - 1 - ks_i) : (ks_i * nq / nq_sample);
        const int64_t w = steps[i * k::kStepCount + k::kStepWidth];
        const int32_t* sel = ids.data() + i * cap;
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            std::vector<double> sco((size_t) w);
            double mx = -1e300;
            for (int64_t c = 0; c < w; ++c) {
                const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                double a = 0;
                for (int64_t d = 0; d < HD; ++d) {
                    const double kv = fmt == 1 ? (double) kq[row * HD + d] * h2f(ks[row * 4 + d / 64]) : h2f(kh[row * HD + d]);
                    a += (double) q[(i * NH + h) * HD + d] * kv;
                }
                sco[c] = a / 16.0;
                mx = std::max(mx, sco[c]);
            }
            double l = 0;
            for (auto& x : sco) { x = std::exp(x - mx); l += x; }
            for (int64_t d = 0; d < HD; ++d) {
                double a = 0;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    const double vv = fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64]) : h2f(vh[row * HD + d]);
                    a += sco[c] * vv;
                }
                const double r = a / l;
                const size_t at = (size_t) ((i * NH + h) * HD + d);
                ref_scale = std::max(ref_scale, std::fabs(r));
                err_old = std::max(err_old, std::fabs(o[at] - r));
                err_new = std::max(err_new, std::fabs(nw[at] - r));
            }
        }
    }
    // 2. new vs old everywhere
    double diff = 0, scale = 0;
    for (size_t i = 0; i < o.size(); ++i) {
        diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
    }
    // The fast kernels sum the same products in a different FP32 order from the reference (and from each
    // other): muBLAS f16 GEMM measured 8.8e-7 (q.k, K=256) and 4.3e-6 (p.v, K=2051) of scale against a double
    // reference, and the WMMA tile kernel 6.6e-6 of scale.  That accumulation floor is what the gate allows;
    // the old kernel's 2e-6 is just a luckier order, so 4x the old error (7.6e-6 here) is below the floor.
    const bool ok1 = err_new <= std::max(4.0 * err_old, 1e-5 * ref_scale);
    const bool ok2 = diff <= 1e-4 * scale;
    std::printf("%s %-14s ctx %5lld, %5lld queries: vs FP64 old %.3g new %.3g (scale %.3g); new vs old %.3g (%.2g of "
                "scale); old %.3f ms (%.1f GB/s logical) -> new %.3f ms (%.1f GB/s logical); %.2fx\n",
                ok1 && ok2 ? "PASS" : "FAIL", ids_file ? "fp16-real-ids" : (fmt == 1 ? "int8" : "fp16"),
                (long long) ctx, (long long) nq, err_old, err_new, ref_scale, diff, diff / scale, ms_old,
                logical_bytes / (ms_old * 1e-3) / 1e9, ms_new, logical_bytes / (ms_new * 1e-3) / 1e9, ms_old / ms_new);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree(d_old); cudaFree(d_new);
    cudaFree(scratch);
    cudaFree((void*) pl.k_q); cudaFree((void*) pl.v_q); cudaFree((void*) pl.k_scale); cudaFree((void*) pl.v_scale);
    cudaFree((void*) pl.k_pool); cudaFree((void*) pl.v_pool); cudaFree((void*) pl.page_table);
    return ok1 && ok2 ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 32768;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 2048;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
    const char* real_ids = argc > 4 ? argv[4] : nullptr;
    int fails = 0;
    fails += run(1, ctx, nq, reps, nullptr);
    fails += run(0, ctx, nq, reps, nullptr);
    fails += run(0, 1500, std::min<int64_t>(nq, 1500), reps, nullptr);   // short context: every cell; widths vary
    fails += run(0, 2100, std::min<int64_t>(nq, 256), reps, nullptr);    // the identity-to-sparse edge
    if (real_ids != nullptr) {
        std::FILE* f = std::fopen(real_ids, "rb");
        int32_t hdr[3] = {0, 0, 0};
        if (f == nullptr || std::fread(hdr, 4, 3, f) != 3) {
            std::fprintf(stderr, "cannot read %s\n", real_ids);
            return 2;
        }
        std::fclose(f);
        fails += run(0, ctx, hdr[1], reps, real_ids);   // real selections (identical neighbours -> union fast path)
    }
    std::printf("FAILURES: %d\n", fails);
    return fails;
}
