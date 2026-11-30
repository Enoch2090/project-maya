// tools/experiments/nonmoe8/mv_shape_bench.cu - the dense GEMV (glmf::mv) at Maya-L's REAL decode shapes, with
// the four MAYA_GLM_MV_SHAPE parameters (r, u, wpb, lds) swept on one card.  Model-free: synthetic weights of the
// same type and shape as the pack's tensors, several copies so the launch runs off the last-level cache.
//
// The engine's own job batches (src/core/glm_fast_path.cu fast_layers KDA branch, fast_dsa, glm_dsa_mixer.hpp):
//   kda_proj     Q6_K 4096->8192 x3, BF16 4096->128 x2, BF16 4096->64     85.2 MB   (31 layers a token)
//   kda_out      Q6_K 8192->4096                                          27.5 MB   (31 layers)
//   dsa_proj     Q6_K 4096->1536, Q6_K 4096->512, Q8_0 4096->128 x2, Q8_0 4096->32   8.1 MB
//   dsa_q        Q6_K 1536->16384, Q8_0 1536->4096                        27.3 MB   (11 layers)
//   dsa_out      Q6_K 16384->4096                                         55.1 MB   (11 layers)
//   router_shexp F32 4096->288, Q6_K 4096->2048 x2                        18.5 MB   (42 layers)
//   head         Q6_K 4096->154880                                       520.4 MB   (1-2 a round)
//
//   mv_shape_bench [dev] [--cases a,b] [--reps N]
// One CSV row per (case, r, u, wpb, lds): us per launch, GB/s, 1e9 values/s.
#include "strata/kernels/glm_expert_bench.hpp"
#include "strata/kernels/glm_fast.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace gf = strata::kernels::glmf;

namespace {

uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

void put_half(uint8_t* p, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint16_t h = (uint16_t) (((u >> 16) & 0x8000) | ((((u >> 23) & 0xff) - 112) << 10) | ((u >> 13) & 0x3ff));
    std::memcpy(p, &h, 2);
}

// random raw blocks with sane scales (the d fields as small FP16 values), as tests/glm_mv_bench.cu does
std::vector<uint8_t> random_rows(int type, int n_in, int n_out, uint64_t seed) {
    const size_t rb = gf::row_bytes(type, n_in);
    std::vector<uint8_t> w(rb * (size_t) n_out);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) mix(seed * 7919u + i);
    for (int r = 0; r < n_out; ++r) {
        uint8_t* row = w.data() + rb * (size_t) r;
        if (type == 8)   // Q8_0: d + 32 int8
            for (int b = 0; b < n_in / 32; ++b) put_half(row + b * 34, 0.01f);
        if (type == 14)   // Q6_K: d is the last field
            for (int b = 0; b < n_in / 256; ++b) put_half(row + b * 210 + 208, 0.01f);
        if (type == gf::kTypeBF16)
            for (int i = 0; i < n_in; ++i) {
                const float f = (float) ((int) (mix((uint64_t) r * n_in + i + seed) % 2001) - 1000) * 1e-5f;
                uint32_t u;
                std::memcpy(&u, &f, 4);
                const uint16_t b = (uint16_t) (u >> 16);
                std::memcpy(row + 2 * i, &b, 2);
            }
    }
    return w;
}

struct Job {
    int type, n_in, n_out;
};
struct Case {
    const char* name;
    std::vector<Job> jobs;
    int copies;   // weight copies to cycle over the timed launches (keeps the launch off the last-level cache)
};

const std::vector<Case>& cases() {
    static const std::vector<Case> c = {
        {"kda_proj", {{14, 4096, 8192}, {14, 4096, 8192}, {14, 4096, 8192}, {gf::kTypeBF16, 4096, 128},
                      {gf::kTypeBF16, 4096, 128}, {gf::kTypeBF16, 4096, 64}}, 2},
        {"kda_out", {{14, 8192, 4096}}, 4},
        {"dsa_proj", {{14, 4096, 1536}, {14, 4096, 512}, {8, 4096, 128}, {8, 4096, 128}, {8, 4096, 32}}, 8},
        {"dsa_q", {{14, 1536, 16384}, {8, 1536, 4096}}, 4},
        {"dsa_out", {{14, 16384, 4096}}, 2},
        {"router_shexp", {{0, 4096, 288}, {14, 4096, 2048}, {14, 4096, 2048}}, 4},
        {"head", {{14, 4096, 154880}}, 1},
    };
    return c;
}

double case_mb(const Case& c) {
    double b = 0.0;
    for (const Job& j : c.jobs) b += (double) gf::row_bytes(j.type, j.n_in) * (double) j.n_out;
    return b / 1048576.0;
}

double case_values(const Case& c) {
    double v = 0.0;
    for (const Job& j : c.jobs) v += (double) j.n_in * (double) j.n_out;
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    int reps = 20;
    std::string only;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc) reps = std::max(3, std::atoi(argv[++i]));
        else if (a == "--cases" && i + 1 < argc) only = argv[++i];
        else dev = std::atoi(a.c_str());
    }
    if (cudaSetDevice(dev) != cudaSuccess) {
        std::fprintf(stderr, "mv_shape_bench: cudaSetDevice(%d) failed\n", dev);
        return 2;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    std::fprintf(stderr, "mv_shape_bench: device %d = %s, %d SMs, %.1f GB\n", dev, prop.name, prop.multiProcessorCount,
                 (double) prop.totalGlobalMem / 1073741824.0);

    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int NIN = 16384;   // the widest activation (dsa_out's 16384); every job reads its own n_in of it
    float* x = nullptr;
    void* xq = nullptr;
    const size_t xq_s = (size_t) NIN / 32 * 36;
    cudaMalloc(&x, (size_t) NIN * sizeof(float));
    cudaMalloc(&xq, xq_s);
    std::vector<float> xh((size_t) NIN);
    for (size_t i = 0; i < xh.size(); ++i) xh[i] = (float) ((int) (mix(0x5000 + i) % 2001) - 1000) * 1e-3f;
    cudaMemcpy(x, xh.data(), xh.size() * sizeof(float), cudaMemcpyHostToDevice);
    gf::quantize_q8_1(x, xq, NIN, s);
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        std::fprintf(stderr, "mv_shape_bench: the activation setup failed\n");
        return 2;
    }

    std::printf("case,r,u,wpb,lds,us,GBs,Gs,MB\n");
    const int rs[] = {1, 2, 4};
    const int us[] = {1, 2, 4};
    const int wpbs[] = {4, 8};
    const int ldss[] = {-1, 0, 1};
    for (const Case& c : cases()) {
        if (!only.empty() && only.find(c.name) == std::string::npos) continue;
        const double mb = case_mb(c);
        const double vals = case_values(c);
        std::vector<std::vector<void*>> w(c.jobs.size());
        for (size_t j = 0; j < c.jobs.size(); ++j) {
            const Job& jb = c.jobs[j];
            const std::vector<uint8_t> wh = random_rows(jb.type, jb.n_in, jb.n_out, 1000 + (uint64_t) j);
            for (int k = 0; k < c.copies; ++k) {
                void* p = nullptr;
                if (cudaMalloc(&p, wh.size()) != cudaSuccess) {
                    std::fprintf(stderr, "mv_shape_bench: %s copy %d (%zu B) did not allocate\n", c.name, k, wh.size());
                    return 2;
                }
                cudaMemcpy(p, wh.data(), wh.size(), cudaMemcpyHostToDevice);
                w[j].push_back(p);
            }
        }
        int max_out = 0;
        for (const Job& j : c.jobs) max_out = std::max(max_out, j.n_out);
        float* y = nullptr;
        cudaMalloc(&y, (size_t) max_out * sizeof(float));

        for (const int r : rs)
            for (const int u : us)
                for (const int wpb : wpbs)
                    for (const int lds : ldss) {
                        gf::hip_expert_bench::mv_config(r, u, wpb, lds);
                        const auto run = [&](int rep) {
                            std::vector<gf::MvJob> mj(c.jobs.size());
                            for (size_t j = 0; j < c.jobs.size(); ++j) {
                                const Job& jb = c.jobs[j];
                                gf::MvJob m{};
                                m.w = w[j][(size_t) rep % (size_t) c.copies];
                                m.xq = xq;
                                m.xf = x;
                                m.y = y;
                                m.alpha = 1.0f;
                                m.type = jb.type;
                                m.n_in = jb.n_in;
                                m.n_out = jb.n_out;
                                mj[j] = m;
                            }
                            gf::mv(mj.data(), (int) mj.size(), s);
                        };
                        for (int i = 0; i < 3; ++i) run(i);
                        cudaStreamSynchronize(s);
                        cudaEventRecord(e0, s);
                        for (int i = 0; i < reps; ++i) run(i);
                        cudaEventRecord(e1, s);
                        cudaEventSynchronize(e1);
                        float ms = 0;
                        cudaEventElapsedTime(&ms, e0, e1);
                        const double one = 1000.0 * (double) ms / reps;
                        std::printf("%s,%d,%d,%d,%d,%.3f,%.1f,%.1f,%.2f\n", c.name, r, u, wpb, lds, one,
                                    mb * 1048576.0 / (one * 1e3), vals / (one * 1e3), mb);
                        std::fflush(stdout);
                    }
        for (auto& v : w)
            for (void* p : v) cudaFree(p);
        cudaFree(y);
    }
    cudaFree(x);
    cudaFree(xq);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(s);
    return 0;
}
