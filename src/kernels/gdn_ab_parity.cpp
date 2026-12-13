// prefill's gate/beta kernels against the verify window's gdn_ab_multi, same inputs, GPU against GPU.
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

using namespace strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("FAIL %s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }
static void show(const char* name, const std::vector<float>& a) {
    std::printf("   %-34s", name);
    for (int i = 0; i < 6; ++i) std::printf(" %.4g", (double) a[(size_t) i]);
    int bad = 0; double mx = 0; for (float v : a) { if (!std::isfinite(v)) ++bad; else mx = std::fmax(mx, std::fabs((double) v)); }
    std::printf("   | nonfinite %d, max|.| %.4g\n", bad, mx);
}
static double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) { d += std::fabs((double) a[i] - (double) b[i]); m += std::fabs((double) b[i]); }
    return d / (m > 1e-30 ? m : 1e-30);
}
int main() {
    const int N = 2560, HV = 48;
    std::srand(21);
    auto rnd = [&]() { return ((std::rand() % 20001) - 10000) / 10000.0f; };
    auto bf = [&](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u >> 16) & 0xFFFF); };
    std::vector<float> x((size_t) N), dt((size_t) HV), A((size_t) HV);
    std::vector<uint16_t> wa((size_t) HV * N), wb((size_t) HV * N);
    for (auto& v : x) v = rnd(); for (auto& v : dt) v = rnd() * 0.1f; for (auto& v : A) v = rnd() * 4.0f + 0.5f;
    for (auto& v : wa) v = bf(rnd() * 0.05f); for (auto& v : wb) v = bf(rnd() * 0.05f);
    float *dx, *ddt, *dA, *g[4], *b[4], *alpha;
    ck(cudaMalloc(&dx, N * 4), "x"); ck(cudaMalloc(&ddt, HV * 4), "dt"); ck(cudaMalloc(&dA, HV * 4), "A"); ck(cudaMalloc(&alpha, HV * 4), "alpha");
    for (int i = 0; i < 4; ++i) { ck(cudaMalloc(&g[i], HV * 4), "g"); ck(cudaMalloc(&b[i], HV * 4), "b"); ck(cudaMemset(g[i], 0, HV * 4), "g0"); ck(cudaMemset(b[i], 0, HV * 4), "b0"); }
    uint16_t *dwa, *dwb; ck(cudaMalloc(&dwa, wa.size() * 2), "wa"); ck(cudaMalloc(&dwb, wb.size() * 2), "wb");
    ck(cudaMemcpy(dx, x.data(), N * 4, cudaMemcpyHostToDevice), "x c"); ck(cudaMemcpy(ddt, dt.data(), HV * 4, cudaMemcpyHostToDevice), "dt c");
    ck(cudaMemcpy(dA, A.data(), HV * 4, cudaMemcpyHostToDevice), "A c"); ck(cudaMemcpy(dwa, wa.data(), wa.size() * 2, cudaMemcpyHostToDevice), "wa c");
    ck(cudaMemcpy(dwb, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice), "wb c");
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");

    gdn_ab_multi(dx, dwa, dwb, ddt, dA, g[0], b[0], N, HV, 1, s); ck(cudaStreamSynchronize(s), "s0");
    const cudaError_t e1 = cudaGetLastError();
    fused_gdn_ab(dx, dwa, dwb, ddt, dA, g[1], b[1], N, HV, s); ck(cudaStreamSynchronize(s), "s1");
    const cudaError_t e2 = cudaGetLastError();
    bf16_gemv_fp32_mmvf(dx, dwb, b[2], N, HV, s); bf16_gemv_fp32_mmvf(dx, dwa, alpha, N, HV, s); ck(cudaStreamSynchronize(s), "s2");
    native_gdn_beta_gate(b[2], HV, s); native_gdn_gate(alpha, ddt, dA, g[2], HV, s); ck(cudaStreamSynchronize(s), "s3");
    const cudaError_t e3 = cudaGetLastError();

    std::vector<float> hg[4], hb[4];
    for (int i = 0; i < 4; ++i) {
        hg[i].resize(HV); hb[i].resize(HV);
        ck(cudaMemcpy(hg[i].data(), g[i], HV * 4, cudaMemcpyDeviceToHost), "g b"); ck(cudaMemcpy(hb[i].data(), b[i], HV * 4, cudaMemcpyDeviceToHost), "b b");
    }
    std::printf("beta (the verify window's gdn_ab_multi is the reference; it must lie in (0, 1)):\n");
    show("gdn_ab_multi", hb[0]);
    if (e1 != cudaSuccess) std::printf("   gdn_ab_multi: %s\n", cudaGetErrorString(e1));
    std::printf("   fused_gdn_ab (prefill, fused_pre): rel %.3e vs reference %s\n", rel(hb[1], hb[0]), rel(hb[1], hb[0]) < 1e-4 ? "" : "*** WRONG ***");
    show("fused_gdn_ab", hb[1]);
    std::printf("   gemv + native_gdn_beta_gate:      rel %.3e vs reference %s\n", rel(hb[2], hb[0]), rel(hb[2], hb[0]) < 1e-4 ? "" : "*** WRONG ***");
    show("gemv + native_gdn_beta_gate", hb[2]);
    std::printf("gate (log-decay; must be <= 0):\n");
    show("gdn_ab_multi", hg[0]);
    std::printf("   fused_gdn_ab: rel %.3e vs reference %s\n", rel(hg[1], hg[0]), rel(hg[1], hg[0]) < 1e-4 ? "" : "*** WRONG ***");
    show("fused_gdn_ab", hg[1]);
    if (e2 != cudaSuccess) std::printf("   fused_gdn_ab: %s\n", cudaGetErrorString(e2));
    std::printf("   gemv + native_gdn_gate: rel %.3e vs reference %s\n", rel(hg[2], hg[0]), rel(hg[2], hg[0]) < 1e-4 ? "" : "*** WRONG ***");
    show("gemv + native_gdn_gate", hg[2]);
    if (e3 != cudaSuccess) std::printf("   native path: %s\n", cudaGetErrorString(e3));
    (void) g[3]; (void) b[3];
    return 0;
}
