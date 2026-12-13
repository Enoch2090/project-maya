// fused_gr_read_multi (the verify window's GR read) against a CPU reference at the model's geometry.
#include "strata/kernels/fused_gr.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
using namespace strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("FAIL %s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }
static float bf16(uint16_t h) { const unsigned s = (h >> 15) & 1u, ex = (h >> 7) & 0xFFu, man = h & 0x7Fu; float v = ex ? std::ldexp(1.0f + man / 128.0f, (int) ex - 127) : std::ldexp(man / 128.0f, -126); return s ? -v : v; }
static float sigmoid_(float x) { return 1.0f / (1.0f + std::exp(-x)); }
int main() {
    const int N = 2560, HC = 4, LR = 320, T = 1;
    std::srand(11);
    auto rnd = [&]() { return ((std::rand() % 20001) - 10000) / 10000.0f; };
    std::vector<float> hR((size_t) T * HC * N), hNorm((size_t) HC * N);
    std::vector<uint16_t> hDown((size_t) LR * HC * N), hUp((size_t) HC * N * LR), hInj((size_t) HC * HC * N);
    for (auto& v : hR) v = rnd() * 0.02f;                       // the embedding's scale
    for (auto& v : hNorm) v = 1.0f + rnd() * 0.1f;
    for (auto& v : hDown) v = __float2bfloat16(rnd() * 0.05f);  // small so the low-rank path stays O(1)
    for (auto& v : hUp) v = __float2bfloat16(rnd() * 0.05f);
    for (auto& v : hInj) v = __float2bfloat16(rnd() * 0.5f);
    float *dR, *dNorm, *dLo, *dRs, *dInj, *dMix, *dXn; uint16_t *dDown, *dUp, *dInjW;
    ck(cudaMalloc(&dR, hR.size() * 4), "R"); ck(cudaMalloc(&dNorm, hNorm.size() * 4), "norm"); ck(cudaMalloc(&dDown, hDown.size() * 2), "down");
    ck(cudaMalloc(&dUp, hUp.size() * 2), "up"); ck(cudaMalloc(&dInjW, hInj.size() * 2), "injw");
    ck(cudaMalloc(&dLo, LR * 4), "lo"); ck(cudaMalloc(&dRs, HC * 4), "rs"); ck(cudaMalloc(&dInj, HC * 4), "inj");
    ck(cudaMalloc(&dMix, (size_t) T * N * 4), "mix"); ck(cudaMalloc(&dXn, (size_t) T * HC * N * 4), "xn");
    ck(cudaMemcpy(dR, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice), "R c"); ck(cudaMemcpy(dNorm, hNorm.data(), hNorm.size() * 4, cudaMemcpyHostToDevice), "n c");
    ck(cudaMemcpy(dDown, hDown.data(), hDown.size() * 2, cudaMemcpyHostToDevice), "d c"); ck(cudaMemcpy(dUp, hUp.data(), hUp.size() * 2, cudaMemcpyHostToDevice), "u c");
    ck(cudaMemcpy(dInjW, hInj.data(), hInj.size() * 2, cudaMemcpyHostToDevice), "i c");
    FusedGrArgs a{};
    a.R = dR; a.R_out = dR; a.apply = false; a.w_norm = dNorm; a.w_down = dDown; a.w_up = dUp; a.w_inject = dInjW;
    a.eps = 1e-6f; a.lo = dLo; a.rs = dRs; a.inject_out = dInj; a.mixed = dMix;
    FusedGrArgs arr[kFusedGrMaxT]; arr[0] = a;
    fused_gr_read_multi(arr, T, dXn, nullptr, nullptr, 0);
    ck(cudaDeviceSynchronize(), "sync");
    std::printf("fused_gr_read_multi: %s\n", cudaGetErrorString(cudaGetLastError()));
    std::vector<float> hMix((size_t) T * N), hXn((size_t) T * HC * N), hRs(HC), hLo(LR), hInjOut(HC);
    ck(cudaMemcpy(hMix.data(), dMix, hMix.size() * 4, cudaMemcpyDeviceToHost), "mix back");
    ck(cudaMemcpy(hXn.data(), dXn, hXn.size() * 4, cudaMemcpyDeviceToHost), "xn back");
    ck(cudaMemcpy(hRs.data(), dRs, HC * 4, cudaMemcpyDeviceToHost), "rs back"); ck(cudaMemcpy(hLo.data(), dLo, LR * 4, cudaMemcpyDeviceToHost), "lo back");
    ck(cudaMemcpy(hInjOut.data(), dInj, HC * 4, cudaMemcpyDeviceToHost), "inj back");
    // ---- reference: per stream c: xn = R * norm * rsqrt(mean(sq(R*norm))); lo = down @ xn; mixed = up @ lo; + inject @ xn
    std::vector<float> rxn((size_t) HC * N), rlo(LR), rmix(N);
    for (int c = 0; c < HC; ++c) {
        double sq = 0; for (int i = 0; i < N; ++i) { const float v = hR[(size_t) c * N + i] * hNorm[(size_t) c * N + i]; rxn[(size_t) c * N + i] = v; sq += (double) v * v; }
        const float rs = 1.0f / std::sqrt((float) (sq / N) + 1e-6f);
        std::printf("stream %d: rs gpu %.6g ref %.6g\n", c, hRs[(size_t) c], rs);
        for (int i = 0; i < N; ++i) rxn[(size_t) c * N + i] *= rs;
    }
    for (int l = 0; l < LR; ++l) { double acc = 0; for (int c = 0; c < HC; ++c) for (int i = 0; i < N; ++i) acc += (double) bf16(hDown[(size_t) l * HC * N + (size_t) c * N + i]) * rxn[(size_t) c * N + i]; rlo[(size_t) l] = (float) acc; }
    double lo_worst = 0, lo_max = 0; for (int l = 0; l < LR; ++l) { lo_worst = std::fmax(lo_worst, std::fabs(hLo[(size_t) l] - rlo[(size_t) l])); lo_max = std::fmax(lo_max, std::fabs(rlo[(size_t) l])); }
    std::printf("lo (down @ xn): max|gpu-ref| %.4g of |ref|max %.4g -> %s\n", lo_worst, lo_max, lo_worst < 1e-2 * std::fmax(1.0, lo_max) ? "ok" : "WRONG");
    for (int i = 0; i < N; ++i) { double acc = 0; for (int c = 0; c < HC; ++c) for (int l = 0; l < LR; ++l) acc += (double) bf16(hUp[((size_t) c * N + i) * LR + (size_t) l]) * rlo[(size_t) l]; rmix[(size_t) i] = (float) acc; }
    for (int c = 0; c < HC; ++c) { double acc = 0; for (int i = 0; i < N; ++i) acc += (double) bf16(hInj[(size_t) c * HC * N + (size_t) c * N + i]) * rxn[(size_t) c * N + i]; std::printf("inject[%d]: gpu %.6g ref %.6g\n", c, hInjOut[(size_t) c], acc); }
    double m_worst = 0, m_max = 0; for (int i = 0; i < N; ++i) { m_worst = std::fmax(m_worst, std::fabs(hMix[(size_t) i] - rmix[(size_t) i])); m_max = std::fmax(m_max, std::fabs(rmix[(size_t) i])); }
    std::printf("mixed (up @ lo): max|gpu-ref| %.4g of |ref|max %.4g -> %s\n", m_worst, m_max, m_worst < 2e-2 * std::fmax(1.0, m_max) ? "PASS" : "FAIL");
    std::printf("xn[0..3] gpu %.5g %.5g %.5g %.5g ref %.5g %.5g %.5g %.5g\n", hXn[0], hXn[1], hXn[2], hXn[3], rxn[0], rxn[1], rxn[2], rxn[3]);
    return 0;
}
