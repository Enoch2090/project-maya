// The three single-token GDN step kernels prefill may use, against gdn_step (the one gdn_parity verifies):
// native_gdn_step, fused_gdn_step_norm, and for completeness the verify window's gdn_step_norm_multi.
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

using namespace strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("FAIL %s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }
static double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) { d += std::fabs((double) a[i] - (double) b[i]); m += std::fabs((double) b[i]); }
    return d / (m > 1e-30 ? m : 1e-30);
}
static int nonfinite(const std::vector<float>& a) { int n = 0; for (float v : a) if (!std::isfinite(v)) ++n; return n; }

int main() {
    const int S = 128, h_k = 16, h_v = 48, ZV = h_v * S;
    std::srand(17);
    auto rnd = [&]() { return ((std::rand() % 20001) - 10000) / 10000.0f; };
    for (int pass = 0; pass < 2; ++pass) {                 // 0: the state a reset leaves (zeros); 1: a warmed state
        std::vector<float> q((size_t) h_k * S), k((size_t) h_k * S), v((size_t) ZV), gate((size_t) h_v), beta((size_t) h_v), z((size_t) ZV),
            st0((size_t) S * h_v * S, 0.0f);
        for (auto& x : q) x = rnd() * 0.25f;               // q, k after their L2 norms (unit norm a 128-vector)
        for (auto& x : k) x = rnd() * 0.25f;
        for (auto& x : v) x = rnd() * 0.5f;
        for (auto& x : gate) x = -rnd() * 8.0f;            // log-decay, at most 0
        for (auto& x : beta) x = 0.2f + rnd() * 0.8f;
        for (auto& x : z) x = rnd() * 2.0f;
        if (pass == 1) for (auto& x : st0) x = rnd() * 0.1f;

        const size_t nst = st0.size(), no = ZV;
        float *dq, *dk, *dv, *dg, *db, *dz, *dst, *dout;
        ck(cudaMalloc(&dq, q.size() * 4), "q"); ck(cudaMalloc(&dk, k.size() * 4), "k"); ck(cudaMalloc(&dv, v.size() * 4), "v");
        ck(cudaMalloc(&dg, h_v * 4), "g"); ck(cudaMalloc(&db, h_v * 4), "b"); ck(cudaMalloc(&dz, z.size() * 4), "z");
        ck(cudaMalloc(&dst, nst * 4), "st"); ck(cudaMalloc(&dout, no * 4), "out");
        ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "q c"); ck(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "k c");
        ck(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "v c"); ck(cudaMemcpy(dg, gate.data(), h_v * 4, cudaMemcpyHostToDevice), "g c");
        ck(cudaMemcpy(db, beta.data(), h_v * 4, cudaMemcpyHostToDevice), "b c"); ck(cudaMemcpy(dz, z.data(), z.size() * 4, cudaMemcpyHostToDevice), "z c");
        cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
        GdnShapes gs{S, h_k, h_v};
        std::vector<float> one((size_t) S, 1.0f); float* dgamma; ck(cudaMalloc(&dgamma, S * 4), "gamma"); ck(cudaMemcpy(dgamma, one.data(), S * 4, cudaMemcpyHostToDevice), "gamma c");

        // ---- the reference
        ck(cudaMemcpy(dst, st0.data(), nst * 4, cudaMemcpyHostToDevice), "st c");
        gdn_step(dst, dq, dk, dv, dg, db, dout, gs, s); ck(cudaGetLastError(), "gdn_step"); ck(cudaStreamSynchronize(s), "sync");
        std::vector<float> st1(nst), o1(no);
        ck(cudaMemcpy(st1.data(), dst, nst * 4, cudaMemcpyDeviceToHost), "st b"); ck(cudaMemcpy(o1.data(), dout, no * 4, cudaMemcpyDeviceToHost), "o b");
        std::vector<float> n1(no);
        for (int h = 0; h < h_v; ++h) { double sq = 0; for (int j = 0; j < S; ++j) sq += (double) o1[(size_t) h * S + j] * o1[(size_t) h * S + j];
            const float rs = (float) (1.0 / std::sqrt(sq / S + 1e-6)); for (int j = 0; j < S; ++j) n1[(size_t) h * S + j] = o1[(size_t) h * S + j] * rs; }
        std::printf("pass %d (%s state): reference gdn_step -> state max|.| %.4g, out max|.| %.4g\n", pass, pass ? "warm" : "zero",
                    [&] { double m = 0; for (float x : st1) m = std::fmax(m, std::fabs((double) x)); return m; }(),
                    [&] { double m = 0; for (float x : o1) m = std::fmax(m, std::fabs((double) x)); return m; }());

        // ---- native_gdn_step (+ native_gdn_out_norm)
        ck(cudaMemcpy(dst, st0.data(), nst * 4, cudaMemcpyHostToDevice), "st c");
        native_gdn_step(dst, dq, dk, dv, dg, db, dout, gs, s);
        const cudaError_t e1 = cudaGetLastError(); ck(cudaStreamSynchronize(s), "sync");
        if (e1 != cudaSuccess) std::printf("   native_gdn_step: launch %s\n", cudaGetErrorString(e1));
        else {
            std::vector<float> st2(nst), o2(no);
            ck(cudaMemcpy(st2.data(), dst, nst * 4, cudaMemcpyDeviceToHost), "st b"); ck(cudaMemcpy(o2.data(), dout, no * 4, cudaMemcpyDeviceToHost), "o b");
            std::printf("   native_gdn_step:        state rel %.3e (nonfinite %d) %s | out rel %.3e (nonfinite %d) %s\n", rel(st2, st1), nonfinite(st2),
                        rel(st2, st1) < 1e-4 ? "" : "*** WRONG ***", rel(o2, o1), nonfinite(o2), rel(o2, o1) < 1e-4 ? "" : "*** WRONG ***");
            float* dy; ck(cudaMalloc(&dy, no * 4), "y"); native_gdn_out_norm(dout, dz, dgamma, dy, h_v, S, 1e-6f, s);
            const cudaError_t e1b = cudaGetLastError(); ck(cudaStreamSynchronize(s), "sync");
            std::vector<float> y2(no);
            if (e1b == cudaSuccess) ck(cudaMemcpy(y2.data(), dy, no * 4, cudaMemcpyDeviceToHost), "y b");
            std::vector<float> nz(no); for (size_t i = 0; i < no; ++i) nz[i] = n1[i] / (1.0f + std::exp(-z[i]));
            if (e1b != cudaSuccess) std::printf("   native_gdn_out_norm:    launch %s\n", cudaGetErrorString(e1b));
            else std::printf("   + native_gdn_out_norm:  y rel %.3e (nonfinite %d) %s\n", rel(y2, nz), nonfinite(y2), rel(y2, nz) < 1e-4 ? "" : "*** WRONG ***");
            cudaFree(dy);
        }

        // ---- fused_gdn_step_norm
        ck(cudaMemcpy(dst, st0.data(), nst * 4, cudaMemcpyHostToDevice), "st c");
        float* dy3; ck(cudaMalloc(&dy3, no * 4), "y3");
        fused_gdn_step_norm(dst, dq, dk, dv, dg, db, dz, dgamma, 1e-6f, dy3, h_k, h_v, s);
        const cudaError_t e3 = cudaGetLastError(); ck(cudaStreamSynchronize(s), "sync");
        if (e3 != cudaSuccess) std::printf("   fused_gdn_step_norm:    launch %s\n", cudaGetErrorString(e3));
        else {
            std::vector<float> st3(nst), y3(no);
            ck(cudaMemcpy(st3.data(), dst, nst * 4, cudaMemcpyDeviceToHost), "st b"); ck(cudaMemcpy(y3.data(), dy3, no * 4, cudaMemcpyDeviceToHost), "y b");
            std::vector<float> nz(no); for (size_t i = 0; i < no; ++i) nz[i] = n1[i] / (1.0f + std::exp(-z[i]));
            std::printf("   fused_gdn_step_norm:    state rel %.3e (nonfinite %d) %s | y rel %.3e (nonfinite %d) %s\n", rel(st3, st1), nonfinite(st3),
                        rel(st3, st1) < 1e-4 ? "" : "*** WRONG ***", rel(y3, nz), nonfinite(y3), rel(y3, nz) < 1e-4 ? "" : "*** WRONG ***");
        }
        cudaFree(dy3);

        // ---- the verify window's gdn_step_norm_multi (with n_keep, so that it writes the state)
        ck(cudaMemcpy(dst, st0.data(), nst * 4, cudaMemcpyHostToDevice), "st c");
        const int C = 2 * h_k * S + ZV;
        std::vector<float> hbuf((size_t) C); std::memcpy(hbuf.data(), q.data(), q.size() * 4); std::memcpy(hbuf.data() + q.size(), k.data(), k.size() * 4);
        std::memcpy(hbuf.data() + q.size() + k.size(), v.data(), v.size() * 4);
        float* dh; ck(cudaMalloc(&dh, C * 4), "h"); ck(cudaMemcpy(dh, hbuf.data(), C * 4, cudaMemcpyHostToDevice), "h c");
        int32_t keep[2] = {1, 0}; int32_t* dkeep; ck(cudaMalloc(&dkeep, 8), "keep"); ck(cudaMemcpy(dkeep, keep, 8, cudaMemcpyHostToDevice), "keep c");
        gdn_step_norm_multi(dst, dh, C, dg, db, dz, dgamma, 1e-6f, dy3 == nullptr ? nullptr : dout, h_k, h_v, 1, dkeep, s, 0);
        const cudaError_t e4 = cudaGetLastError(); ck(cudaStreamSynchronize(s), "sync");
        std::vector<float> st4(nst), y4(no);
        if (e4 != cudaSuccess) std::printf("   gdn_step_norm_multi:    launch %s\n", cudaGetErrorString(e4));
        else {
            ck(cudaMemcpy(st4.data(), dst, nst * 4, cudaMemcpyDeviceToHost), "st b"); ck(cudaMemcpy(y4.data(), dout, no * 4, cudaMemcpyDeviceToHost), "y b");
            std::vector<float> nz(no); for (size_t i = 0; i < no; ++i) nz[i] = n1[i] / (1.0f + std::exp(-z[i]));
            std::printf("   gdn_step_norm_multi:    state rel %.3e (nonfinite %d) %s | y rel %.3e (nonfinite %d) %s\n", rel(st4, st1), nonfinite(st4),
                        rel(st4, st1) < 1e-4 ? "" : "*** WRONG ***", rel(y4, nz), nonfinite(y4), rel(y4, nz) < 5e-2 ? "" : "*** WRONG ***");
        }
        cudaFree(dh); cudaFree(dkeep); cudaFree(dgamma);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(db); cudaFree(dz); cudaFree(dst); cudaFree(dout); cudaStreamDestroy(s);
    }
    return 0;
}
