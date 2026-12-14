// HC up/down on the vendor bf16 GEMM (muBLAS cublasGemmEx, the same call as prefill's Gemm::bf16):
//   up   : Y[8, 10240] = X[8, 320]   . W_up[10240, 320]^T     (M=10240, K=320, N=8)
//   down : Y[8, 320]   = X[8, 10240] . W_dn[320, 10240]^T     (M=320, K=10240, N=8)
// against the current decode kernels (85 us up / 74 us down, graph-timed).  Also checks stream-capture of the
// calls (the decode window is a CUDA graph).
#include <musa_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
static void* dev(size_t n, int fill = 0) {
    void* p = nullptr;
    if (musaMalloc(&p, n) != musaSuccess) { printf("OOM %zu\n", n); exit(1); }
    if (fill) musaMemset(p, fill, n);
    return p;
}
int main() {
    musaStream_t st; musaStreamCreate(&st);
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { printf("cublasCreate failed\n"); return 1; }
    cublasSetStream(h, st);
    void* ws = dev(16ull << 20, 0);
    cublasSetWorkspace(h, ws, 16ull << 20);
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    musaEvent_t e0, e1; musaEventCreate(&e0); musaEventCreate(&e1);
    const int T = 8;
    const int upN = 10240, upK = 320;
    const int dnN = 320, dnK = 10240;
    std::vector<uint16_t> hw_up((size_t) upN * upK), hw_dn((size_t) dnN * dnK), hx_up((size_t) T * upK), hx_dn((size_t) T * dnK);
    uint32_t rng = 987654321u;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    auto bf = [&](float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t) (u >> 16); };
    for (auto& v : hw_up) v = bf(((int) (rnd() % 2001) - 1000) / 2000.0f);
    for (auto& v : hw_dn) v = bf(((int) (rnd() % 2001) - 1000) / 2000.0f);
    for (auto& v : hx_up) v = bf(((int) (rnd() % 2001) - 1000) / 1000.0f);
    for (auto& v : hx_dn) v = bf(((int) (rnd() % 2001) - 1000) / 1000.0f);
    uint16_t *dw_up = (uint16_t*) dev(hw_up.size() * 2), *dw_dn = (uint16_t*) dev(hw_dn.size() * 2);
    uint16_t *dx_up = (uint16_t*) dev(hx_up.size() * 2), *dx_dn = (uint16_t*) dev(hx_dn.size() * 2);
    float *dy_up = (float*) dev((size_t) T * upN * 4), *dy_dn = (float*) dev((size_t) T * dnN * 4);
    musaMemcpy(dw_up, hw_up.data(), hw_up.size() * 2, musaMemcpyHostToDevice);
    musaMemcpy(dw_dn, hw_dn.data(), hw_dn.size() * 2, musaMemcpyHostToDevice);
    musaMemcpy(dx_up, hx_up.data(), hx_up.size() * 2, musaMemcpyHostToDevice);
    musaMemcpy(dx_dn, hx_dn.data(), hx_dn.size() * 2, musaMemcpyHostToDevice);
    const float alpha = 1.0f, beta = 0.0f;
    auto gemm_up = [&]() {
        return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, upN, T, upK, &alpha, dw_up, CUDA_R_16BF, upK,
                            dx_up, CUDA_R_16BF, upK, &beta, dy_up, CUDA_R_32F, upN, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT);
    };
    auto gemm_dn = [&]() {
        return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, dnN, T, dnK, &alpha, dw_dn, CUDA_R_16BF, dnK,
                            dx_dn, CUDA_R_16BF, dnK, &beta, dy_dn, CUDA_R_32F, dnN, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT);
    };
    cublasStatus_t su = gemm_up(); cublasStatus_t sd = gemm_dn();
    musaStreamSynchronize(st);
    printf("status up=%d down=%d\n", (int) su, (int) sd);
    {
        std::vector<float> yup((size_t) T * upN), ydn((size_t) T * dnN);
        musaMemcpy(yup.data(), dy_up, yup.size() * 4, musaMemcpyDeviceToHost);
        musaMemcpy(ydn.data(), dy_dn, ydn.size() * 4, musaMemcpyDeviceToHost);
        auto f32 = [](uint16_t h) { uint32_t u = (uint32_t) h << 16; float f; memcpy(&f, &u, 4); return f; };
        double maxe = 0; int cnt = 0;
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < upN; n += 997) {
                double ref = 0;
                for (int k = 0; k < upK; ++k) ref += (double) f32(hx_up[(size_t) t * upK + k]) * (double) f32(hw_up[(size_t) n * upK + k]);
                maxe = std::fmax(maxe, std::fabs(ref - yup[(size_t) t * upN + n])); ++cnt;
            }
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < dnN; n += 17) {
                double ref = 0;
                for (int k = 0; k < dnK; ++k) ref += (double) f32(hx_dn[(size_t) t * dnK + k]) * (double) f32(hw_dn[(size_t) n * dnK + k]);
                maxe = std::fmax(maxe, std::fabs(ref - ydn[(size_t) t * dnN + n])); ++cnt;
            }
        printf("spot-check %d outputs: max|ref-gemm| %.3g\n", cnt, maxe);
    }
    double empty = 0;
    {
        double sum = 0; const int iters = 100;
        for (int i = 0; i < iters; ++i) {
            musaEventRecord(e0, st); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        empty = sum / iters * 1000;
    }
    auto timeit = [&](const char* nm, auto launch) {
        launch(); musaStreamSynchronize(st);
        double sum = 0; const int iters = 100;
        for (int i = 0; i < iters; ++i) {
            musaEventRecord(e0, st); launch(); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        printf("  %-28s %8.2f us raw (event overhead ~%.1f us)\n", nm, sum / iters * 1000, empty);
    };
    printf("== vendor bf16 GEMM (N=8, T=8) ==\n");
    timeit("up  gemm [10240x320]x8", gemm_up);
    timeit("down gemm [320x10240]x8", gemm_dn);
    // variant: C^T = X . W^T, M=8, N=10240, K=320 (output transposed: yt[n*T+t]) - does cublas pick a better
    // kernel with the small dimension on M?
    float* dyt = (float*) dev((size_t) T * upN * 4);
    auto gemm_up_t = [&]() {
        return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, T, upN, upK, &alpha, dx_up, CUDA_R_16BF, upK,
                            dw_up, CUDA_R_16BF, upK, &beta, dyt, CUDA_R_32F, T, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT);
    };
    timeit("up  gemm transposed [8x10240]", gemm_up_t);
#ifdef CUBLAS_GEMM_DEFAULT_TENSOR_OP
    auto gemm_up_to = [&]() {
        return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, upN, T, upK, &alpha, dw_up, CUDA_R_16BF, upK,
                            dx_up, CUDA_R_16BF, upK, &beta, dy_up, CUDA_R_32F, upN, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };
    timeit("up  gemm TENSOR_OP", gemm_up_to);
#endif
    // in-graph timing of 8 up calls (the decode comparison is graph-timed: 85 us up)
    {
        musaStream_t cs; musaStreamCreateWithFlags(&cs, musaStreamNonBlocking);
        cublasSetStream(h, cs);
        musaGraph_t g = nullptr; musaGraphExec_t ex = nullptr;
        musaError_t r = musaStreamBeginCapture(cs, musaStreamCaptureModeThreadLocal);
        if (r == musaSuccess) { for (int i = 0; i < 8; ++i) gemm_up(); r = musaStreamEndCapture(cs, &g); }
        if (r == musaSuccess) r = musaGraphInstantiate(&ex, g, 0);
        printf("  graph 8x up -> %d (%s)\n", (int) r, musaGetErrorString(r));
        if (r == musaSuccess) {
            double sum = 0; const int iters = 100;
            for (int i = 0; i < iters; ++i) {
                musaEventRecord(e0, cs); musaGraphLaunch(ex, cs); musaEventRecord(e1, cs); musaEventSynchronize(e1);
                float ms; musaEventElapsedTime(&ms, e0, e1); sum += ms;
            }
            printf("  graph 8x up: %.2f us/launch = %.2f us per up\n", sum / iters * 1000, sum / iters * 1000 / 8);
            musaGraphExecDestroy(ex);
        }
        if (g) musaGraphDestroy(g);
        musaStreamDestroy(cs);
        cublasSetStream(h, st);
    }
    {
        musaStream_t cs; musaStreamCreateWithFlags(&cs, musaStreamNonBlocking);
        cublasSetStream(h, cs);
        musaGraph_t g = nullptr; musaGraphExec_t ex = nullptr;
        musaError_t r = musaStreamBeginCapture(cs, musaStreamCaptureModeThreadLocal);
        if (r == musaSuccess) {
            for (int i = 0; i < 4; ++i) { gemm_up(); gemm_dn(); }
            r = musaStreamEndCapture(cs, &g);
        }
        if (r == musaSuccess) r = musaGraphInstantiate(&ex, g, 0);
        printf("  graph capture (4x up+down) -> %d (%s)\n", (int) r, musaGetErrorString(r));
        if (r == musaSuccess) {
            double sum = 0; const int iters = 50;
            for (int i = 0; i < iters; ++i) {
                musaEventRecord(e0, cs); musaGraphLaunch(ex, cs); musaEventRecord(e1, cs); musaEventSynchronize(e1);
                float ms; musaEventElapsedTime(&ms, e0, e1); sum += ms;
            }
            printf("  graph replay 4x(up+down): %.2f us/launch (%.2f us per pair)\n", sum / iters * 1000, sum / iters * 1000 / 4);
            musaGraphExecDestroy(ex);
        }
        if (g) musaGraphDestroy(g);
        musaStreamDestroy(cs);
        cublasSetStream(h, st);
    }
    return 0;
}
