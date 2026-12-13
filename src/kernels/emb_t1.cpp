// iq_embed_rows one row at a time (n_tok = 1, what the first verify window does) against the same call with all
// rows at once, on real IQ4_XS rows of the model's embedding table.
#include "strata/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
using namespace strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("FAIL %s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }
int main(int argc, char** argv) {
    const int64_t N = argc > 2 ? std::atoll(argv[2]) : 2560; const size_t rb = (size_t) (N / 256) * 136;
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) { std::printf("cannot open %s\n", argv[1]); return 2; }
    std::fseek(f, 0, SEEK_END); const long sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    const int n_rows = (int) (sz / rb);
    std::vector<uint8_t> rows((size_t) n_rows * rb);
    if (std::fread(rows.data(), 1, rows.size(), f) != rows.size()) return 2;
    std::fclose(f);
    uint8_t* dtab; int32_t* dtok; float* dout;
    ck(cudaMalloc(&dtab, rows.size()), "tab"); ck(cudaMalloc(&dtok, (size_t) n_rows * 4), "tok"); ck(cudaMalloc(&dout, (size_t) n_rows * N * 4), "out");
    ck(cudaMemcpy(dtab, rows.data(), rows.size(), cudaMemcpyHostToDevice), "tab c");
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    std::vector<float> all((size_t) n_rows * N), one((size_t) N);
    for (int i = 0; i < n_rows; ++i) { int32_t t = i; ck(cudaMemcpy(dtok, &t, 4, cudaMemcpyHostToDevice), "tok c"); }
    std::vector<int32_t> tok((size_t) n_rows); for (int i = 0; i < n_rows; ++i) tok[(size_t) i] = i;
    ck(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "toks c");
    iq_embed_rows(23, dtab, rb, dtok, n_rows, N, dout, s); ck(cudaStreamSynchronize(s), "s1");
    ck(cudaMemcpy(all.data(), dout, all.size() * 4, cudaMemcpyDeviceToHost), "all b");
    int bad = 0;
    for (int r = 0; r < n_rows; ++r) {
        const int32_t t = r; ck(cudaMemcpy(dtok, &t, 4, cudaMemcpyHostToDevice), "tok c");
        ck(cudaMemset(dout, 0, (size_t) N * 4), "clr");
        iq_embed_rows(23, dtab, rb, dtok, 1, N, dout, s); const cudaError_t e = cudaGetLastError(); ck(cudaStreamSynchronize(s), "s2");
        if (e != cudaSuccess) { std::printf("n_tok=1 row %d: %s\n", r, cudaGetErrorString(e)); ++bad; continue; }
        ck(cudaMemcpy(one.data(), dout, (size_t) N * 4, cudaMemcpyDeviceToHost), "one b");
        const float* a = all.data() + (size_t) r * N;
        double d = 0, neg = 0, m = 0;
        for (int64_t i = 0; i < N; ++i) { d = std::fmax(d, std::fabs((double) one[i] - (double) a[i])); neg = std::fmax(neg, std::fabs((double) one[i] + (double) a[i])); m = std::fmax(m, std::fabs((double) a[i])); }
        const bool ok = d < 1e-9, is_neg = !ok && neg < 1e-9;
        bad += !ok;
        std::printf("row %d: n_tok=1 vs n_tok=%d: max|a-b| %.3g%s (max|a| %.3g) first a %.6g b %.6g -> %s\n", r, n_rows, d, is_neg ? "  (EXACTLY NEGATED)" : "", m, (double) a[0], (double) one[0], ok ? "same" : "*** DIFFER ***");
    }
    std::printf("iq_embed_rows IQ4_XS: %d of %d rows differ between n_tok=1 and the batched call\n", bad, n_rows);
    return bad ? 1 : 0;
}
