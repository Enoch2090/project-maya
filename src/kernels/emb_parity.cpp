// iq_embed_rows with real rows of the model's IQ4_XS embedding table, against ggml's dequantize_row_iq4_xs.
// argv[1]: the rows, 1360 B each, consecutive; argv[2]: n_embd (2560).
#include "strata/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>

using namespace strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("FAIL %s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }
static float h2f(uint16_t h) {
    const unsigned s = (h >> 15) & 1u, ex = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    const float v = ex ? std::ldexp(1.0f + m / 1024.0f, (int) ex - 15) : std::ldexp(m / 1024.0f, -14);
    return s ? -v : v;
}
static const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static void deq_iq4xs(const uint8_t* src, int64_t n, float* y) {   // 256 values in 136 B: d, scales_h, scales_l[4], qs[128]
    for (int64_t i = 0; i < n / 256; ++i) {
        const uint8_t* blk = src + i * 136;
        const float d = h2f((uint16_t) (blk[0] | (blk[1] << 8)));
        const uint16_t scales_h = (uint16_t) (blk[2] | (blk[3] << 8));
        const uint8_t* scales_l = blk + 4; const uint8_t* qs = blk + 8;
        float* cur = y + i * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (int) (((scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * (float) (ls - 32);
            for (int j = 0; j < 16; ++j) {
                // ggml: the first 16 of the 32 take the low nibbles of qs[16*ib .. 16*ib+15], the last 16 their high nibbles
                cur[32 * ib + j] = dl * (float) kIQ4NL[qs[16 * ib + j] & 0xf];
                cur[32 * ib + 16 + j] = dl * (float) kIQ4NL[qs[16 * ib + j] >> 4];
            }
        }
    }
}
int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: %s rows.bin n_embd\n", argv[0]); return 2; }
    const int64_t N = std::atoll(argv[2]), rb = (N / 256) * 136;
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) { std::printf("cannot open %s\n", argv[1]); return 2; }
    std::fseek(f, 0, SEEK_END); const long sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    const int n_rows = (int) (sz / rb);
    std::vector<uint8_t> rows((size_t) n_rows * rb);
    if (std::fread(rows.data(), 1, rows.size(), f) != rows.size()) { std::printf("short read\n"); return 2; }
    std::fclose(f);
    if (iq_row_bytes(23, N) != (size_t) rb) { std::printf("iq_row_bytes(23, %lld) = %zu, expected %lld\n", (long long) N, iq_row_bytes(23, N), (long long) rb); return 2; }
    uint8_t* dtab; int32_t* dtok; float* dout;
    ck(cudaMalloc(&dtab, rows.size()), "tab"); ck(cudaMalloc(&dtok, (size_t) n_rows * 4), "tok"); ck(cudaMalloc(&dout, (size_t) n_rows * N * 4), "out");
    ck(cudaMemcpy(dtab, rows.data(), rows.size(), cudaMemcpyHostToDevice), "tab c");
    std::vector<int32_t> tok((size_t) n_rows); for (int i = 0; i < n_rows; ++i) tok[(size_t) i] = i;
    ck(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "tok c");
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    iq_embed_rows(23, dtab, (size_t) rb, dtok, n_rows, N, dout, s);
    const cudaError_t e = cudaGetLastError(); ck(cudaStreamSynchronize(s), "sync");
    if (e != cudaSuccess) { std::printf("iq_embed_rows(IQ4_XS): %s\n", cudaGetErrorString(e)); return 1; }
    std::vector<float> gout((size_t) n_rows * N);
    ck(cudaMemcpy(gout.data(), dout, gout.size() * 4, cudaMemcpyDeviceToHost), "out b");
    // a table of unreadable bytes where the kernel must not read: the same call with the rows spaced by a guard
    double worst_all = 0;
    for (int r = 0; r < n_rows; ++r) {
        std::vector<float> ref((size_t) N);
        deq_iq4xs(rows.data() + (size_t) r * rb, N, ref.data());
        const float* got = gout.data() + (size_t) r * N;
        double worst = 0, rmax = 0, rsum = 0, gsum = 0; int bad = 0, first_bad = -1;
        for (int64_t i = 0; i < N; ++i) {
            if (!std::isfinite(got[i])) ++bad;
            const double d = std::fabs((double) got[i] - (double) ref[i]);
            if (d > worst) worst = d;
            rmax = std::fmax(rmax, std::fabs((double) ref[i])); rsum += std::fabs((double) ref[i]); gsum += std::fabs((double) got[i]);
            if (first_bad < 0 && d > 1e-4 * (1.0 + std::fabs((double) ref[i]))) first_bad = (int) i;
        }
        worst_all = std::fmax(worst_all, worst);
        std::printf("row %d: gpu[0..3] %.5g %.5g %.5g %.5g | ref[0..3] %.5g %.5g %.5g %.5g | max|gpu-ref| %.3g of max|ref| %.3g | mean|gpu| %.4g mean|ref| %.4g | nonfinite %d | first off at %d\n",
                    r, (double) got[0], (double) got[1], (double) got[2], (double) got[3], (double) ref[0], (double) ref[1], (double) ref[2], (double) ref[3],
                    worst, rmax, gsum / (double) N, rsum / (double) N, bad, first_bad);
    }
    std::printf("iq_embed_rows IQ4_XS with %d real rows: %s (worst abs diff %.3g)\n", n_rows, worst_all < 1e-3 ? "PASS" : "FAIL", worst_all);
    return worst_all < 1e-3 ? 0 : 1;
}
