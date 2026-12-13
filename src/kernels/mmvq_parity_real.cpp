// native_mmvq with a REAL weight matrix (blk.0.attn_qkv, Q6_K) against a CPU reference.
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("FAIL %s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }
static const int QK = 256;
static float h2f(uint16_t h) { const unsigned s = (h >> 15) & 1u, ex = (h >> 10) & 0x1Fu, m = h & 0x3FFu; float v = ex ? std::ldexp(1.0f + m / 1024.0f, (int) ex - 15) : std::ldexp(m / 1024.0f, -14); return s ? -v : v; }
// Q6_K (ggml's block_q6_K): ql[128] (low nibbles), qh[64] (high 2 bits), scales[16] (int8), d (fp16) LAST.
static void deq_q6k(const uint8_t* blk, float* y) {
    const uint8_t* ql = blk; const uint8_t* qh = blk + 128; const int8_t* sc = (const int8_t*) (blk + 192);
    const float d = h2f((uint16_t) (blk[208] | (blk[209] << 8)));
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[n + l] = d * sc[is] * q1; y[n + l + 32] = d * sc[is + 2] * q2; y[n + l + 64] = d * sc[is + 4] * q3; y[n + l + 96] = d * sc[is + 6] * q4;
        }
        ql += 64; qh += 32; sc += 8;
    }
}
int main(int argc, char** argv) {
    using namespace strata::kernels;
    const int n_in = 2560, n_out = argc > 2 ? std::atoi(argv[2]) : 64;   // the first n_out rows only (the reference is slow)
    FILE* f = std::fopen(argv[1], "rb"); if (!f) { std::printf("cannot open %s\n", argv[1]); return 2; }
    const size_t row = (n_in / 256) * 210;
    std::vector<uint8_t> W((size_t) row * n_out); if (std::fread(W.data(), 1, W.size(), f) != W.size()) { std::printf("short read\n"); return 2; } std::fclose(f);
    std::srand(3);
    std::vector<float> hx((size_t) n_in); for (auto& v : hx) v = ((std::rand() % 2001) - 1000) / 1000.0f * 0.3f;
    uint8_t *dW, *dxq; float *dx, *dy;
    ck(cudaMalloc(&dW, W.size()), "W"); ck(cudaMalloc(&dx, hx.size() * 4), "x"); ck(cudaMalloc(&dxq, native_q8_1_bytes(n_in, 1)), "xq"); ck(cudaMalloc(&dy, (size_t) n_out * 4), "y");
    ck(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice), "W c"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x c");
    cudaStream_t st; ck(cudaStreamCreate(&st), "stream");
    native_quantize_q8_1(dx, dxq, n_in, 1, st); ck(cudaGetLastError(), "quantize"); ck(cudaStreamSynchronize(st), "q sync");
    native_mmvq(14, dW, dxq, dy, n_in, n_out, 1, st); ck(cudaGetLastError(), "mmvq"); ck(cudaStreamSynchronize(st), "sync");
    std::vector<float> gy((size_t) n_out); ck(cudaMemcpy(gy.data(), dy, (size_t) n_out * 4, cudaMemcpyDeviceToHost), "y back");
    // the reference: q8_1 activations as the GPU sees them (round(x/d)*d a block of 32, d = amax/127)
    std::vector<float> xq((size_t) n_in); for (int b = 0; b < n_in / 32; ++b) { float amax = 1e-12f; for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(hx[(size_t) b * 32 + i]));
        const float d = amax / 127.0f; for (int i = 0; i < 32; ++i) xq[(size_t) b * 32 + i] = std::roundf(hx[(size_t) b * 32 + i] / d) * d; }
    std::vector<float> wrow((size_t) n_in); double worst = 0, rmax = 0;
    for (int o = 0; o < n_out; ++o) { for (int b = 0; b < n_in / 256; ++b) deq_q6k(W.data() + (size_t) o * row + (size_t) b * 210, wrow.data() + (size_t) b * 256);
        double acc = 0; for (int i = 0; i < n_in; ++i) acc += (double) xq[(size_t) i] * wrow[(size_t) i];
        const double diff = std::fabs(acc - (double) gy[(size_t) o]); worst = std::fmax(worst, diff); rmax = std::fmax(rmax, std::fabs(acc));
        if (o < 4) std::printf("   y[%d]: gpu %.6g  ref %.6g  ratio %s\n", o, gy[(size_t) o], acc, std::fabs(acc) > 1e-9 ? std::to_string(gy[(size_t) o] / acc).c_str() : "n/a"); }
    std::printf("native_mmvq(Q6_K, real blk.0.attn_qkv) over %d rows: max|gpu-ref| %.4g of |ref|max %.4g -> %s\n", n_out, worst, rmax, worst < 3e-2 * std::fmax(1.0, rmax) ? "PASS" : "FAIL");
    return 0;
}
