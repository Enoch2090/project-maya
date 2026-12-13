// native_expert_grouped against a CPU reference: the experts' blobs dequantized with the engine's own
// iq_dequant_f32 (which iq_parity covers on this hardware), then silu(gate)*up -> down in fp32.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <string>
using namespace strata::kernels;

static float half_to_float(uint16_t h) {
    const unsigned sign = (h >> 15) & 1u, ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    float v;
    if (ex == 0) v = std::ldexp((float) man, -24); else if (ex == 31) v = man ? NAN : INFINITY; else v = std::ldexp((float) (1024u + man), (int) ex - 25);
    return sign ? -v : v;
}

// ---- host-side dequantization of the two formats the model's first layers use (reference)
// Q5_K: 256 values a block in 176 B: fp16 d, fp16 dmin, 12 scale/min bytes (6-bit pairs), 32 qh bytes
// (the high bits), 128 qs bytes (the low nibbles).  ggml's dequantize_row_q5_K.
static void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static void deq_q5_k(const uint8_t* src, int64_t n, float* dst) {
    for (int64_t b = 0; b < n / 256; ++b) {
        const uint8_t* blk = src + b * 176;
        const float d = half_to_float((uint16_t) (blk[0] | (blk[1] << 8))), dmin = half_to_float((uint16_t) (blk[2] | (blk[3] << 8)));
        const uint8_t* scales = blk + 4; const uint8_t* qh = blk + 16; const uint8_t* ql = blk + 48;
        float* y = dst + b * 256;
        int is = 0; uint8_t sc, m; uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, scales, &sc, &m); const float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4(is + 1, scales, &sc, &m); const float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}
// IQ4_NL: 32 values a block: fp16 d, then 16 bytes through the non-linear code table.
static const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static void deq_iq4nl(const uint8_t* src, int64_t n, float* dst) {
    for (int64_t b = 0; b < n / 32; ++b) {
        const uint16_t dh = (uint16_t) (src[b * 18] | (src[b * 18 + 1] << 8));
        const float d = half_to_float(dh);
        const uint8_t* q = src + b * 18 + 2;
        for (int i = 0; i < 16; ++i) { dst[b * 32 + i] = d * (float) kIQ4NL[q[i] & 0xF]; dst[b * 32 + 16 + i] = d * (float) kIQ4NL[q[i] >> 4]; }
    }
}

static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("FAIL %s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }
int main(int argc, char** argv) {
    const int gu_t = argc > 1 ? std::atoi(argv[1]) : 21;   // IQ3_S
    const int d_t = argc > 2 ? std::atoi(argv[2]) : 20;    // IQ4_NL
    const bool real = argc > 3;
    const int64_t N = real ? 2560 : 256, F = real ? 640 : 64, n_tok = 1, n_exp = 1;
    const NativeExpertLayout L = native_expert_layout(gu_t, d_t, N, F);
    if (L.gu_row == 0 || L.d_row == 0) { std::printf("type %d/%d: no row size\n", gu_t, d_t); return 1; }
    std::printf("layout: gu_type %d row %zu B, d_type %d row %zu B, blob %zu B\n", gu_t, L.gu_row, d_t, L.d_row, L.bytes);
    std::srand(7);
    std::vector<std::vector<uint8_t>> hexp((size_t) n_exp, std::vector<uint8_t>(L.bytes));
    // Weights of a sane size: each block's fp16 scales (Q5_K: d, dmin at 0 and 2 of a 176-byte block;
    // IQ4_NL: d at 0 of an 18-byte block) written small, the code bytes random.
    if (real) {   // one real expert from the GGUF (tools/iq_pack.py's native blob: gate, up, down)
        FILE* f = std::fopen(argv[3], "rb");
        if (!f || std::fread(hexp[0].data(), 1, L.bytes, f) != L.bytes) { std::printf("cannot read %s\n", argv[3]); return 2; }
        std::fclose(f);
    }
    for (int ei = real ? 1 : 0; ei < (int) n_exp; ++ei) { auto& e = hexp[(size_t) ei];
        for (auto& b : e) b = (uint8_t) (std::rand() & 0xFF);
        auto put = [](std::vector<uint8_t>& v, int64_t off, uint16_t h) { v[(size_t) off] = (uint8_t) h; v[(size_t) off + 1] = (uint8_t) (h >> 8); };
        auto small = [&]() { return (uint16_t) (((unsigned) (3 + (std::rand() % 4)) << 10) | (unsigned) (std::rand() & 0x3FFu)); };   /* 2^-12..2^-8 */
        const int64_t gu_blocks = F * N / 256;
        for (int part = 0; part < 2; ++part) { const int64_t base = part == 0 ? 0 : (int64_t) L.up_off;
            for (int64_t blk = 0; blk < gu_blocks; ++blk) { put(e, base + blk * 176, small()); put(e, base + blk * 176 + 2, small()); } }
        const int64_t d_blocks = N * F / 32;
        for (int64_t blk = 0; blk < d_blocks; ++blk) put(e, (int64_t) L.down_off + blk * 18, small());
    }
    std::vector<float> hx((size_t) n_tok * N);
    for (auto& v : hx) v = ((std::rand() % 2001) - 1000) / 1000.0f * 0.5f;
    // ---- the device side
    uint8_t* dblob; ck(cudaMalloc(&dblob, L.bytes * (size_t) n_exp), "blob");
    for (int e = 0; e < n_exp; ++e) ck(cudaMemcpy(dblob + (size_t) e * L.bytes, hexp[(size_t) e].data(), L.bytes, cudaMemcpyHostToDevice), "blob cpy");
    uint8_t* dxq; ck(cudaMalloc(&dxq, native_q8_1_bytes(N, (int) n_tok)), "xq");
    float* dx; ck(cudaMalloc(&dx, hx.size() * 4), "x"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x cpy");
    quantize_q8_1_rows(dx, n_tok, N, dxq, nullptr); ck(cudaGetLastError(), "quantize_q8_1_rows");
    // 2 groups (one an expert), each with 2 entries: expert e serves tokens {0,1} / {1,2}; out rows = token
    const int cap_g = 2, cap_e = 4;
    std::vector<unsigned long long> ptr{ (unsigned long long) dblob, (unsigned long long) (dblob + L.bytes) };
    std::vector<int32_t> start{ 0, 2, 4 }, dst{ 0, 1, 1, 2 }, tok{ 0, 1, 1, 2 }, ng{ 2 };
    if (n_exp == 1) { ptr[1] = ptr[0]; start = { 0, 1, 2 }; dst = { 0, 0, 0, 0 }; tok = { 0, 0, 0, 0 }; ng = { 1 }; }
    else if (n_tok == 1) { dst = { 0, 0, 0, 0 }; tok = { 0, 0, 0, 0 }; }
    unsigned long long* d_ptr; int32_t* d_start; int32_t* d_dst; int32_t* d_tok; int32_t* d_ng; float* d_out; void* d_scr;
    ck(cudaMalloc(&d_ptr, 16), "ptr"); ck(cudaMalloc(&d_start, 12), "start"); ck(cudaMalloc(&d_dst, 16), "dst");
    ck(cudaMalloc(&d_tok, 16), "tok"); ck(cudaMalloc(&d_ng, 4), "ng");
    ck(cudaMalloc(&d_out, (size_t) n_tok * N * 4), "out"); ck(cudaMemset(d_out, 0, (size_t) n_tok * N * 4), "out 0");
    const size_t sb = native_expert_scratch_bytes(cap_e, F); ck(cudaMalloc(&d_scr, sb), "scratch");
    ck(cudaMemcpy(d_ptr, ptr.data(), 16, cudaMemcpyHostToDevice), "ptr cpy"); ck(cudaMemcpy(d_start, start.data(), 12, cudaMemcpyHostToDevice), "start cpy");
    ck(cudaMemcpy(d_dst, dst.data(), 16, cudaMemcpyHostToDevice), "dst cpy"); ck(cudaMemcpy(d_tok, tok.data(), 16, cudaMemcpyHostToDevice), "tok cpy");
    ck(cudaMemcpy(d_ng, ng.data(), 4, cudaMemcpyHostToDevice), "ng cpy");
    const bool ok = native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap_g, cap_e, dxq, d_scr, d_out, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    std::printf("native_expert_grouped -> %s, %s\n", ok ? "true" : "false", cudaGetErrorString(cudaGetLastError()));
    std::vector<float> hout((size_t) n_tok * N); ck(cudaMemcpy(hout.data(), d_out, hout.size() * 4, cudaMemcpyDeviceToHost), "out back");
    // ---- the reference: dequantize with the engine's own kernel, then fp32 on the host
    std::vector<std::vector<float>> gate((size_t) n_exp), up((size_t) n_exp), down((size_t) n_exp);
    auto deq = [&](int t, const uint8_t* src, int64_t n, float* dst) {
        if (t == 13) deq_q5_k(src, n, dst); else if (t == 20) deq_iq4nl(src, n, dst);
        else { std::printf("no host decoder for type %d\n", t); std::exit(2); }
    };
    for (int e = 0; e < n_exp; ++e) {
        gate[(size_t) e].resize((size_t) F * N); up[(size_t) e].resize((size_t) F * N); down[(size_t) e].resize((size_t) N * F);
        const uint8_t* b = hexp[(size_t) e].data();
        deq(gu_t, b, F * N, gate[(size_t) e].data());
        deq(gu_t, b + L.up_off, F * N, up[(size_t) e].data());
        deq(d_t, b + L.down_off, N * F, down[(size_t) e].data());
    }
    {   // what do the dequantized weights look like?  (the first gate row, and the largest magnitudes)
        for (int e = 0; e < (int) n_exp && e < 1; ++e) {
            const auto& gv = gate[(size_t) e];
            double mx = 0; size_t arg = 0; for (size_t i = 0; i < gv.size(); ++i) if (std::fabs(gv[i]) > mx) { mx = std::fabs(gv[i]); arg = i; }
            std::printf("ref gate[0]: [0..5] %.4g %.4g %.4g %.4g %.4g %.4g | max|.| %.4g at %zu\n", gv[0], gv[1], gv[2], gv[3], gv[4], gv[5], mx, arg);
        }
    }
    // the reference is exact for the dequantized weights but the GPU sees q8_1 activations: quantify on the host too
    auto q8 = [&](int t, int64_t j) {   // the q8_1 block of x[t][j*32 .. j*32+32): float = int8 * d
        const float* xr = hx.data() + (size_t) t * N + j * 32; float amax = 1e-12f; for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(xr[i]));
        const float d = amax / 127.0f; std::vector<float> q(32); for (int i = 0; i < 32; ++i) q[(size_t) i] = std::roundf(xr[i] / d) * d; return q; };
    std::vector<std::vector<float>> xq((size_t) n_tok, std::vector<float>((size_t) N));
    for (int t = 0; t < n_tok; ++t) for (int64_t j = 0; j < N / 32; ++j) { auto q = q8(t, j); for (int i = 0; i < 32; ++i) xq[(size_t) t][(size_t) j * 32 + i] = q[(size_t) i]; }
    std::vector<double> hbuf((size_t) F);
    double worst = 0; double ref_max = 0;
    const int ents[4][2] = { {0, 0}, {0, 1}, {1, 1}, {1, 2} };   // (expert, token) an entry
    const int64_t n_out_check = real ? 4 : N;                  // the reference is O(F*N) an output
    for (int en = 0; en < (n_exp == 1 ? 1 : 4); ++en) {
        const int e = ents[en][0], t = ents[en][1];
        if (e >= (int) n_exp || t >= (int) n_tok) continue;
        for (int64_t f = 0; f < F; ++f) { double g = 0, u = 0; for (int64_t i = 0; i < N; ++i) { const double xv = xq[(size_t) t][(size_t) i]; g += xv * gate[(size_t) e][(size_t) f * N + i]; u += xv * up[(size_t) e][(size_t) f * N + i]; }
            hbuf[(size_t) f] = g / (1.0 + std::exp(-g)) * u; }
        for (int64_t o = 0; o < n_out_check; ++o) {
            double acc = 0;
            for (int64_t f = 0; f < F; ++f) acc += hbuf[(size_t) f] * down[(size_t) e][(size_t) o * F + f];
            const double got = hout[(size_t) t * N + (size_t) o];
            if (en == 0 && o < 6) std::printf("   out[%lld][%lld]: gpu %.5g  ref %.5g  ratio %s\n", (long long) t, (long long) o, got, acc,
                                             std::fabs(acc) > 1e-9 ? std::to_string(got / acc).c_str() : "n/a");
            worst = std::fmax(worst, std::fabs(got - acc)); ref_max = std::fmax(ref_max, std::fabs(acc));
        }
    }
    std::printf("max|gpu - ref| = %.4g   (|ref| max %.4g)   -> %s\n", worst, ref_max, worst < 2e-2 * std::fmax(1.0, ref_max) ? "PASS" : "FAIL");
    return worst < 2e-2 * std::fmax(1.0, ref_max) ? 0 : 1;
}
