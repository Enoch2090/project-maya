// What does __musa_dot8_u32(a,b,c) compute?  Probe with hand-picked operands plus FP32/half2 dot throughput.
// Build: mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -I/usr/local/musa/include -x musa research/mp22/dot8_semantics.mu \
//        -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/dot8sem
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
__global__ void probe(const unsigned* A, const unsigned* B, long long* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned a = A[i], b = B[i];
    out[i * 4 + 0] = __dp4a((int) a, (int) b, 0);
    out[i * 4 + 1] = (long long) __musa_dot8_u32(a, b, 0u);
    out[i * 4 + 2] = (long long) __musa_dot8_u32(a, b, 1u);
    out[i * 4 + 3] = (long long) __musa_dot8_u32(b, a, 0u);
}
template<int KIND>
__global__ void tp(const float* seed, float* out, unsigned long long* cyc, int iters) {
    float a0 = seed[threadIdx.x & 31], b0 = seed[(threadIdx.x + 1) & 31];
    float a1 = a0 + 0.5f, b1 = b0 - 0.25f;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    half2 ha0 = __float2half2_rn(a0), hb0 = __float2half2_rn(b0), ha1 = __float2half2_rn(a1), hb1 = __float2half2_rn(b1);
    half2 hs0 = __float2half2_rn(0.f), hs1 = __float2half2_rn(0.f), hs2 = __float2half2_rn(0.f), hs3 = __float2half2_rn(0.f);
    unsigned long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
        if (KIND == 0) {   // 8 FP32 FMAs
            s0 = fmaf(a0, b0, s0); s1 = fmaf(a1, b1, s1); s2 = fmaf(a0, b1, s2); s3 = fmaf(a1, b0, s3);
            s4 = fmaf(a0, b0, s4); s5 = fmaf(a1, b1, s5); s6 = fmaf(a0, b1, s6); s7 = fmaf(a1, b0, s7);
        } else if (KIND == 1) {   // 8 half2 FMAs = 16 half FMAs
            hs0 = __hfma2(ha0, hb0, hs0); hs1 = __hfma2(ha1, hb1, hs1); hs2 = __hfma2(ha0, hb1, hs2); hs3 = __hfma2(ha1, hb0, hs3);
            hs0 = __hfma2(ha0, hb0, hs0); hs1 = __hfma2(ha1, hb1, hs1); hs2 = __hfma2(ha0, hb1, hs2); hs3 = __hfma2(ha1, hb0, hs3);
        } else if (KIND == 2) {
            s0 = fmaf(a0, b0, s0); s1 = fmaf(a1, b1, s1); s2 = fmaf(a0, b1, s2); s3 = fmaf(a1, b0, s3);
            hs0 = __hfma2(ha0, hb0, hs0); hs1 = __hfma2(ha1, hb1, hs1); hs2 = __hfma2(ha0, hb1, hs2); hs3 = __hfma2(ha1, hb0, hs3);
            s4 = fmaf(a0, b0, s4); s5 = fmaf(a1, b1, s5); s6 = fmaf(a0, b1, s6); s7 = fmaf(a1, b0, s7);
            hs0 = __hfma2(ha0, hb0, hs0); hs1 = __hfma2(ha1, hb1, hs1); hs2 = __hfma2(ha0, hb1, hs2); hs3 = __hfma2(ha1, hb0, hs3);
        }
    }
    unsigned long long t1 = clock64();
    float r = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
    half2 hh = __hadd2(__hadd2(hs0, hs1), __hadd2(hs2, hs3));
    r += __low2float(hh) + __high2float(hh);
    if (r == 1.2345e30f) out[0] = r;
    if (threadIdx.x == 0 && blockIdx.x == 0) cyc[0] = t1 - t0;
}
int main() {
    const unsigned pats[][2] = {
        {0x00000001u, 0x00000001u}, {0x00000101u, 0x00000101u}, {0x00000001u, 0x00000100u},
        {0x01020304u, 0x01010101u}, {0xFFFFFFFFu, 0x01010101u}, {0x01010101u, 0x01010101u},
        {0x7F7F7F7Fu, 0x7F7F7F7Fu}, {0x80808080u, 0x01010101u}, {0x000000FFu, 0x00000001u},
        {0x00000001u, 0x00000002u}, {0x00010002u, 0x00030004u}, {0x00000001u, 0x00000001u},
    };
    const int n = sizeof pats / sizeof pats[0];
    unsigned *hA = (unsigned*) malloc(n * 4), *hB = (unsigned*) malloc(n * 4);
    for (int i = 0; i < n; ++i) { hA[i] = pats[i][0]; hB[i] = pats[i][1]; }
    unsigned *dA, *dB; long long* dout;
    musaMalloc((void**) &dA, n * 4); musaMalloc((void**) &dB, n * 4); musaMalloc((void**) &dout, n * 4 * 8);
    musaMemcpy(dA, hA, n * 4, musaMemcpyHostToDevice); musaMemcpy(dB, hB, n * 4, musaMemcpyHostToDevice);
    probe<<<1, n>>>(dA, dB, dout, n);
    long long h[n * 4];
    musaMemcpy(h, dout, sizeof h, musaMemcpyDeviceToHost);
    printf("A          B           dp4a  dot8(A,B,0) dot8(A,B,1) dot8(B,A,0)\n");
    for (int i = 0; i < n; ++i)
        printf("0x%08x 0x%08x  %6lld  %10lld  %10lld  %10lld\n", hA[i], hB[i], h[i * 4], h[i * 4 + 1], h[i * 4 + 2], h[i * 4 + 3]);
    // throughput
    float* seed; float* out; unsigned long long* cyc;
    musaMalloc((void**) &seed, 64 * 4); musaMalloc((void**) &out, 16); musaMalloc((void**) &cyc, 8);
    float hs[64]; for (int i = 0; i < 64; ++i) hs[i] = 0.001f * (i + 1);
    musaMemcpy(seed, hs, sizeof hs, musaMemcpyHostToDevice);
    musaEvent_t e0, e1; musaEventCreate(&e0); musaEventCreate(&e1);
    const int blocks = 48 * 8, threads = 128, iters = 4096;
    const char* names[3] = {"FP32 FMA x8", "half2 FMA x8 (=16 half)", "FP32 x4 + half2 x4"};
    for (int k = 0; k < 3; ++k) {
        auto launch = [&] {
            if (k == 0) tp<0><<<blocks, threads>>>(seed, out, cyc, iters);
            else if (k == 1) tp<1><<<blocks, threads>>>(seed, out, cyc, iters);
            else tp<2><<<blocks, threads>>>(seed, out, cyc, iters);
        };
        launch(); musaDeviceSynchronize();
        musaEventRecord(e0); launch(); musaEventRecord(e1); musaEventSynchronize(e1);
        float ms = 0; musaEventElapsedTime(&ms, e0, e1);
        const double ops = (double) blocks * threads * iters * 8;   // 8 FMA instructions per iter
        printf("  %-26s %8.3f ms  %7.2f FMA-instr/cycle/SM\n", names[k], ms, ops / (ms * 1e-3 * 1.79e9 * 48.0));
    }
    return 0;
}
