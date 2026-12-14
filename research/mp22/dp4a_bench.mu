// Microbench of the int8 dot-product paths on MUSA mp_22: the toolkit's __dp4a (a source-level 4-byte loop on
// this arch) against the __musa_dot8_u32 / __musa_dot8_s32 builtins.  Correctness first, then ops/cycle.
// Build: mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -I/usr/local/musa/include -x musa research/mp22/dp4a_bench.mu \
//        -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/dp4abench
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/dp4abench
#include <musa_runtime.h>
#include <cstdio>
#include <cstdint>
typedef int int4v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int4v as_i4(int x) {
    int4v v;
    v[0] = (int) (signed char) (x);
    v[1] = (int) (signed char) (x >> 8);
    v[2] = (int) (signed char) (x >> 16);
    v[3] = (int) (signed char) (x >> 24);
    return v;
}
__global__ void probe(const int* A, const int* B, long long* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int a = A[i], b = B[i];
    out[i * 8 + 0] = __dp4a(a, b, 0);
    out[i * 8 + 1] = (long long) __musa_dot8_u32((unsigned) a, (unsigned) b, 0u);
    out[i * 8 + 2] = (long long) __musa_dot8_u32((unsigned) a, 0u, (unsigned) b);
    out[i * 8 + 3] = (long long) __musa_dot8_u32(0u, (unsigned) a, (unsigned) b);
    out[i * 8 + 4] = __musa_dot8_s32(as_i4(a), as_i4(b), 0);
    out[i * 8 + 5] = __dp4a(a, b, 7);
    out[i * 8 + 6] = (long long) __musa_dot8_u32((unsigned) a, (unsigned) b, 7u);
    out[i * 8 + 7] = __musa_dot8_s32(as_i4(a), as_i4(b), 7);
}
// Throughput: N independent ops on registers; 8 accumulators to hide latency.
template<int KIND>
__global__ void tp(const int* seed, int* out, unsigned long long* cyc, int iters) {
    int a0 = seed[threadIdx.x & 31], b0 = seed[(threadIdx.x + 1) & 31];
    int a1 = a0 ^ 0x1234567, b1 = b0 ^ 0x7654321;
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    unsigned long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
        if (KIND == 0) {
            s0 = __dp4a(a0, b0, s0); s1 = __dp4a(a1, b1, s1); s2 = __dp4a(a0, b1, s2); s3 = __dp4a(a1, b0, s3);
            s4 = __dp4a(a0, b0, s4); s5 = __dp4a(a1, b1, s5); s6 = __dp4a(a0, b1, s6); s7 = __dp4a(a1, b0, s7);
        } else if (KIND == 1) {
            s0 = (int) __musa_dot8_u32((unsigned) a0, (unsigned) b0, (unsigned) s0);
            s1 = (int) __musa_dot8_u32((unsigned) a1, (unsigned) b1, (unsigned) s1);
            s2 = (int) __musa_dot8_u32((unsigned) a0, (unsigned) b1, (unsigned) s2);
            s3 = (int) __musa_dot8_u32((unsigned) a1, (unsigned) b0, (unsigned) s3);
            s4 = (int) __musa_dot8_u32((unsigned) a0, (unsigned) b0, (unsigned) s4);
            s5 = (int) __musa_dot8_u32((unsigned) a1, (unsigned) b1, (unsigned) s5);
            s6 = (int) __musa_dot8_u32((unsigned) a0, (unsigned) b1, (unsigned) s6);
            s7 = (int) __musa_dot8_u32((unsigned) a1, (unsigned) b0, (unsigned) s7);
        } else if (KIND == 2) {
            s0 = __musa_dot8_s32(as_i4(a0), as_i4(b0), s0); s1 = __musa_dot8_s32(as_i4(a1), as_i4(b1), s1);
            s2 = __musa_dot8_s32(as_i4(a0), as_i4(b1), s2); s3 = __musa_dot8_s32(as_i4(a1), as_i4(b0), s3);
            s4 = __musa_dot8_s32(as_i4(a0), as_i4(b0), s4); s5 = __musa_dot8_s32(as_i4(a1), as_i4(b1), s5);
            s6 = __musa_dot8_s32(as_i4(a0), as_i4(b1), s6); s7 = __musa_dot8_s32(as_i4(a1), as_i4(b0), s7);
        } else {
            s0 += a0 * b0; s1 += a1 * b1; s2 += a0 * b1; s3 += a1 * b0;
            s4 += a0 * b0; s5 += a1 * b1; s6 += a0 * b1; s7 += a1 * b0;
        }
    }
    unsigned long long t1 = clock64();
    if ((s0 ^ s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6 ^ s7) == 0x7fffffff) out[0] = 1;
    if (threadIdx.x == 0 && blockIdx.x == 0) cyc[0] = t1 - t0;
}
int main() {
    const int n = 64;
    int hA[n], hB[n];
    uint32_t r = 12345;
    for (int i = 0; i < n; ++i) { r = r * 1664525u + 1013904223u; hA[i] = (int) r; r = r * 1664525u + 1013904223u; hB[i] = (int) r; }
    int *dA, *dB; long long* dout;
    musaMalloc((void**) &dA, n * 4); musaMalloc((void**) &dB, n * 4); musaMalloc((void**) &dout, n * 8 * 8);
    musaMemcpy(dA, hA, n * 4, musaMemcpyHostToDevice); musaMemcpy(dB, hB, n * 4, musaMemcpyHostToDevice);
    probe<<<1, n>>>(dA, dB, dout, n);
    long long h[n * 8];
    musaMemcpy(h, dout, sizeof h, musaMemcpyDeviceToHost);
    int ok1 = 1, ok2 = 1, ok3 = 1, ok4 = 1;
    for (int i = 0; i < n; ++i) {
        if (h[i * 8 + 1] != h[i * 8 + 0] && h[i * 8 + 1] != h[i * 8 + 0] + 0) ok1 = 0;
        if (h[i * 8 + 2] != h[i * 8 + 0]) ok2 = 0;
        if (h[i * 8 + 3] != h[i * 8 + 0]) ok3 = 0;
        if (h[i * 8 + 4] != h[i * 8 + 0]) ok4 = 0;
    }
    printf("dot8_u32(A,B,c): first vals dp4a=%lld dot8=%lld %lld %lld s32=%lld ; +7: dp4a=%lld dot8=%lld s32=%lld\n",
           h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
    printf("matches dp4a: (A,B,c) %d, (A,c,B) %d, (c,A,B) %d, s32 %d\n", ok1, ok2, ok3, ok4);
    // throughput: 1024 blocks x 128 threads, 8 ops per iter, 4096 iters -> per thread 32768 ops
    unsigned long long* dcyc; int* dout2;
    musaMalloc((void**) &dcyc, 8); musaMalloc((void**) &dout2, 16);
    const int blocks = 48 * 8, threads = 128, iters = 4096;
    musaEvent_t e0, e1; musaEventCreate(&e0); musaEventCreate(&e1);
    const char* names[4] = {"__dp4a (toolkit loop)", "__musa_dot8_u32", "__musa_dot8_s32", "int mul+add (reference)"};
    auto run = [&](int kind, const char* name) {
        auto launch = [&] {
            if (kind == 0) tp<0><<<blocks, threads>>>(dA, dout2, dcyc, iters);
            else if (kind == 1) tp<1><<<blocks, threads>>>(dA, dout2, dcyc, iters);
            else if (kind == 2) tp<2><<<blocks, threads>>>(dA, dout2, dcyc, iters);
            else tp<3><<<blocks, threads>>>(dA, dout2, dcyc, iters);
        };
        launch(); musaDeviceSynchronize();
        musaEventRecord(e0); launch(); musaEventRecord(e1); musaEventSynchronize(e1);
        float ms = 0; musaEventElapsedTime(&ms, e0, e1);
        unsigned long long cyc = 0; musaMemcpy(&cyc, dcyc, 8, musaMemcpyDeviceToHost);
        const double lane_ops = (double) blocks * threads * iters * 8;
        printf("  %-26s %8.3f ms  %6.2f lane-ops/cycle/SM (clock64 %llu)\n", name, ms,
               lane_ops / (ms * 1e-3 * 1.79e9 * 48.0), cyc);
    };
    printf("throughput (%d blocks x %d threads, %d iters x 8 ops/thread):\n", blocks, threads, iters);
    for (int k = 0; k < 4; ++k) run(k, names[k]);
    return 0;
}
