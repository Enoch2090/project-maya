// The engine's exact expert-GEMV access pattern against variants, on an expert pool big enough that nothing is
// cached.  Build (as the other research/mp22 benches do):
//   mcc -O3 -std=c++17 --cuda-gpu-arch=mp_22 -I /usr/local/musa/include -x musa expert_gemv_pattern_bench.mu \
//       -L/usr/local/musa/lib -lmusart -o /tmp/ex_bench && /tmp/ex_bench
// Result on this card: the engine's pattern 630.7 GB/s, sixteen bytes a lane 744.0, four rows a warp 673.1.
// The engine measures 88 GB/s for the same pass, so the traffic pattern is not what costs - the Q5_K unpack is.
#include <musa_runtime.h>
#include <cstdio>
static const int NROWS = 1280, ROWB = 1760, NEXP = 480;
__global__ void __launch_bounds__(256) cur_pattern(const unsigned char* __restrict__ p, float* out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.y, r = blockIdx.x * 8 + warp;
    if (r >= NROWS) return;
    const unsigned char* row = p + (size_t) e * NROWS * ROWB + (size_t) r * ROWB;
    int acc = 0;
    for (int b = 0; b < 10; ++b) { const int* q = (const int*) (row + b * 176 + 4 * (lane & 3)); acc ^= q[0] ^ q[4]; }
    if (acc == 1234567) out[0] = (float) acc;
}
__global__ void __launch_bounds__(256) wide_load(const unsigned char* __restrict__ p, float* out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.y, r = blockIdx.x * 8 + warp;
    if (r >= NROWS) return;
    const uint4* row = (const uint4*) (p + (size_t) e * NROWS * ROWB + (size_t) r * ROWB);
    int acc = 0;
    for (int i = lane; i < ROWB / 16; i += 32) { const uint4 v = row[i]; acc ^= (int) (v.x ^ v.y ^ v.z ^ v.w); }
    if (acc == 1234567) out[0] = (float) acc;
}
__global__ void __launch_bounds__(256) rows4_warp(const unsigned char* __restrict__ p, float* out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.y, r0 = (blockIdx.x * 8 + warp) * 4;
    int acc = 0;
    for (int r = r0; r < r0 + 4 && r < NROWS; ++r) {
        const uint4* row = (const uint4*) (p + (size_t) e * NROWS * ROWB + (size_t) r * ROWB);
        for (int i = lane; i < ROWB / 16; i += 32) { const uint4 v = row[i]; acc ^= (int) (v.x ^ v.y ^ v.z ^ v.w); }
    }
    if (acc == 1234567) out[0] = (float) acc;
}
int main() {
    const size_t bytes = (size_t) NEXP * NROWS * ROWB;
    unsigned char* p = nullptr; float* out = nullptr;
    musaMalloc(&p, bytes); musaMemset(p, 0, bytes); musaMalloc(&out, 4);
    musaEvent_t a, b; musaEventCreate(&a); musaEventCreate(&b);
    const dim3 g(NROWS / 8, NEXP);
    auto bench = [&](const char* name, auto launch) {
        (void) musaDeviceSynchronize();
        for (int i = 0; i < 3; ++i) launch();
        (void) musaDeviceSynchronize();
        musaEventRecord(a, nullptr);
        const int it = 20;
        for (int i = 0; i < it; ++i) launch();
        musaEventRecord(b, nullptr); musaEventSynchronize(b);
        float ms = 0; musaEventElapsedTime(&ms, a, b);
        printf("%-18s %7.1f GB/s   (%.2f ms a pass over %.2f GB)\n", name,
               (double) bytes * it / (ms / 1e3) / 1e9, ms / it, (double) bytes / 1e9);
    };
    bench("current pattern", [&] { cur_pattern<<<g, 256>>>(p, out); });
    bench("16 B a lane",     [&] { wide_load<<<g, 256>>>(p, out); });
    bench("4 rows a warp",   [&] { rows4_warp<<<dim3(NROWS / 32, NEXP), 256>>>(p, out); });
    musaFree(p); musaFree(out);
    return 0;
}
