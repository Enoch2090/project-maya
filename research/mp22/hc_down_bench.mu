// Standalone bench for the hyper-connection down projection, the pass that runs at 207 GB/s in the engine:
// w [hc_lr=320][D=10240] bf16, eight tokens sharing one read of the weights.  Two variants - the engine's (one warp
// a row, eight rows a block, so 40 blocks for the whole grid) and a K-split (four blocks a row over D/4 chunks, 160
// blocks, then a fixed-order reduce).  The point of the pair is the grid size, nothing else.
//   mcc -O3 -std=c++17 --cuda-gpu-arch=mp_22 -I /usr/local/musa/include -x musa hc_down_bench.mu \
//       -L/usr/local/musa/lib -lmusart -o /tmp/hc && /tmp/hc
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <cstdio>

static const int LR = 320, D = 10240, TT = 8, WARPS = 8, TILE = 2560, CHUNKS = D / TILE;

__device__ __forceinline__ float dot8(const uint4 w, const float* a) {
    const __half2* h = reinterpret_cast<const __half2*>(&w);
    float s = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h[i]);
        s += f.x * a[2 * i] + f.y * a[2 * i + 1];
    }
    return s;
}

// A: the engine's shape - forty blocks, each eight rows, the whole activation staged a tile at a time
__global__ void __launch_bounds__(WARPS * 32) cur_kernel(const uint16_t* __restrict__ w, const float* __restrict__ xn,
                                                        float* __restrict__ out) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int row = blockIdx.x * WARPS + warp;
    if (row >= LR) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t) row * D);
    float acc[TT];
#pragma unroll
    for (int k = 0; k < TT; ++k) acc[k] = 0.0f;
    for (int base = 0; base < D; base += TILE) {
        uint4 wv[10];
#pragma unroll
        for (int q = 0; q < 10; ++q) wv[q] = __ldg(w4 + base / 8 + lane + 32 * q);
#pragma unroll
        for (int q = 0; q < 10; ++q)
#pragma unroll
            for (int k = 0; k < TT; ++k) acc[k] += dot8(wv[q], xn + (size_t) k * D + base + (lane + 32 * q) * 8);
    }
#pragma unroll
    for (int k = 0; k < TT; ++k) acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], 1);
#pragma unroll
    for (int k = 0; k < TT; ++k)
        if (lane == 0) out[(size_t) k * LR + row] = acc[k];
}

// B: the same arithmetic with the K dimension split four ways - 160 blocks, one chunk a block, partials out
__global__ void __launch_bounds__(WARPS * 32) split_kernel(const uint16_t* __restrict__ w, const float* __restrict__ xn,
                                                          float* __restrict__ part) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int row = blockIdx.x * WARPS + warp;
    const int chunk = blockIdx.y;
    if (row >= LR) return;
    const int base = chunk * TILE;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t) row * D);
    float acc[TT];
#pragma unroll
    for (int k = 0; k < TT; ++k) acc[k] = 0.0f;
    uint4 wv[10];
#pragma unroll
    for (int q = 0; q < 10; ++q) wv[q] = __ldg(w4 + base / 8 + lane + 32 * q);
#pragma unroll
    for (int q = 0; q < 10; ++q)
#pragma unroll
        for (int k = 0; k < TT; ++k) acc[k] += dot8(wv[q], xn + (size_t) k * D + base + (lane + 32 * q) * 8);
#pragma unroll
    for (int k = 0; k < TT; ++k) acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], 1);
#pragma unroll
    for (int k = 0; k < TT; ++k)
        if (lane == 0) part[((size_t) chunk * TT + k) * LR + row] = acc[k];
}

// the fixed-order reduce: never an atomic, so the value is deterministic
__global__ void reduce_kernel(const float* __restrict__ part, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= TT * LR) return;
    const int k = i / LR, row = i - k * LR;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) s += part[((size_t) c * TT + k) * LR + row];
    out[i] = s;
}

int main() {
    const size_t wb = (size_t) LR * D * 2, xb = (size_t) TT * D * 4;
    uint16_t* w = nullptr; float* xn = nullptr; float* out = nullptr; float* part = nullptr;
    musaMalloc((void**) &w, wb); musaMemset(w, 0x3c, wb);
    musaMalloc((void**) &xn, xb); musaMemset(xn, 0, xb);
    musaMalloc((void**) &out, (size_t) TT * LR * 4);
    musaMalloc((void**) &part, (size_t) CHUNKS * TT * LR * 4);
    musaEvent_t a, b; musaEventCreate(&a); musaEventCreate(&b);
    auto bench = [&](const char* name, auto launch) {
        (void) musaDeviceSynchronize();
        for (int i = 0; i < 5; ++i) launch();
        (void) musaDeviceSynchronize();
        musaEventRecord(a, nullptr);
        const int it = 50;
        for (int i = 0; i < it; ++i) launch();
        musaEventRecord(b, nullptr); musaEventSynchronize(b);
        float ms = 0; musaEventElapsedTime(&ms, a, b);
        printf("%-16s %7.1f GB/s   (%.3f ms a call over %.1f MB)\n", name,
               (double) wb * it / (ms / 1e3) / 1e9, ms / it, (double) wb / 1e6);
    };
    bench("current (40 blk)", [&] { cur_kernel<<<LR / WARPS, WARPS * 32>>>(w, xn, out); });
    bench("K-split (160 blk)", [&] {
        split_kernel<<<dim3(LR / WARPS, CHUNKS), WARPS * 32>>>(w, xn, part);
        reduce_kernel<<<(TT * LR + 255) / 256, 256>>>(part, out);
    });
    musaFree(w); musaFree(xn); musaFree(out); musaFree(part);
    return 0;
}
