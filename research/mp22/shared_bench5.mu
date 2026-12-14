// Shared expert down projection (IQ4_NL [2560, 640] x 8 columns): the engine's row-a-warp kernel (4 __dp4a
// per 16 elements; MUSA's __dp4a is an emulated scalar loop) against an exact-integer __musa_dot8_u32 form
// (same sum, bitwise identical) and a 2-rows-a-warp variant.  Also the Q6_K gate/up pair: two engine calls vs one
// fused kernel (both matrices' rows in the same warp, one activation staging).
// Build: mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -Iinclude/strata/musa_compat -Iinclude \
//        -I/usr/local/musa/include -Ithird_party/ggml -include include/strata/musa_compat/cuda_runtime.h -x musa \
//        research/mp22/shared_bench5.mu -x none build-musa/libstrata_kernels.a build-musa/libstrata_mmq.a \
//        -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/shared5
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/shared5
#include <musa_runtime.h>
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/quantize_act.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
static constexpr int WARPS = 4, WARP = 32, NCOLS = 8, Q8K = 32;
static constexpr unsigned ONES = 0x01010101u;
struct Q81Block { half2 ds; int8_t qs[32]; };
struct IQ4NLBlock { half d; uint8_t qs[16]; };
static_assert(sizeof(Q81Block) == 36 && sizeof(IQ4NLBlock) == 18);
__device__ __align__(4) int8_t iq4nl_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const uint16_t* x = static_cast<const uint16_t*>(ptr);
    return (x[2 * i32] << 0) | (x[2 * i32 + 1] << 16);
}
__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o);
    return x;
}
// ---- current IQ4NL fast traits (dp4a) ----
struct IQ4Old {
    static constexpr int T = 2;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int2 v[2]; float d; };
    __device__ static W load(const IQ4NLBlock* w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        r.d = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* x, int iqs) {
        const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
        int sumi = 0;
        sumi = __dp4a(r.v[0].x, q8[0], sumi);
        sumi = __dp4a(r.v[0].y, q8[4], sumi);
        sumi = __dp4a(r.v[1].x, q8[1], sumi);
        sumi = __dp4a(r.v[1].y, q8[5], sumi);
        const float d = r.d * __low2float(x->ds);
        return d * sumi;
    }
};
// ---- exact-integer dot8 traits: 4 bytes of signed weights times 4 bytes of signed q8 ----
__device__ __forceinline__ int signed_word_dot(unsigned vb, int sv, int qw, int sq) {
    const unsigned qb = (unsigned) qw ^ 0x80808080u;
    const unsigned d = __musa_dot8_u32(vb, qb, 0u);
    return (int) d - 128 * (sv + sq) - 65536;
}
struct IQ4Dot8 {
    static constexpr int T = 2;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { unsigned vb[4]; int sv[4]; float d; };   // 4 words: v[0].x, v[0].y, v[1].x, v[1].y
    __device__ static W load(const IQ4NLBlock* w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
            r.vb[2 * i + 0] = (unsigned) v.x ^ 0x80808080u;
            r.vb[2 * i + 1] = (unsigned) v.y ^ 0x80808080u;
            r.sv[2 * i + 0] = (int) __musa_dot8_u32(r.vb[2 * i + 0], ONES, 0u) - 512;
            r.sv[2 * i + 1] = (int) __musa_dot8_u32(r.vb[2 * i + 1], ONES, 0u) - 512;
        }
        r.d = __half2float(w->d);
        return r;
    }
    __device__ static int word_sum(int qw) {
        return (int) __musa_dot8_u32((unsigned) qw ^ 0x80808080u, ONES, 0u) - 512;
    }
    __device__ static float apply(const W& r, const Q81Block* x, int iqs) {
        const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
        int sumi = 0;
        sumi += signed_word_dot(r.vb[0], r.sv[0], q8[0], word_sum(q8[0]));
        sumi += signed_word_dot(r.vb[1], r.sv[1], q8[4], word_sum(q8[4]));
        sumi += signed_word_dot(r.vb[2], r.sv[2], q8[1], word_sum(q8[1]));
        sumi += signed_word_dot(r.vb[3], r.sv[3], q8[5], word_sum(q8[5]));
        const float d = r.d * __low2float(x->ds);
        return d * sumi;
    }
};
// 1 row a warp (the engine's shape: 640 blocks for n_out 2560)
template <typename F>
__global__ void __launch_bounds__(WARPS * WARP, 1) down_row_kernel(const IQ4NLBlock* __restrict__ w,
                                                                   const Q81Block* __restrict__ x,
                                                                   float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row = int(blockIdx.x) * WARPS + warp;
    if (row >= n_out) return;
    const int bpr = n_in / 32, x_stride = n_in / Q8K;
    const IQ4NLBlock* wr = w + (std::size_t) row * bpr;
    float s[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) s[j] = 0.0f;
    for (int k = lane; k < bpr * F::T; k += WARP) {
        const int kbx = k / F::T, kqs = F::kqs(k % F::T);
        const typename F::W wv = F::load(wr + kbx, kqs);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s[j] += F::apply(wv, x + (std::size_t) j * x_stride + (std::size_t) kbx, kqs);
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        s[j] = warp_sum(s[j]);
        if (lane == 0) y[(std::size_t) j * n_out + row] = s[j];
    }
}
// 2 rows a warp, 80 items flattened over the 32 lanes (balanced 2.5 rounds), dot8 traits
__global__ void __launch_bounds__(WARPS * WARP, 1) down_row2_kernel(const IQ4NLBlock* __restrict__ w,
                                                                    const Q81Block* __restrict__ x,
                                                                    float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int r0 = (int(blockIdx.x) * WARPS + warp) * 2;
    if (r0 >= n_out) return;
    const int bpr = n_in / 32, x_stride = n_in / Q8K;
    const int items = bpr * 2;
    float s[2][NCOLS];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s[r][j] = 0.0f;
    for (int t = lane; t < 2 * items; t += WARP) {
        const int rr = (t >= items) ? 1 : 0;
        const int it = t - rr * items;
        if (r0 + rr >= n_out) continue;
        const int kbx = it / 2, kqs = 2 * (it % 2);
        const typename IQ4Dot8::W wv = IQ4Dot8::load(w + (std::size_t) (r0 + rr) * bpr + kbx, kqs);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s[rr][j] += IQ4Dot8::apply(wv, x + (std::size_t) j * x_stride + (std::size_t) kbx, kqs);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            s[r][j] = warp_sum(s[r][j]);
            if (lane == 0 && r0 + r < n_out) y[(std::size_t) j * n_out + r0 + r] = s[r][j];
        }
}

// Two warps per row (256-thread blocks, same 640 blocks): each warp takes half the k-blocks (10 of 20) and the
// pair sums its two warp partials through shared memory.  Doubles the warps in flight (2 physical warps a block,
// 26 a SM instead of 13) at half the per-warp chain; the sum groups the two halves separately (not bitwise the
// one-warp row kernel).
__global__ void __launch_bounds__(256, 1) down_row2w_kernel(const IQ4NLBlock* __restrict__ w,
                                                             const Q81Block* __restrict__ x,
                                                             float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row = int(blockIdx.x) * 4 + (warp >> 1);
    const int half = warp & 1;
    if (row >= n_out) return;
    const int bpr = n_in / 32, x_stride = n_in / Q8K;
    const int hb = bpr / 2;
    const IQ4NLBlock* wr = w + (std::size_t) row * bpr;
    float s[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) s[j] = 0.0f;
    if (half == 0 || bpr - hb == hb) {
        for (int it = lane; it < hb * 2; it += WARP) {
            const int kbx = half * hb + it / 2, kqs = 2 * (it % 2);
            const typename IQ4Dot8::W wv = IQ4Dot8::load(wr + kbx, kqs);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) s[j] += IQ4Dot8::apply(wv, x + (std::size_t) j * x_stride + (std::size_t) kbx, kqs);
        }
    } else {
        const int kbx0 = hb, kbx1 = bpr;   // odd bpr: second half takes the rest
        for (int it = lane; it < (kbx1 - kbx0) * 2; it += WARP) {
            const int kbx = kbx0 + it / 2, kqs = 2 * (it % 2);
            const typename IQ4Dot8::W wv = IQ4Dot8::load(wr + kbx, kqs);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) s[j] += IQ4Dot8::apply(wv, x + (std::size_t) j * x_stride + (std::size_t) kbx, kqs);
        }
    }
    __shared__ float red[4][2][NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) s[j] = warp_sum(s[j]);
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) red[warp >> 1][half][j] = s[j];
    __syncthreads();
    if (half == 0 && lane == 0)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) y[(std::size_t) j * n_out + row] = red[warp >> 1][0][j] + red[warp >> 1][1][j];
}
__global__ void empty_kernel() {}
__global__ void flush_kernel(const uint4* __restrict__ p, size_t n4, float* __restrict__ out) {
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i); acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) out[0] = 1.0f;
}
static void* dev(size_t n) { void* p = nullptr; if (musaMalloc(&p, n) != musaSuccess) { printf("OOM\n"); exit(1); } musaMemset(p, 0, n); return p; }
int main() {
    musaStream_t st; musaStreamCreate(&st);
    musaEvent_t e0, e1; musaEventCreate(&e0); musaEventCreate(&e1);
    size_t fl = 64ull << 20; uint4* fbuf; float* sink;
    musaMalloc((void**) &fbuf, fl); musaMemset(fbuf, 0x11, fl); musaMalloc((void**) &sink, 16);
    const int n_in = 640, n_out = 2560, bpr = n_in / 32;
    const size_t wbytes = (size_t) n_out * bpr * sizeof(IQ4NLBlock);
    std::vector<uint8_t> hw(wbytes);
    uint32_t rng = 12345u;
    for (auto& b : hw) { rng = rng * 1664525u + 1013904223u; b = (uint8_t) (rng >> 24); }
    for (int r = 0; r < n_out; ++r)
        for (int k = 0; k < bpr; ++k) {   // valid-ish half scale in d
            uint16_t h = 0x3000 + (uint16_t) (rng & 0x0fff);
            memcpy(&hw[((size_t) r * bpr + k) * sizeof(IQ4NLBlock)], &h, 2);
        }
    // quantize random activations through the engine so the q8_1 blocks are valid
    std::vector<float> xf((size_t) n_in * NCOLS);
    for (auto& v : xf) { rng = rng * 1664525u + 1013904223u; v = ((int) (rng % 2001) - 1000) / 500.0f; }
    void *dw = dev(wbytes), *dxf = dev(xf.size() * 4), *dxq = dev((size_t) (n_in / 32) * 36 * NCOLS);
    float* dy = (float*) dev((size_t) n_out * NCOLS * 4);
    float* dy2 = (float*) dev((size_t) n_out * NCOLS * 4);
    float* dy3 = (float*) dev((size_t) n_out * NCOLS * 4);
    musaMemcpy(dw, hw.data(), wbytes, musaMemcpyHostToDevice);
    musaMemcpy(dxf, xf.data(), xf.size() * 4, musaMemcpyHostToDevice);
    strata::kernels::native_quantize_q8_1((const float*) dxf, (void*) dxq, n_in, NCOLS, st);
    strata::kernels::native_mmvq(20, dw, dxq, dy, n_in, n_out, NCOLS, st);
    musaStreamSynchronize(st);
    std::vector<float> yref((size_t) n_out * NCOLS);
    musaMemcpy(yref.data(), dy, yref.size() * 4, musaMemcpyDeviceToHost);
    auto cmp = [&](const char* nm, float* d) {
        std::vector<float> y(yref.size()); musaMemcpy(y.data(), d, y.size() * 4, musaMemcpyDeviceToHost);
        int bad = 0; double mx = 0;
        for (size_t i = 0; i < y.size(); ++i) { if (y[i] != yref[i]) ++bad; mx = std::fmax(mx, std::fabs((double) y[i] - (double) yref[i])); }
        printf("  %-22s bitwise diff %d/%zu max|d| %.3g\n", nm, bad, y.size(), mx);
    };
    double empty = 0;
    auto timeit = [&](const char* nm, auto launch) {
        launch(); musaStreamSynchronize(st);
        double sum = 0; const int iters = 100;
        for (int i = 0; i < iters; ++i) {
            flush_kernel<<<64, 256, 0, st>>>(fbuf, fl / 16, sink);
            musaEventRecord(e0, st); launch(); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        printf("  %-26s %8.2f us raw, net %8.2f us\n", nm, sum / iters * 1000, sum / iters * 1000 - empty);
    };
    timeit("empty kernel", [&] { empty_kernel<<<1, 1, 0, st>>>(); });
    {
        double sum = 0; const int iters = 200;
        for (int i = 0; i < iters; ++i) {
            musaEventRecord(e0, st); empty_kernel<<<1, 1, 0, st>>>(); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        empty = sum / iters * 1000;
        printf("  empty kernel %8.2f us (used as net offset)\n", empty);
    }
    printf("== IQ4_NL down [n_in=%d, n_out=%d, cols=%d] ==\n", n_in, n_out, NCOLS);
    timeit("engine native_mmvq(20)", [&] { strata::kernels::native_mmvq(20, dw, dxq, dy, n_in, n_out, NCOLS, st); });
    timeit("row kernel dp4a (old)", [&] { down_row_kernel<IQ4Old><<<n_out / WARPS, WARPS * WARP, 0, st>>>((const IQ4NLBlock*) dw, (const Q81Block*) dxq, dy2, n_in, n_out); });
    cmp("old vs engine", dy2);
    timeit("row kernel dot8", [&] { down_row_kernel<IQ4Dot8><<<n_out / WARPS, WARPS * WARP, 0, st>>>((const IQ4NLBlock*) dw, (const Q81Block*) dxq, dy3, n_in, n_out); });
    cmp("dot8 vs engine", dy3);
    timeit("row2 dot8 (2 rows/warp)", [&] { down_row2_kernel<<<n_out / (WARPS * 2), WARPS * WARP, 0, st>>>((const IQ4NLBlock*) dw, (const Q81Block*) dxq, dy3, n_in, n_out); });
    cmp("row2 dot8 vs engine", dy3);
    timeit("row2w dot8 (2 warps/row)", [&] { down_row2w_kernel<<<n_out / 4, 256, 0, st>>>((const IQ4NLBlock*) dw, (const Q81Block*) dxq, dy2, n_in, n_out); });
    cmp("row2w vs engine", dy2);
    return 0;
}
