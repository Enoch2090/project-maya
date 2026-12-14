// Q6_K multi-column GEMV on the small shared-expert shape [2560,640]x8 (n_out=640 -> only 40 blocks at
// ROWS=4): rows-per-warp R1/R2/R4 and K-split 2/4 with a fixed-order reduce.  Engine arm linked from the archive.
// Build (from worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -DSTRATA_HAS_WMMA=0 -Iinclude -Iinclude/strata/musa_compat \
//       -I/usr/local/musa/include -Ithird_party/ggml -include include/strata/musa_compat/cuda_runtime.h -x musa \
//       research/mp22/q6k_small_bench.mu -x none build-musa/libstrata_kernels.a build-musa/libstrata_mmq.a \
//       -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/q6ksmall
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/q6ksmall [shexp|qkv]
#include <musa_fp16.h>
#include <musa_runtime.h>
#include "strata/kernels/native_mmvq.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
struct Q6KBlock { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; };
struct Q81Block { half2 ds; int8_t qs[32]; };
static constexpr int WARP = 32;
static constexpr unsigned ONES = 0x01010101u;
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, WARP);
    return x;
}
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    return (x[2 * i32] << 0) | (x[2 * i32 + 1] << 16);
}
// CHUNKS == 1 writes y directly (same per-column accumulation order as the engine: bitwise equal);
// CHUNKS > 1 writes one partial per chunk and a separate fixed-order reduce sums them.
template<int NCOLS, int NW, int ROWS, int CHUNKS>
__launch_bounds__(NW * WARP, 1)
__global__ void q6k_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y,
                           float* __restrict__ part, int n_in, int n_out) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * NW + warp) * ROWS;
    const int nblk = n_in / 256, x_stride = n_in / 32;
    const int chunk = CHUNKS == 1 ? 0 : (int) blockIdx.y;
    const int kbx0 = (nblk * chunk) / CHUNKS, kbx1 = (nblk * (chunk + 1)) / CHUNKS;
    extern __shared__ char shraw[];
    Q81Block* sh = reinterpret_cast<Q81Block*>(shraw);
    float s[ROWS][NCOLS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s[r][j] = 0.0f;
    for (int kbx = kbx0; kbx < kbx1; ++kbx) {
        const int kqs = lane;
        for (int i = (int) threadIdx.x; i < NCOLS * 8; i += NW * WARP) {
            const int col = i / 8, blk = i % 8;
            sh[i] = x[(size_t) col * x_stride + (size_t) kbx * 8 + blk];
        }
        __syncthreads();
        const int bq8 = 4 * (kqs / 16) + (kqs % 16) / 8;
        const int scale_offset = 8 * (kqs / 16) + (kqs % 16) / 4;
        const int vh_shift = 2 * ((kqs % 16) / 8);
        const int qh_idx = 8 * (kqs / 16) + kqs % 8;
        int u[NCOLS][2];
        float d8[NCOLS][2];
        unsigned ub[NCOLS][2];
        int sb[NCOLS][2];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                u[j][i] = reinterpret_cast<const int*>(sh[j * 8 + bq8 + 2 * i].qs)[kqs % 8];
                d8[j][i] = __low2float(sh[j * 8 + bq8 + 2 * i].ds);
                ub[j][i] = (unsigned) u[j][i] ^ 0x80808080u;
                sb[j][i] = (int) __musa_dot8_u32(ub[j][i], ONES, 0u) - 512;
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = row0 + r;
            const Q6KBlock* B = w + (size_t) row * nblk + kbx;
            const int vl = load_int_b2(B->ql, kqs);
            const int vh = load_int_b2(B->qh, qh_idx) >> vh_shift;
            const int8_t* sc = B->scales + scale_offset;
            const float d = __half2float(B->d);
            const int code0 = ((vl >> 0) & 0x0f0f0f0f) | ((vh << 4) & 0x30303030);
            const int code1 = ((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030);
            const unsigned ab0 = (unsigned) (code0 + 0x60606060);
            const unsigned ab1 = (unsigned) (code1 + 0x60606060);
            const int sa0 = (int) __musa_dot8_u32(ab0, ONES, 0u) - 512;
            const int sa1 = (int) __musa_dot8_u32(ab1, ONES, 0u) - 512;
            const int rc0 = -128 * sa0 - 65536, rc1 = -128 * sa1 - 65536;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int U0 = (int) __musa_dot8_u32(ab0, ub[j][0], 0u);
                const int U1 = (int) __musa_dot8_u32(ab1, ub[j][1], 0u);
                const int dp0 = U0 + rc0 - 128 * sb[j][0];
                const int dp1 = U1 + rc1 - 128 * sb[j][1];
                float ss = d8[j][0] * (dp0 * sc[0]);
                ss += d8[j][1] * (dp1 * sc[4]);
                s[r][j] += d * ss;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            s[r][j] = warp_sum(s[r][j]);
            if (lane == 0) {
                if (CHUNKS == 1) y[(size_t) j * n_out + row0 + r] = s[r][j];
                else part[((size_t) chunk * NCOLS + j) * n_out + row0 + r] = s[r][j];
            }
        }
}
template<int NCOLS, int CHUNKS>
__global__ void reduce_kernel(const float* __restrict__ part, float* __restrict__ y, int n_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NCOLS * n_out) return;
    const int j = i / n_out, row = i - j * n_out;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) s += part[((size_t) c * NCOLS + j) * n_out + row];
    y[i] = s;
}
__global__ void stream_read_kernel(const uint4* __restrict__ w, size_t n4, float* __restrict__ out) {
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(w + i);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) out[0] = 1.0f;
}
__global__ void flush_kernel(const uint4* __restrict__ p, size_t n4, float* __restrict__ out) {
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu) out[0] = 1.0f;
}
__global__ void empty_kernel() {}
static uint32_t g_rng = 123456789u;
static uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }
int main(int argc, char** argv) {
    const char* which = argc > 1 ? argv[1] : "shexp";
    int n_in = 2560, n_out = 640, ncols = 8;
    if (!strcmp(which, "qkv")) { n_in = 2560; n_out = 10240; }
    else if (!strcmp(which, "gate")) { n_in = 2560; n_out = 6144; }
    const int nblk = n_in / 256;
    const size_t wb = (size_t) nblk * 210 * (size_t) n_out;
    uint8_t* hw = (uint8_t*) malloc(wb);
    for (size_t b = 0; b < wb / 210; ++b) {
        uint8_t* q = hw + b * 210;
        for (int i = 0; i < 128; ++i) q[i] = (uint8_t) rnd();
        for (int i = 0; i < 64; ++i) q[128 + i] = (uint8_t) rnd();
        for (int i = 0; i < 16; ++i) q[192 + i] = (uint8_t) rnd();
        const uint16_t d = (uint16_t) (0x2c00 + (rnd() & 0x0fff));
        memcpy(q + 208, &d, 2);
    }
    std::vector<float> hx((size_t) n_in * ncols);
    for (auto& v : hx) v = ((int) (rnd() % 2001) - 1000) / 500.0f;
    uint8_t *dw, *dx, *xq; float *dy, *dpart;
    musaMalloc((void**) &dw, wb); musaMemcpy(dw, hw, wb, musaMemcpyHostToDevice); free(hw);
    musaMalloc((void**) &dx, hx.size() * 4); musaMemcpy(dx, hx.data(), hx.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dy, (size_t) n_out * ncols * 4);
    musaMalloc((void**) &dpart, (size_t) 4 * ncols * n_out * 4);
    musaMalloc((void**) &xq, (size_t) n_in / 32 * 36 * ncols);
    musaStream_t st; musaStreamCreate(&st);
    strata::kernels::native_quantize_q8_1((const float*) dx, xq, n_in, ncols, st);
    strata::kernels::native_mmvq(14, dw, xq, dy, n_in, n_out, ncols, st);
    musaStreamSynchronize(st);
    std::vector<float> yref((size_t) n_out * ncols);
    musaMemcpy(yref.data(), dy, yref.size() * 4, musaMemcpyDeviceToHost);
    size_t fl = 64ull << 20; uint4* fbuf; float* sink;
    musaMalloc((void**) &fbuf, fl); musaMemset(fbuf, 0x11, fl); musaMalloc((void**) &sink, 16);
    musaEvent_t e0, e1; musaEventCreate(&e0); musaEventCreate(&e1);
    const int iters = n_out > 5000 ? 25 : 60;
    double empty_ms = 0;
    auto time_arm = [&](const char* name, auto launch) {
        launch(); musaStreamSynchronize(st);
        double sum = 0;
        for (int i = 0; i < iters; ++i) {
            flush_kernel<<<64, 256, 0, st>>>(fbuf, fl / 16, sink);
            musaEventRecord(e0, st); launch(); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms = 0; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        const double ms = sum / iters, net = ms - empty_ms;
        printf("  %-30s %8.3f ms  net %8.3f  %7.1f GB/s (net %.1f)\n", name, ms, net,
               (double) wb / (ms / 1e3) / 1e9, (double) wb / (net / 1e3) / 1e9);
        return ms;
    };
    auto check = [&](const char* name) {
        std::vector<float> y((size_t) n_out * ncols);
        musaMemcpy(y.data(), dy, y.size() * 4, musaMemcpyDeviceToHost);
        int bad = 0; double mx = 0;
        for (size_t i = 0; i < y.size(); ++i) { if (y[i] != yref[i]) ++bad; mx = std::fmax(mx, std::fabs((double) y[i] - (double) yref[i])); }
        printf("  %-30s bitwise diff %d/%zu  max|d| %.3g\n", name, bad, y.size(), mx);
    };
    printf("shape %s: n_in %d n_out %d ncols %d weights %.2f MB\n", which, n_in, n_out, ncols, wb / 1e6);
    empty_ms = time_arm("empty kernel", [&] { empty_kernel<<<1, 1, 0, st>>>(); });
    time_arm("engine native_mmvq", [&] { strata::kernels::native_mmvq(14, dw, xq, dy, n_in, n_out, ncols, st); });
    check("engine native_mmvq");
    const size_t shb = sizeof(Q81Block) * 64;
    auto run = [&](const char* name, auto launch) {
        musaMemset(dy, 0, (size_t) n_out * ncols * 4);
        launch(); musaStreamSynchronize(st);
        check(name);
        time_arm(name, launch);
    };
    auto pr = [&](const char* nm, const void* fn) {
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, fn) == cudaSuccess)
            printf("  attr %-24s regs %3d local %zu\n", nm, a.numRegs, a.localSizeBytes);
    };
    pr("R4 C1", (const void*) q6k_kernel<8, 4, 4, 1>);
    pr("R1 C1", (const void*) q6k_kernel<8, 4, 1, 1>);
    pr("R4 C2", (const void*) q6k_kernel<8, 4, 4, 2>);
    pr("R4 C4", (const void*) q6k_kernel<8, 4, 4, 4>);
    const int red_n = (ncols * n_out + 255) / 256;
#define ARM(NAME, RR, CC) run(NAME, [&] { \
        if ((CC) == 1) q6k_kernel<8, 4, RR, 1><<<n_out / (16 / RR), 128, shb, st>>>((const Q6KBlock*) dw, (const Q81Block*) xq, dy, dpart, n_in, n_out); \
        else { q6k_kernel<8, 4, RR, CC><<<dim3(n_out / (16 / RR), CC), 128, shb, st>>>((const Q6KBlock*) dw, (const Q81Block*) xq, dy, dpart, n_in, n_out); \
               reduce_kernel<8, CC><<<red_n, 256, 0, st>>>(dpart, dy, n_out); } })
    ARM("dot8 R4 C1 (40 blk)", 4, 1);
    ARM("dot8 R2 C1 (80 blk)", 2, 1);
    ARM("dot8 R1 C1 (160 blk)", 1, 1);
    ARM("dot8 R4 C2 (80+red)", 4, 2);
    ARM("dot8 R4 C4 (160+red)", 4, 4);
    ARM("dot8 R2 C2 (160+red)", 2, 2);
    ARM("dot8 R2 C4 (320+red)", 2, 4);
    ARM("dot8 R1 C2 (320+red)", 1, 2);
    time_arm("stream_read 320x128", [&] { stream_read_kernel<<<320, 128, 0, st>>>((const uint4*) dw, wb / 16, sink); });
    return 0;
}
