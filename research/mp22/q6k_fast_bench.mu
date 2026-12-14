// Candidate Q6_K multi-column kernels: 32-lane mapping kept (same load pattern and reduction as the engine),
// with the int8 dot replaced by (a) the native __musa_dot8_u32 with bias corrections (exact integer, bitwise
// equal to the engine) and (b) exact FP32 FMA accumulation (also bitwise equal).  Engine arm linked from the
// archive; every arm is compared bit for bit against it.
// Build (from worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -DSTRATA_HAS_WMMA=0 -Iinclude -Iinclude/strata/musa_compat \
//       -I/usr/local/musa/include -Ithird_party/ggml -include include/strata/musa_compat/cuda_runtime.h -x musa \
//       research/mp22/q6k_fast_bench.mu -x none build-musa/libstrata_kernels.a build-musa/libstrata_mmq.a \
//       -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/q6kfast
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/q6kfast [head|qkv|gate|out]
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
// MODE 0 = dot8 bias (exact int), 1 = fp32 FMA (exact int in float), 2 = plain __dp4a copy (reference)
template<int NCOLS, int NW, int ROWS, int MODE>
__launch_bounds__(NW * WARP, 1)
__global__ void fast_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y,
                            int n_in, int n_out) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * NW + warp) * ROWS;
    const int nblk = n_in / 256, x_stride = n_in / 32;
    extern __shared__ char shraw[];
    Q81Block* sh = reinterpret_cast<Q81Block*>(shraw);
    float s[ROWS][NCOLS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s[r][j] = 0.0f;
    for (int k = lane; k < nblk * 32; k += WARP) {
        const int kbx = k / 32, kqs = k % 32;
        for (int i = (int) threadIdx.x; i < NCOLS * 8; i += NW * WARP) {
            const int col = i / 8, blk = i % 8;
            sh[i] = x[(size_t) col * x_stride + (size_t) kbx * 8 + blk];
        }
        __syncthreads();
        const int bq8 = 4 * (kqs / 16) + (kqs % 16) / 8;
        const int scale_offset = 8 * (kqs / 16) + (kqs % 16) / 4;
        const int vh_shift = 2 * ((kqs % 16) / 8);
        const int qh_idx = 8 * (kqs / 16) + kqs % 8;
        // activation once per column
        int u[NCOLS][2];
        float d8[NCOLS][2];
        unsigned ub[NCOLS][2];
        int sb[NCOLS][2];
        float af[NCOLS][8];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                u[j][i] = reinterpret_cast<const int*>(sh[j * 8 + bq8 + 2 * i].qs)[kqs % 8];
                d8[j][i] = __low2float(sh[j * 8 + bq8 + 2 * i].ds);
                ub[j][i] = (unsigned) u[j][i] ^ 0x80808080u;
                sb[j][i] = (int) __musa_dot8_u32(ub[j][i], ONES, 0u) - 512;
            }
            if (MODE == 1) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int v = u[j][h];
                    af[j][4 * h + 0] = (float) (signed char) (v);
                    af[j][4 * h + 1] = (float) (signed char) (v >> 8);
                    af[j][4 * h + 2] = (float) (signed char) (v >> 16);
                    af[j][4 * h + 3] = (float) (signed char) (v >> 24);
                }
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
            int dp0 = 0, dp1 = 0;
            float fdp0 = 0, fdp1 = 0;
            if (MODE == 0) {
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
                    const int dd0 = U0 + rc0 - 128 * sb[j][0];
                    const int dd1 = U1 + rc1 - 128 * sb[j][1];
                    float ss = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int dp = i == 0 ? dd0 : dd1;
                        ss += d8[j][i] * (dp * sc[4 * i]);
                    }
                    s[r][j] += d * ss;
                }
                (void) dp0; (void) dp1; (void) fdp0; (void) fdp1;
            } else if (MODE == 1) {
                int vi[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
                    const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
                    vi[i] = __vsubss4(vil | vih, 0x20202020);
                }
                float wf[8];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int v = vi[h];
                    wf[4 * h + 0] = (float) (signed char) (v);
                    wf[4 * h + 1] = (float) (signed char) (v >> 8);
                    wf[4 * h + 2] = (float) (signed char) (v >> 16);
                    wf[4 * h + 3] = (float) (signed char) (v >> 24);
                }
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const float g0 = fmaf(wf[0], af[j][0], fmaf(wf[1], af[j][1], fmaf(wf[2], af[j][2], wf[3] * af[j][3])));
                    const float g1 = fmaf(wf[4], af[j][4], fmaf(wf[5], af[j][5], fmaf(wf[6], af[j][6], wf[7] * af[j][7])));
                    dp0 = (int) g0; dp1 = (int) g1;
                    float ss = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int dp = i == 0 ? dp0 : dp1;
                        ss += d8[j][i] * (dp * sc[4 * i]);
                    }
                    s[r][j] += d * ss;
                }
            } else {
                int vi[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
                    const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
                    vi[i] = __vsubss4(vil | vih, 0x20202020);
                }
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    float ss = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) ss += d8[j][i] * (__dp4a(vi[i], u[j][i], 0) * sc[4 * i]);
                    s[r][j] += d * ss;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            s[r][j] = warp_sum(s[r][j]);
            if (lane == 0) y[(size_t) j * n_out + row0 + r] = s[r][j];
        }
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
    const char* which = argc > 1 ? argv[1] : "head";
    int n_in = 2560, n_out = 248320, ncols = 8;
    if (!strcmp(which, "qkv")) { n_in = 2560; n_out = 10240; }
    else if (!strcmp(which, "gate")) { n_in = 2560; n_out = 6144; }
    else if (!strcmp(which, "out")) { n_in = 6144; n_out = 2560; }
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
    uint8_t *dw, *dx, *xq; float *dy;
    musaMalloc((void**) &dw, wb); musaMemcpy(dw, hw, wb, musaMemcpyHostToDevice); free(hw);
    musaMalloc((void**) &dx, hx.size() * 4); musaMemcpy(dx, hx.data(), hx.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dy, (size_t) n_out * ncols * 4);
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
    const int iters = n_out > 50000 ? 8 : 25;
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
        printf("  %-36s %8.3f ms  net %8.3f  %7.1f GB/s (net %.1f)\n", name, ms, net,
               (double) wb / (ms / 1e3) / 1e9, (double) wb / (net / 1e3) / 1e9);
        return ms;
    };
    auto check = [&](const char* name) {
        std::vector<float> y((size_t) n_out * ncols);
        musaMemcpy(y.data(), dy, y.size() * 4, musaMemcpyDeviceToHost);
        int bad = 0; double mx = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            if (y[i] != yref[i]) ++bad;
            mx = std::fmax(mx, std::fabs((double) y[i] - (double) yref[i]));
        }
        printf("  %-36s bitwise diff %d/%zu  max|d| %.3g\n", name, bad, y.size(), mx);
    };
    printf("shape %s: n_in %d n_out %d ncols %d weights %.1f MB\n", which, n_in, n_out, ncols, wb / 1e6);
    empty_ms = time_arm("empty kernel (overhead)", [&] { empty_kernel<<<1, 1, 0, st>>>(); });
    time_arm("engine native_mmvq", [&] { strata::kernels::native_mmvq(14, dw, xq, dy, n_in, n_out, ncols, st); });
    check("engine native_mmvq");
    const size_t shb = sizeof(Q81Block) * 64;
    auto run = [&](const char* name, size_t sh, auto launch) {
        musaMemset(dy, 0, (size_t) n_out * ncols * 4);
        launch(); musaStreamSynchronize(st);
        check(name);
        time_arm(name, launch);
    };
    run("dp4a copy NW4 R4 (reference)", shb, [&] {
        fast_kernel<8, 4, 4, 2><<<n_out / 16, 128, shb, st>>>((const Q6KBlock*) dw, (const Q81Block*) xq, dy, n_in, n_out);
    });
    run("dot8 bias NW4 R4 (exact)", shb, [&] {
        fast_kernel<8, 4, 4, 0><<<n_out / 16, 128, shb, st>>>((const Q6KBlock*) dw, (const Q81Block*) xq, dy, n_in, n_out);
    });
    run("fp32 fma NW4 R4 (exact)", shb, [&] {
        fast_kernel<8, 4, 4, 1><<<n_out / 16, 128, shb, st>>>((const Q6KBlock*) dw, (const Q81Block*) xq, dy, n_in, n_out);
    });
    run("dot8 bias NW8 R4", shb, [&] {
        fast_kernel<8, 8, 4, 0><<<n_out / 32, 256, shb, st>>>((const Q6KBlock*) dw, (const Q81Block*) xq, dy, n_in, n_out);
    });
    run("fp32 fma NW8 R4", shb, [&] {
        fast_kernel<8, 8, 4, 1><<<n_out / 32, 256, shb, st>>>((const Q6KBlock*) dw, (const Q81Block*) xq, dy, n_in, n_out);
    });
    run("dot8 bias NW4 R8", shb, [&] {
        fast_kernel<8, 4, 8, 0><<<n_out / 32, 128, shb, st>>>((const Q6KBlock*) dw, (const Q81Block*) xq, dy, n_in, n_out);
    });
    time_arm("stream_read 320x128", [&] { stream_read_kernel<<<320, 128, 0, st>>>((const uint4*) dw, wb / 16, sink); });
    return 0;
}
