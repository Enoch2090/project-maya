// Q6_K multi-column kernel, v2: dot8-bias base against (a) R2, (b) all activation staged once (one sync),
// (c) split-plane 4-byte-aligned weight loads, (d) FP32 variant; prints register/local-memory attributes.
// Build (from worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -DSTRATA_HAS_WMMA=0 -Iinclude -Iinclude/strata/musa_compat \
//       -I/usr/local/musa/include -Ithird_party/ggml -include include/strata/musa_compat/cuda_runtime.h -x musa \
//       research/mp22/q6k_v2_bench.mu -x none build-musa/libstrata_kernels.a build-musa/libstrata_mmq.a \
//       -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/q6kv2
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/q6kv2 [head|qkv|out]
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
static inline size_t align16(size_t x) { return (x + 15) & ~(size_t) 15; }

// ALLSMEM: stage every activation block for every k up front (one sync).  PLANE: weight split-plane layout with
// aligned 4-byte loads.  Both keep the arithmetic bitwise equal to the engine.
template<int NCOLS, int NW, int ROWS, bool ALLSMEM, bool PLANE, int STAGE4 = 0, int HOIST = 0>
__launch_bounds__(NW * WARP, 1)
__global__ void dot8_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y,
                            int n_in, int n_out, size_t row_stride) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * NW + warp) * ROWS;
    const int nblk = n_in / 256, x_stride = n_in / 32;
    const int ql_sz = nblk * 128, qh_sz = nblk * 64, sc_sz = nblk * 16;
    extern __shared__ char shraw[];
    Q81Block* sh = reinterpret_cast<Q81Block*>(shraw);
    if (ALLSMEM) {
        const int total = NCOLS * nblk * 8;
        for (int i = (int) threadIdx.x; i < total; i += NW * WARP) {
            const int col = i / (nblk * 8), blk = i % (nblk * 8);
            sh[i] = x[(size_t) col * x_stride + blk];
        }
        __syncthreads();
    }
    float s[ROWS][NCOLS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s[r][j] = 0.0f;
    for (int k = lane; k < nblk * 32; k += WARP) {
        const int kbx = k / 32, kqs = k % 32;
        const int bq8 = 4 * (kqs / 16) + (kqs % 16) / 8;
        const int scale_offset = 8 * (kqs / 16) + (kqs % 16) / 4;
        const int vh_shift = 2 * ((kqs % 16) / 8);
        const int qh_idx = 8 * (kqs / 16) + kqs % 8;
        // HOIST: load this k-block's weight fragments for every row before staging + the barrier, so their memory
        // latency overlaps the activation copies / barrier / activation prep (same arithmetic, bitwise).
        int hvl[ROWS], hvh[ROWS]; const int8_t* hsc[ROWS]; float hd[ROWS];
        if (HOIST) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const int row = row0 + r;
                if (PLANE) {
                    const uint8_t* rw = w + (size_t) row * row_stride;
                    hvl[r] = (int) reinterpret_cast<const uint32_t*>(rw)[kbx * 32 + lane];
                    hvh[r] = (int) reinterpret_cast<const uint32_t*>(rw + ql_sz)[kbx * 16 + qh_idx] >> vh_shift;
                    hsc[r] = reinterpret_cast<const int8_t*>(rw + ql_sz + qh_sz) + kbx * 16 + scale_offset;
                    hd[r] = __half2float(*reinterpret_cast<const half*>(rw + ql_sz + qh_sz + sc_sz + kbx * 2));
                } else {
                    const Q6KBlock* B = reinterpret_cast<const Q6KBlock*>(w) + (size_t) row * nblk + kbx;
                    hvl[r] = load_int_b2(B->ql, kqs);
                    hvh[r] = load_int_b2(B->qh, qh_idx) >> vh_shift;
                    hsc[r] = B->scales + scale_offset;
                    hd[r] = __half2float(B->d);
                }
            }
        }
        if (!ALLSMEM) {
            if (STAGE4) {
                // 16-byte copies: each column's 8 Q8_1 blocks (288 B, 16-aligned) as 18 uint4.
                for (int i = (int) threadIdx.x; i < NCOLS * 18; i += NW * WARP) {
                    const int col = i / 18, j = i % 18;
                    const uint4* s4 = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint8_t*>(x) + (size_t) col * (size_t) x_stride * 36 + (size_t) kbx * 288);
                    reinterpret_cast<uint4*>(sh + col * 8)[j] = s4[j];
                }
            } else {
                for (int i = (int) threadIdx.x; i < NCOLS * 8; i += NW * WARP) {
                    const int col = i / 8, blk = i % 8;
                    sh[i] = x[(size_t) col * x_stride + (size_t) kbx * 8 + blk];
                }
            }
            __syncthreads();
        }
        int u[NCOLS][2];
        float d8[NCOLS][2];
        unsigned ub[NCOLS][2];
        int sb[NCOLS][2];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const int base = ALLSMEM ? (j * nblk * 8 + kbx * 8 + bq8) : (j * 8 + bq8);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                u[j][i] = reinterpret_cast<const int*>(sh[base + 2 * i].qs)[kqs % 8];
                d8[j][i] = __low2float(sh[base + 2 * i].ds);
                ub[j][i] = (unsigned) u[j][i] ^ 0x80808080u;
                sb[j][i] = (int) __musa_dot8_u32(ub[j][i], ONES, 0u) - 512;
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = row0 + r;
            int vl, vh;
            const int8_t* sc;
            float d;
            if (HOIST) {
                vl = hvl[r]; vh = hvh[r]; sc = hsc[r]; d = hd[r];
            } else if (PLANE) {
                const uint8_t* rw = w + (size_t) row * row_stride;
                vl = (int) reinterpret_cast<const uint32_t*>(rw)[kbx * 32 + lane];
                vh = (int) reinterpret_cast<const uint32_t*>(rw + ql_sz)[kbx * 16 + qh_idx] >> vh_shift;
                sc = reinterpret_cast<const int8_t*>(rw + ql_sz + qh_sz) + kbx * 16 + scale_offset;
                d = __half2float(*reinterpret_cast<const half*>(rw + ql_sz + qh_sz + sc_sz + kbx * 2));
            } else {
                const Q6KBlock* B = reinterpret_cast<const Q6KBlock*>(w) + (size_t) row * nblk + kbx;
                vl = load_int_b2(B->ql, kqs);
                vh = load_int_b2(B->qh, qh_idx) >> vh_shift;
                sc = B->scales + scale_offset;
                d = __half2float(B->d);
            }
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
        if (!ALLSMEM) __syncthreads();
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

// K-split: two blocks a row group, each over half the k-blocks, partials added by a reduce kernel (fixed order
// p0+p1).  The accumulation order per column changes (each lane's chain is half as long, then two warp sums are
// added), so this is NOT bitwise the unsplit kernel - for the token-stream check only.
template<int NCOLS, int NW, int ROWS, int KSPLIT>
__launch_bounds__(NW * WARP, 1)
__global__ void dot8_ks_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
                               float* __restrict__ yp, int n_in, int n_out, size_t row_stride) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * NW + warp) * ROWS;
    const int kpart = blockIdx.y;
    const int nblk = n_in / 256, x_stride = n_in / 32;
    const int k0 = (nblk * kpart) / KSPLIT, k1 = (nblk * (kpart + 1)) / KSPLIT;
    extern __shared__ char shraw[];
    Q81Block* sh = reinterpret_cast<Q81Block*>(shraw);
    float s[ROWS][NCOLS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s[r][j] = 0.0f;
    for (int kbx = k0; kbx < k1; ++kbx) {
        const int kqs = lane;
        const int bq8 = 4 * (kqs / 16) + (kqs % 16) / 8;
        const int scale_offset = 8 * (kqs / 16) + (kqs % 16) / 4;
        const int vh_shift = 2 * ((kqs % 16) / 8);
        const int qh_idx = 8 * (kqs / 16) + kqs % 8;
        int hvl[ROWS], hvh[ROWS]; const int8_t* hsc[ROWS]; float hd[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const Q6KBlock* B = reinterpret_cast<const Q6KBlock*>(w) + (size_t) (row0 + r) * nblk + kbx;
            hvl[r] = load_int_b2(B->ql, kqs);
            hvh[r] = load_int_b2(B->qh, qh_idx) >> vh_shift;
            hsc[r] = B->scales + scale_offset;
            hd[r] = __half2float(B->d);
        }
        for (int i = (int) threadIdx.x; i < NCOLS * 8; i += NW * WARP) {
            const int col = i / 8, blk = i % 8;
            sh[i] = x[(size_t) col * x_stride + (size_t) kbx * 8 + blk];
        }
        __syncthreads();
        int u[NCOLS][2]; float d8[NCOLS][2]; unsigned ub[NCOLS][2]; int sb[NCOLS][2];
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
            const int vl = hvl[r], vh = hvh[r];
            const int8_t* sc = hsc[r];
            const float d = hd[r];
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
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) { const int dp = i == 0 ? dp0 : dp1; ss += d8[j][i] * (dp * sc[4 * i]); }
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
            if (lane == 0 && row0 + r < n_out)
                yp[((size_t) kpart * NCOLS + j) * n_out + row0 + r] = s[r][j];
        }
}
template<int KSPLIT>
__global__ void reduce_k_split_kernel(const float* __restrict__ yp, float* __restrict__ y, int n_out, int ncols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n = (size_t) n_out * ncols;
    if (i >= n) return;
    float s = yp[i];
#pragma unroll
    for (int k = 1; k < KSPLIT; ++k) s += yp[(size_t) k * n + i];
    y[i] = s;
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
    else if (!strcmp(which, "out")) { n_in = 6144; n_out = 2560; }
    else if (!strcmp(which, "q")) { n_in = 2560; n_out = 12288; }
    else if (!strcmp(which, "gate")) { n_in = 2560; n_out = 6144; }
    else if (!strcmp(which, "shexp")) { n_in = 2560; n_out = 640; }
    const int nblk = n_in / 256;
    const size_t wb_raw = (size_t) nblk * 210 * (size_t) n_out;
    const size_t row_stride = align16((size_t) nblk * 210);
    const size_t wb_pack = row_stride * (size_t) n_out;
    uint8_t* hraw = (uint8_t*) malloc(wb_raw);
    for (size_t b = 0; b < wb_raw / 210; ++b) {
        uint8_t* q = hraw + b * 210;
        for (int i = 0; i < 128; ++i) q[i] = (uint8_t) rnd();
        for (int i = 0; i < 64; ++i) q[128 + i] = (uint8_t) rnd();
        for (int i = 0; i < 16; ++i) q[192 + i] = (uint8_t) rnd();
        const uint16_t d = (uint16_t) (0x2c00 + (rnd() & 0x0fff));
        memcpy(q + 208, &d, 2);
    }
    uint8_t* hpack = (uint8_t*) calloc(wb_pack, 1);
    for (int row = 0; row < n_out; ++row) {
        const uint8_t* r = hraw + (size_t) row * nblk * 210;
        uint8_t* dst = hpack + (size_t) row * row_stride;
        for (int b = 0; b < nblk; ++b) {
            memcpy(dst + b * 128, r + b * 210, 128);
            memcpy(dst + nblk * 128 + b * 64, r + b * 210 + 128, 64);
            memcpy(dst + nblk * 192 + b * 16, r + b * 210 + 192, 16);
            memcpy(dst + nblk * 208 + b * 2, r + b * 210 + 208, 2);
        }
    }
    std::vector<float> hx((size_t) n_in * ncols);
    for (auto& v : hx) v = ((int) (rnd() % 2001) - 1000) / 500.0f;
    uint8_t *draw, *dpack, *dx, *xq; float *dy;
    musaMalloc((void**) &draw, wb_raw); musaMalloc((void**) &dpack, wb_pack);
    musaMemcpy(draw, hraw, wb_raw, musaMemcpyHostToDevice); musaMemcpy(dpack, hpack, wb_pack, musaMemcpyHostToDevice);
    free(hraw); free(hpack);
    musaMalloc((void**) &dx, hx.size() * 4); musaMemcpy(dx, hx.data(), hx.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dy, (size_t) n_out * ncols * 4);
    musaMalloc((void**) &xq, (size_t) n_in / 32 * 36 * ncols);
    musaStream_t st; musaStreamCreate(&st);
    strata::kernels::native_quantize_q8_1((const float*) dx, xq, n_in, ncols, st);
    strata::kernels::native_mmvq(14, draw, xq, dy, n_in, n_out, ncols, st);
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
        printf("  %-34s %8.3f ms  net %8.3f  %7.1f GB/s (net %.1f)\n", name, ms, net,
               (double) wb_raw / (ms / 1e3) / 1e9, (double) wb_raw / (net / 1e3) / 1e9);
        return ms;
    };
    auto check = [&](const char* name) {
        std::vector<float> y((size_t) n_out * ncols);
        musaMemcpy(y.data(), dy, y.size() * 4, musaMemcpyDeviceToHost);
        int bad = 0; double mx = 0;
        for (size_t i = 0; i < y.size(); ++i) { if (y[i] != yref[i]) ++bad; mx = std::fmax(mx, std::fabs((double) y[i] - (double) yref[i])); }
        printf("  %-34s bitwise diff %d/%zu  max|d| %.3g\n", name, bad, y.size(), mx);
    };
    printf("shape %s: n_in %d n_out %d ncols %d raw %.1f MB packed %.1f MB\n", which, n_in, n_out, ncols, wb_raw / 1e6, wb_pack / 1e6);
    empty_ms = time_arm("empty kernel", [&] { empty_kernel<<<1, 1, 0, st>>>(); });
    time_arm("engine native_mmvq", [&] { strata::kernels::native_mmvq(14, draw, xq, dy, n_in, n_out, ncols, st); });
    check("engine native_mmvq");
    const size_t allsm = (size_t) ncols * nblk * 8 * sizeof(Q81Block);
    const size_t itersm = sizeof(Q81Block) * 64;
    auto run = [&](const char* name, size_t sh, auto launch, bool packed) {
        musaMemset(dy, 0, (size_t) n_out * ncols * 4);
        launch(); musaStreamSynchronize(st);
        check(name);
        time_arm(name, launch);
    };
    {
        // register / local-memory attributes of the instantiations
        cudaFuncAttributes a{};
        auto pr = [&](const char* nm, const void* fn) {
            if (cudaFuncGetAttributes(&a, fn) == cudaSuccess)
                printf("  attr %-28s regs %3d  local %zu  shared %zu  maxthreads %d\n", nm, a.numRegs, a.localSizeBytes, a.sharedSizeBytes, a.maxThreadsPerBlock);
        };
        pr("dot8 R4", (const void*) dot8_kernel<8, 4, 4, false, false>);
        pr("dot8 R2", (const void*) dot8_kernel<8, 4, 2, false, false>);
        pr("dot8 R1", (const void*) dot8_kernel<8, 4, 1, false, false>);
        pr("dot8 NW8 R2", (const void*) dot8_kernel<8, 8, 2, false, false>);
        pr("dot8 NW8 R1", (const void*) dot8_kernel<8, 8, 1, false, false>);
        pr("dot8 R4 allsmem", (const void*) dot8_kernel<8, 4, 4, true, false>);
        pr("dot8 R4 plane", (const void*) dot8_kernel<8, 4, 4, false, true>);
    }
    run("dot8 R4 (current fast)", itersm, [&] { dot8_kernel<8, 4, 4, false, false><<<n_out / 16, 128, itersm, st>>>(draw, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, false);
    run("dot8 R2", itersm, [&] { dot8_kernel<8, 4, 2, false, false><<<n_out / 8, 128, itersm, st>>>(draw, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, false);
    if (n_out % 4 == 0)
        run("dot8 R1", itersm, [&] { dot8_kernel<8, 4, 1, false, false><<<n_out / 4, 128, itersm, st>>>(draw, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, false);
    if (n_out % 8 == 0) {
        run("dot8 R2 STAGE4", itersm, [&] { dot8_kernel<8, 4, 2, false, false, 1><<<n_out / 8, 128, itersm, st>>>(draw, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, false);
        run("dot8 R1 STAGE4", itersm, [&] { dot8_kernel<8, 4, 1, false, false, 1><<<n_out / 4, 128, itersm, st>>>(draw, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, false);
    }
    // K-split 2 (non-bitwise; reduce p0+p1): needs KSPLIT*n_out*ncols floats of partials
    float* dyp = nullptr;
    if (musaMalloc((void**) &dyp, (size_t) 2 * n_out * ncols * 4) == musaSuccess) {
        auto ksplit_run = [&](const char* name, int R) {
            musaMemset(dy, 0, (size_t) n_out * ncols * 4);
            if (R == 2)
                dot8_ks_kernel<8, 4, 2, 2><<<dim3(n_out / 8, 2), 128, itersm, st>>>(draw, (const Q81Block*) xq, dyp, n_in, n_out, row_stride);
            else
                dot8_ks_kernel<8, 4, 1, 2><<<dim3(n_out / 4, 2), 128, itersm, st>>>(draw, (const Q81Block*) xq, dyp, n_in, n_out, row_stride);
            reduce_k_split_kernel<2><<<(n_out * ncols + 255) / 256, 256, 0, st>>>(dyp, dy, n_out, ncols);
            musaStreamSynchronize(st);
            check(name);
            time_arm(name, [&] {
                if (R == 2)
                    dot8_ks_kernel<8, 4, 2, 2><<<dim3(n_out / 8, 2), 128, itersm, st>>>(draw, (const Q81Block*) xq, dyp, n_in, n_out, row_stride);
                else
                    dot8_ks_kernel<8, 4, 1, 2><<<dim3(n_out / 4, 2), 128, itersm, st>>>(draw, (const Q81Block*) xq, dyp, n_in, n_out, row_stride);
                reduce_k_split_kernel<2><<<(n_out * ncols + 255) / 256, 256, 0, st>>>(dyp, dy, n_out, ncols);
            });
        };
        if (n_out % 8 == 0) ksplit_run("dot8 R2 KSPLIT2", 2);
        if (n_out % 4 == 0 && n_out < 60000) ksplit_run("dot8 R1 KSPLIT2", 1);
        musaFree(dyp);
    }
    if (n_out % 8 == 0)
        run("dot8 R2 HOIST", itersm, [&] { dot8_kernel<8, 4, 2, false, false, 0, 1><<<n_out / 8, 128, itersm, st>>>(draw, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, false);
    if (n_out % 4 == 0)
        run("dot8 R1 HOIST", itersm, [&] { dot8_kernel<8, 4, 1, false, false, 0, 1><<<n_out / 4, 128, itersm, st>>>(draw, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, false);
    if (n_out % 8 == 0)
        run("dot8 R2 ALLSMEM+HOIST", allsm, [&] { dot8_kernel<8, 4, 2, true, false, 0, 1><<<n_out / 8, 128, allsm, st>>>(draw, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, false);
    if (n_out % 16 == 0)
        run("dot8 NW8 R2 (256th)", itersm, [&] { dot8_kernel<8, 8, 2, false, false><<<n_out / 16, 256, itersm, st>>>(draw, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, false);
    if (n_out % 8 == 0)
        run("dot8 NW8 R1 (256th)", itersm, [&] { dot8_kernel<8, 8, 1, false, false><<<n_out / 8, 256, itersm, st>>>(draw, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, false);
    run("dot8 R4 allsmem (1 sync)", allsm, [&] { dot8_kernel<8, 4, 4, true, false><<<n_out / 16, 128, allsm, st>>>(draw, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, false);
    run("dot8 R4 plane", itersm, [&] { dot8_kernel<8, 4, 4, false, true><<<n_out / 16, 128, itersm, st>>>(dpack, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, true);
    run("dot8 R4 plane allsmem", allsm, [&] { dot8_kernel<8, 4, 4, true, true><<<n_out / 16, 128, allsm, st>>>(dpack, (const Q81Block*) xq, dy, n_in, n_out, row_stride); }, true);
    time_arm("stream_read 320x128", [&] { stream_read_kernel<<<320, 128, 0, st>>>((const uint4*) draw, wb_raw / 16, sink); });
    return 0;
}
