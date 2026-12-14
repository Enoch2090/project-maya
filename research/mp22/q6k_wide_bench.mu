// Bench for a repacked Q6_K multi-column GEMV: split-plane 16-byte-aligned weights (ql|qh|scales|d per row,
// row padded to 16 B) and a "wide" mapping (8 lanes a block, 4 iqs a lane, 16 B loads) against the engine's raw
// layout.  Also the same 32-lane mapping with 4-byte aligned loads (bitwise equal to the engine).
// Build (from worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -DSTRATA_HAS_WMMA=0 -Iinclude -Iinclude/strata/musa_compat \
//       -I/usr/local/musa/include -Ithird_party/ggml -include include/strata/musa_compat/cuda_runtime.h -x musa \
//       research/mp22/q6k_wide_bench.mu -x none build-musa/libstrata_kernels.a build-musa/libstrata_mmq.a \
//       -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/q6kwide
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/q6kwide [head|qkv|gate|out]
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
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, WARP);
    return x;
}
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    return (x[2 * i32] << 0) | (x[2 * i32 + 1] << 16);
}
// ---- 32-lane mapping, split-plane weights, 4-byte aligned loads, no bounds checks.  Bitwise equal to engine.
template<int NCOLS, int NW, int ROWS>
__launch_bounds__(NW * WARP, 1)
__global__ void plane_kernel(const uint8_t* __restrict__ wpack, const Q81Block* __restrict__ x,
                             float* __restrict__ y, int n_in, int n_out, size_t row_stride) {
    const int lane = threadIdx.x & 31, warp = int(threadIdx.x) >> 5;
    const int row0 = (int(blockIdx.x) * NW + warp) * ROWS;
    const int nblk = n_in / 256, x_stride = n_in / 32;
    const int ql_sz = nblk * 128, qh_sz = nblk * 64, sc_sz = nblk * 16;
    const float* xf = (const float*) nullptr;
    (void) xf;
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
        // activation and per-column scale: same values as the engine's loadact / applya
        int u[NCOLS][2]; float d8[NCOLS][2];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                u[j][i] = reinterpret_cast<const int*>(sh[j * 8 + bq8 + 2 * i].qs)[kqs % 8];
                d8[j][i] = __low2float(sh[j * 8 + bq8 + 2 * i].ds);
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = row0 + r;
            const uint8_t* rw = wpack + (size_t) row * row_stride;
            const uint32_t vl = reinterpret_cast<const uint32_t*>(rw)[kbx * 32 + lane];
            const uint32_t vh = reinterpret_cast<const uint32_t*>(rw + ql_sz)[kbx * 16 + qh_idx] >> vh_shift;
            const int8_t* sc = reinterpret_cast<const int8_t*>(rw + ql_sz + qh_sz) + kbx * 16 + scale_offset;
            const float d = __half2float(*reinterpret_cast<const half*>(rw + ql_sz + qh_sz + sc_sz + kbx * 2));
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

// ---- wide mapping: 8 lanes a Q6_K block, 4 consecutive iqs a lane, 16-byte loads; 4 rows a 32-lane sub-warp.
// FOLD: fold d*d8*sc into float weights and use FMA (fewer ALU ops, different rounding).
// SMEM: stage the padded activation slice for this kbx in shared memory (one sync per side) instead of L1.
template<int NCOLS, int NW, bool FOLD, bool SMEM>
__launch_bounds__(NW * WARP, 1)
__global__ void wide_kernel(const uint8_t* __restrict__ wpack, const uint8_t* __restrict__ act,
                            float* __restrict__ y, int n_in, int n_out, size_t row_stride, size_t act_stride) {
    const int lane = threadIdx.x & 31, sub = int(threadIdx.x) >> 5, grp = lane >> 3, c = lane & 7;
    const int row = (int(blockIdx.x) * NW + sub) * 4 + grp;
    const int nblk = n_in / 256;
    const int ql_sz = nblk * 128, qh_sz = nblk * 64, sc_sz = nblk * 16;
    const int qh_chunk = (c >> 2) * 2 + (c & 1);
    const int shift = 2 * ((c >> 1) & 1);
    const int bq0 = 4 * (c >> 2) + ((c >> 1) & 1);
    const int s0 = c + (c & 4);
    extern __shared__ char shraw[];
    uint8_t* sh = reinterpret_cast<uint8_t*>(shraw);
    const uint8_t* rw = wpack + (size_t) row * row_stride;
    const uint8_t* qlp = rw;
    const uint8_t* qhp = rw + ql_sz;
    const int8_t* scp = reinterpret_cast<const int8_t*>(rw + ql_sz + qh_sz);
    const uint8_t* dp = rw + ql_sz + qh_sz + sc_sz;
    float s[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) s[j] = 0.0f;
    for (int kbx = 0; kbx < nblk; ++kbx) {
        if (SMEM) {
            // NCOLS * 8 padded blocks, 3 uint4 each
            const int n4 = NCOLS * 8 * 3;
            const uint4* src = reinterpret_cast<const uint4*>(act);
            uint4* dst = reinterpret_cast<uint4*>(sh);
            (void) src; (void) dst;
            for (int i = (int) threadIdx.x; i < n4; i += NW * WARP) {
                const int blk = i / 3, w = i % 3;
                const int col = blk / 8, b = blk % 8;
                const uint4* sp = reinterpret_cast<const uint4*>(act + (size_t) col * act_stride + (size_t) (kbx * 8 + b) * 48);
                reinterpret_cast<uint4*>(sh + blk * 48)[w] = sp[w];
            }
            __syncthreads();
        }
        const uint4 ql4 = *reinterpret_cast<const uint4*>(qlp + (size_t) kbx * 128 + 16 * c);
        const uint4 qh4 = *reinterpret_cast<const uint4*>(qhp + (size_t) kbx * 64 + 16 * qh_chunk);
        const int sc0 = scp[kbx * 16 + s0], sc1 = scp[kbx * 16 + s0 + 4];
        const float d = __half2float(*reinterpret_cast<const half*>(dp + kbx * 2));
        const int vl[4] = {(int) ql4.x, (int) ql4.y, (int) ql4.z, (int) ql4.w};
        const int vhr[4] = {(int) qh4.x >> shift, (int) qh4.y >> shift, (int) qh4.z >> shift, (int) qh4.w >> shift};
        int vi0[4], vi1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            vi0[j] = __vsubss4((vl[j] & 0x0f0f0f0f) | ((vhr[j] << 4) & 0x30303030), 0x20202020);
            vi1[j] = __vsubss4(((vl[j] >> 4) & 0x0f0f0f0f) | (((vhr[j] >> 4) << 4) & 0x30303030), 0x20202020);
        }
        const int qoff = 16 * (c & 1);
#pragma unroll
        for (int col = 0; col < NCOLS; ++col) {
            const uint8_t* base = SMEM ? (sh + (col * 8) * 48) : (act + (size_t) col * act_stride);
            const uint8_t* b0 = base + (size_t) (SMEM ? bq0 : (kbx * 8 + bq0)) * 48;
            const uint8_t* b2 = base + (size_t) (SMEM ? bq0 + 2 : (kbx * 8 + bq0 + 2)) * 48;
            const uint4 u0 = *reinterpret_cast<const uint4*>(b0 + qoff);
            const uint4 u1 = *reinterpret_cast<const uint4*>(b2 + qoff);
            const int* u0v = reinterpret_cast<const int*>(&u0);
            const int* u1v = reinterpret_cast<const int*>(&u1);
            float d80, d81;
            if (SMEM) {
                d80 = __low2float(*reinterpret_cast<const half2*>(b0 + 32));
                d81 = __low2float(*reinterpret_cast<const half2*>(b2 + 32));
            } else {
                d80 = __low2float(*reinterpret_cast<const half2*>(base + (size_t) (kbx * 8 + bq0) * 48 + 32));
                d81 = __low2float(*reinterpret_cast<const half2*>(base + (size_t) (kbx * 8 + bq0 + 2) * 48 + 32));
            }
            if (FOLD) {
                const float f0 = d * d80 * (float) sc0, f1 = d * d81 * (float) sc1;
                float ss = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ss = fmaf((float) __dp4a(vi0[j], u0v[j], 0), f0, ss);
                    ss = fmaf((float) __dp4a(vi1[j], u1v[j], 0), f1, ss);
                }
                s[col] += ss;
            } else {
                float ss = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ss += d80 * (__dp4a(vi0[j], u0v[j], 0) * sc0);
                    ss += d81 * (__dp4a(vi1[j], u1v[j], 0) * sc1);
                }
                s[col] += d * ss;
            }
        }
        if (SMEM) __syncthreads();
    }
#pragma unroll
    for (int col = 0; col < NCOLS; ++col) {
        float v = s[col];
        v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
        v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
        v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
        if (c == 0) y[(size_t) col * n_out + row] = v;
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
static inline size_t align16(size_t x) { return (x + 15) & ~(size_t) 15; }

int main(int argc, char** argv) {
    const char* which = argc > 1 ? argv[1] : "head";
    int n_in = 2560, n_out = 248320, ncols = 8;
    if (!strcmp(which, "qkv")) { n_in = 2560; n_out = 10240; }
    else if (!strcmp(which, "gate")) { n_in = 2560; n_out = 6144; }
    else if (!strcmp(which, "out")) { n_in = 6144; n_out = 2560; }
    const int nblk = n_in / 256;
    const size_t wb_raw = (size_t) nblk * 210 * (size_t) n_out;
    const size_t row_stride = align16((size_t) nblk * 210);
    const size_t wb = row_stride * (size_t) n_out;
    uint8_t* hraw = (uint8_t*) malloc(wb_raw);
    for (size_t b = 0; b < wb_raw / 210; ++b) {
        uint8_t* q = hraw + b * 210;
        for (int i = 0; i < 128; ++i) q[i] = (uint8_t) rnd();
        for (int i = 0; i < 64; ++i) q[128 + i] = (uint8_t) rnd();
        for (int i = 0; i < 16; ++i) q[192 + i] = (uint8_t) rnd();
        const uint16_t d = (uint16_t) (0x2c00 + (rnd() & 0x0fff));
        memcpy(q + 208, &d, 2);
    }
    // repack split-plane
    uint8_t* hpack = (uint8_t*) calloc(wb, 1);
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
    uint8_t *draw, *dpack, *dx, *xq, *xpad; float *dy;
    musaMalloc((void**) &draw, wb_raw); musaMalloc((void**) &dpack, wb);
    musaMemcpy(draw, hraw, wb_raw, musaMemcpyHostToDevice);
    musaMemcpy(dpack, hpack, wb, musaMemcpyHostToDevice);
    free(hraw); free(hpack);
    musaMalloc((void**) &dx, hx.size() * 4); musaMemcpy(dx, hx.data(), hx.size() * 4, musaMemcpyHostToDevice);
    musaMalloc((void**) &dy, (size_t) n_out * ncols * 4);
    const size_t xqb = (size_t) n_in / 32 * 36 * ncols;
    const size_t act_stride = (size_t) nblk * 8 * 48;
    musaMalloc((void**) &xq, xqb);
    musaMalloc((void**) &xpad, act_stride * ncols);
    musaStream_t st; musaStreamCreate(&st);
    strata::kernels::native_quantize_q8_1((const float*) dx, xq, n_in, ncols, st);
    musaStreamSynchronize(st);
    {   // repack activation to padded 48-byte blocks, qs first
        std::vector<uint8_t> hr(xqb), hp(act_stride * ncols, 0);
        musaMemcpy(hr.data(), xq, xqb, musaMemcpyDeviceToHost);
        for (int col = 0; col < ncols; ++col)
            for (int b = 0; b < nblk * 8; ++b) {
                const uint8_t* s = hr.data() + ((size_t) col * nblk * 8 + b) * 36;
                uint8_t* d = hp.data() + (size_t) col * act_stride + (size_t) b * 48;
                memcpy(d, s + 4, 32);
                memcpy(d + 32, s, 4);
            }
        musaMemcpy(xpad, hp.data(), hp.size(), musaMemcpyHostToDevice);
    }
    strata::kernels::native_mmvq(14, draw, xq, dy, n_in, n_out, ncols, st);
    musaStreamSynchronize(st);
    std::vector<float> yref((size_t) n_out * ncols);
    musaMemcpy(yref.data(), dy, yref.size() * 4, musaMemcpyDeviceToHost);
    size_t fl = 64ull << 20; uint4* fbuf; float* sink;
    musaMalloc((void**) &fbuf, fl); musaMemset(fbuf, 0x11, fl); musaMalloc((void**) &sink, 16);
    musaEvent_t e0, e1; musaEventCreate(&e0); musaEventCreate(&e1);
    const int iters = n_out > 50000 ? 8 : 25;
    double empty_ms = 0;
    auto time_arm = [&](const char* name, auto launch, bool do_flush) {
        launch(); musaStreamSynchronize(st);
        double sum = 0;
        for (int i = 0; i < iters; ++i) {
            if (do_flush) flush_kernel<<<64, 256, 0, st>>>(fbuf, fl / 16, sink);
            musaEventRecord(e0, st); launch(); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms = 0; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        const double ms = sum / iters;
        const double net = ms - empty_ms;
        printf("  %-40s %8.3f ms  net %8.3f ms  %7.1f GB/s (net %.1f)\n", name, ms, net,
               (double) wb_raw / (ms / 1e3) / 1e9, (double) wb_raw / (net / 1e3) / 1e9);
        return ms;
    };
    auto check = [&](const char* name, bool exact) {
        std::vector<float> y((size_t) n_out * ncols);
        musaMemcpy(y.data(), dy, y.size() * 4, musaMemcpyDeviceToHost);
        int bad = 0; double mx = 0, sum = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            if (y[i] != yref[i]) ++bad;
            const double dd = std::fabs((double) y[i] - (double) yref[i]);
            mx = std::fmax(mx, dd); sum += dd;
        }
        printf("  %-40s %s bitwise diff %d/%zu  max|d| %.3g  mean|d| %.3g\n", name, exact ? "exact" : "approx", bad, y.size(), mx, sum / y.size());
    };
    printf("shape %s: n_in %d n_out %d ncols %d  raw %.1f MB packed %.1f MB\n", which, n_in, n_out, ncols, wb_raw / 1e6, wb / 1e6);
    empty_ms = time_arm("empty kernel (event overhead, flush)", [&] { empty_kernel<<<1, 1, 0, st>>>(); }, true);
    time_arm("engine native_mmvq (raw, current)", [&] {
        strata::kernels::native_mmvq(14, draw, xq, dy, n_in, n_out, ncols, st);
    }, true);
    check("engine native_mmvq", true);
    auto run_candidate = [&](const char* name, bool exact, size_t shb, auto launch) {
        musaMemset(dy, 0, (size_t) n_out * ncols * 4);
        launch(); musaStreamSynchronize(st);
        check(name, exact);
        time_arm(name, launch, true);
    };
    run_candidate("plane32 NW4 R4 (bitwise, split-plane)", true, sizeof(Q81Block) * 64, [&] {
        plane_kernel<8, 4, 4><<<n_out / 16, 128, sizeof(Q81Block) * 64, st>>>(dpack, (const Q81Block*) xq, dy, n_in, n_out, row_stride);
    });
    run_candidate("wide NW4 (16 rows/blk, global act)", false, 0, [&] {
        wide_kernel<8, 4, false, false><<<n_out / 16, 128, 0, st>>>(dpack, xpad, dy, n_in, n_out, row_stride, act_stride);
    });
    run_candidate("wide NW8 (32 rows/blk, global act)", false, 0, [&] {
        wide_kernel<8, 8, false, false><<<n_out / 32, 256, 0, st>>>(dpack, xpad, dy, n_in, n_out, row_stride, act_stride);
    });
    run_candidate("wide NW4 FOLD (global act)", false, 0, [&] {
        wide_kernel<8, 4, true, false><<<n_out / 16, 128, 0, st>>>(dpack, xpad, dy, n_in, n_out, row_stride, act_stride);
    });
    run_candidate("wide NW4 SMEM (staged act)", false, 8 * 8 * 48, [&] {
        wide_kernel<8, 4, false, true><<<n_out / 16, 128, 8 * 8 * 48, st>>>(dpack, xpad, dy, n_in, n_out, row_stride, act_stride);
    });
    run_candidate("wide NW4 SMEM FOLD", false, 8 * 8 * 48, [&] {
        wide_kernel<8, 4, true, true><<<n_out / 16, 128, 8 * 8 * 48, st>>>(dpack, xpad, dy, n_in, n_out, row_stride, act_stride);
    });
    time_arm("stream_read 320x128", [&] { stream_read_kernel<<<320, 128, 0, st>>>((const uint4*) draw, wb_raw / 16, sink); }, true);
    return 0;
}
