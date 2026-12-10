// Standalone prototype: expert GEMM that dequantises EXP4-SoA weights straight into shared memory,
// so the FP16 copy never reaches global memory.  Engine orientation and shape:
//   12 experts x C[4096][256] = W[4096][4096] * X[256][4096]^T   (103 GFLOP)
// Bit-identical to the dequant-then-muBLAS path (max|diff| = 0.000000).
//
// Measured ladder on one MTT S4000 (GPU0), same shape, each step is one change:
//   16x16x16 MMA, no smem padding, warp tile 64x32, naive       1.2 TF
//   + block tile 128x128 over 1024 threads (8 physical warps)    5.0 TF
//   + smem stride padded off the 16-bank multiple                6.6 TF
//   + K-loop register prefetch                                   7.0 TF   (prefetch later HURT: see below)
//   + MMA.32x32x16 (native size; 16x16x16 only reaches 16.3 TF)  22.0 TF
//   + odd-word smem strides (perfect bank spread)                28.1 TF
//   + warp tile 64x128 (load:mma 1.0 -> 0.75)                    36.9 TF
//   + weights row-major in smem (no transposed scatter store)    38.9 TF
//   + half2 dequant conversion                                   39.3 TF
// The fused variant (dequantising the weight tile on the fly) tracks it at 33.3 TF.
//
// Break-even against the current two-pass path (dequantise to FP16 + muBLAS) is about 38 TFLOPS
// for gate/up and about break-even for down, so this is close but not yet a replacement.
// muBLAS reaches 70.6 TFLOPS on the same shape.  What is still missing vs muBLAS: 16 accumulators
// per warp (the stock crt/mma.h allocates 32 floats per 32x32 accumulator, so 8 already costs
// 256 floats/thread), and the hand-written address arithmetic that keeps a 50-instruction loop.
//
// Build/run: mcc -O3 --offload-arch=mp_22 research/mp22/fused_exp4_gemm.mu -o /tmp/fused && /tmp/fused
#define __MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS__
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <crt/mma.h>
#undef __MUSA_INCLUDE_COMPILER_INTERNAL_HEADERS__
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <cstring>
using namespace mtmusa::wmma;

struct __align__(16) EXP4Row { uint8_t qs[2048]; uint8_t scales[64]; __half d[16]; };

// Native MMA.32x32x16 version of the fused expert GEMM.
//   C[MW][NR] = W[MW][K] * X[NR][K]^T, batched over experts.
// A (weights) lives in smem TRANSPOSED as [k][m] (col_major fragment), B (activations) as [n][k].
// Block 256 (weight rows) x 128 (activation rows); 1024 threads = 8 physical warps; warp tile 64x64
// = 2x2 accumulators of 32x32; BK = 64.  Weight tiles are dequantised straight into smem.
constexpr int BM = 256, BN = 256, BK = 64, NT = 1024;
constexpr int LDW = 266;   // halves per k-row of the transposed weight tile (132 words, mod 16 = 4)
constexpr int LDX = 66;    // halves per activation row (34 words, mod 16 = 2)

template<bool FUSED>
__global__ void __launch_bounds__(NT) gemm4(const __half* __restrict__ X,
                                            const __half* __restrict__ W16,
                                            const EXP4Row* __restrict__ WQ,
                                            float* __restrict__ C, int NR, int K) {
    const int e = blockIdx.z;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int tid = threadIdx.x, wave = tid >> 7;
    const int wm = wave >> 1, wn = wave & 1;          // 4 (M) x 2 (N) warp grid, warp tile 64 x 128

    __shared__ __align__(16) __half sWt[BM][LDX];     // [m][k]  (row-major A)
    __shared__ __align__(16) __half sX[BN][LDX];      // [n][k]

    fragment<accumulator, 32, 32, 16, float> acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) fill_fragment(acc[i][j], 0.0f);

    const EXP4Row* wq = WQ + (size_t)e * 4096;
    const __half* xg = X + (size_t)e * NR * K;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // ---- activations: 8192 halves / 1024 threads = 8 each -> one row, 8 consecutive k
        {
#pragma unroll
            for (int repx = 0; repx < 2; ++repx) {
                const int n = (tid >> 3) + repx * 128, c8 = tid & 7;
                const int gn = n0 + n;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (gn < NR) v = *(const uint4*)(xg + (size_t)gn * K + k0 + c8 * 8);
                const uint* s2 = (const uint*)&v;
                uint* d2 = (uint*)&sX[n][c8 * 8];
                d2[0] = s2[0]; d2[1] = s2[1]; d2[2] = s2[2]; d2[3] = s2[3];
            }
        }
        // ---- weights: 256 rows x 64 k = 16384 halves / 1024 threads = 16 each (2 groups of 8)
        {
            const int kbx = k0 >> 8, s0 = k0 & 255, lane_base = s0 >> 3;
#pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                const int g = tid + rep * NT;
                const int m = g >> 3, c = g & 7;
                const int gm = m0 + m;
                const int lane = c + lane_base;
                const int ib = lane >> 2, il = lane & 3;
                __half h[8];
                if (!FUSED) {
                    if (gm < 4096) {
                        const uint4 w = *(const uint4*)(W16 + (size_t)e * 4096 * K + (size_t)gm * K + k0 + c * 8);
                        std::memcpy(h, &w, 16);
                    } else {
#pragma unroll
                        for (int q = 0; q < 8; ++q) h[q] = __float2half(0.f);
                    }
                } else if (gm < 4096) {
                    const EXP4Row* row = wq + gm;
                    const int sc_idx = (kbx << 3) + ib;
                    const float d = __half2float(row->d[kbx]) *
                                    (float)(1 + 2 * ((row->scales[sc_idx >> 1] >> (4 * (sc_idx & 1))) & 0xf));
                    const float d2f = 2.0f * d, doff = -15.0f * d;
                    const uint32_t ww = ((const uint32_t*)(row->qs + kbx * 128 + ib * 16))[il];
                    const uint32_t b0 = ww & 0xFFu, b1 = (ww >> 8) & 0xFFu, b2 = (ww >> 16) & 0xFFu, b3 = (ww >> 24) & 0xFFu;
                    const half2 p0 = __floats2half2_rn(fmaf(d2f, (float)(b0 & 0xF), doff), fmaf(d2f, (float)(b1 & 0xF), doff));
                    const half2 p1 = __floats2half2_rn(fmaf(d2f, (float)(b2 & 0xF), doff), fmaf(d2f, (float)(b3 & 0xF), doff));
                    const half2 p2 = __floats2half2_rn(fmaf(d2f, (float)(b0 >> 4), doff), fmaf(d2f, (float)(b1 >> 4), doff));
                    const half2 p3 = __floats2half2_rn(fmaf(d2f, (float)(b2 >> 4), doff), fmaf(d2f, (float)(b3 >> 4), doff));
                    std::memcpy(h + 0, &p0, 4);
                    std::memcpy(h + 2, &p1, 4);
                    std::memcpy(h + 4, &p2, 4);
                    std::memcpy(h + 6, &p3, 4);
                } else {
#pragma unroll
                    for (int q = 0; q < 8; ++q) h[q] = __float2half(0.f);
                }
                {
                    const uint* sq = (const uint*)h;
                    uint* dq = (uint*)&sWt[m][c * 8];
                    dq[0] = sq[0]; dq[1] = sq[1]; dq[2] = sq[2]; dq[3] = sq[3];
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            fragment<matrix_a, 32, 32, 16, __half, row_major> fa[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) load_matrix_sync(fa[i], &sWt[wm * 64 + i * 32][kk], LDX);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                fragment<matrix_b, 32, 32, 16, __half, col_major> fb;
                load_matrix_sync(fb, &sX[wn * 128 + j * 32][kk], LDX);
#pragma unroll
                for (int i = 0; i < 2; ++i) mma_sync(acc[i][j], fa[i], fb, acc[i][j]);
            }
        }
        __syncthreads();
    }

    float* ce = C + (size_t)e * 4096 * NR;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int rm = m0 + wm * 64 + i * 32;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int cn = n0 + wn * 128 + j * 32;
            if (rm < 4096 && cn < NR) store_matrix_sync(&ce[(size_t)rm * NR + cn], acc[i][j], NR, mem_row_major);
        }
    }
}

__global__ void deq_full(const EXP4Row* __restrict__ w, __half* __restrict__ out, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const EXP4Row* r = w + row;
    __half* o = out + (size_t)row * 4096;
    for (int kg = threadIdx.x; kg < 512; kg += blockDim.x) {
        const int kbx = kg >> 5, ib = (kg >> 2) & 7, il = kg & 3;
        const int sc_idx = (kbx << 3) + ib;
        const float d = __half2float(r->d[kbx]) * (float)(1 + 2 * ((r->scales[sc_idx >> 1] >> (4 * (sc_idx & 1))) & 0xf));
        const float d2 = 2.0f * d, doff = -15.0f * d;
        const uint32_t ww = ((const uint32_t*)(r->qs + kbx * 128 + ib * 16))[il];
        const uint32_t b0 = ww & 0xFFu, b1 = (ww >> 8) & 0xFFu, b2 = (ww >> 16) & 0xFFu, b3 = (ww >> 24) & 0xFFu;
        __half* q = o + kbx * 256 + 8 * (ib * 4 + il);
        q[0] = __float2half(fmaf(d2, (float)(b0 & 0xF), doff));
        q[1] = __float2half(fmaf(d2, (float)(b1 & 0xF), doff));
        q[2] = __float2half(fmaf(d2, (float)(b2 & 0xF), doff));
        q[3] = __float2half(fmaf(d2, (float)(b3 & 0xF), doff));
        q[4] = __float2half(fmaf(d2, (float)(b0 >> 4), doff));
        q[5] = __float2half(fmaf(d2, (float)(b1 >> 4), doff));
        q[6] = __float2half(fmaf(d2, (float)(b2 >> 4), doff));
        q[7] = __float2half(fmaf(d2, (float)(b3 >> 4), doff));
    }
}

int main() {
    const int K = 4096, NR = 256, MW = 4096, nb = 12;
    std::mt19937 rng(9);
    std::normal_distribution<float> dn(0.f, 0.05f);
    std::vector<__half> hX((size_t)nb*NR*K);
    for (auto& v : hX) v = __float2half(dn(rng));
    std::vector<EXP4Row> hW((size_t)nb*MW);
    std::uniform_int_distribution<int> br(0, 255);
    for (auto& r : hW) {
        for (int i = 0; i < 2048; ++i) r.qs[i] = (uint8_t)br(rng);
        for (int i = 0; i < 64; ++i) r.scales[i] = (uint8_t)br(rng);
        for (int i = 0; i < 16; ++i) r.d[i] = __float2half(0.0005f + 0.0001f * i);
    }
    __half *dX, *dW16; EXP4Row* dWQ; float *dC1, *dC2;
    musaMalloc(&dX, (size_t)nb*NR*K*2); musaMemcpy(dX, hX.data(), (size_t)nb*NR*K*2, musaMemcpyHostToDevice);
    musaMalloc(&dWQ, (size_t)nb*MW*sizeof(EXP4Row)); musaMemcpy(dWQ, hW.data(), (size_t)nb*MW*sizeof(EXP4Row), musaMemcpyHostToDevice);
    musaMalloc(&dW16, (size_t)nb*MW*K*2);
    deq_full<<<nb*MW, 256>>>(dWQ, dW16, nb*MW);
    musaDeviceSynchronize();
    musaError_t e = musaGetLastError();
    if (e != musaSuccess) { printf("deq err %s\n", musaGetErrorString(e)); return 1; }
    musaMalloc(&dC1, (size_t)nb*MW*NR*4); musaMalloc(&dC2, (size_t)nb*MW*NR*4);
    dim3 grid(MW/BM, (NR+BN-1)/BN, nb);
    gemm4<false><<<grid, NT>>>(dX, dW16, nullptr, dC1, NR, K);
    gemm4<true ><<<grid, NT>>>(dX, nullptr, dWQ, dC2, NR, K);
    musaDeviceSynchronize();
    e = musaGetLastError();
    if (e != musaSuccess) { printf("gemm err %s\n", musaGetErrorString(e)); return 1; }
    std::vector<float> a((size_t)nb*MW*NR), b((size_t)nb*MW*NR);
    musaMemcpy(a.data(), dC1, (size_t)nb*MW*NR*4, musaMemcpyDeviceToHost);
    musaMemcpy(b.data(), dC2, (size_t)nb*MW*NR*4, musaMemcpyDeviceToHost);
    double worst = 0, ref = 0;
    for (size_t i = 0; i < a.size(); i += 7) { worst = std::fmax(worst, std::fabs(a[i]-b[i])); ref = std::fmax(ref, std::fabs(a[i])); }
    printf("=== MMA.32x32x16 fused vs f16-path: max|diff| = %.6f (|ref|%.3f) ===\n", worst, ref);
    auto bench = [&](const char* nm, auto fn, double gflop) {
        for (int i = 0; i < 3; ++i) fn();
        musaDeviceSynchronize();
        musaEvent_t t0,t1; musaEventCreate(&t0); musaEventCreate(&t1);
        musaEventRecord(t0); for (int i = 0; i < 10; ++i) fn(); musaEventRecord(t1);
        musaEventSynchronize(t1);
        float ms = 0; musaEventElapsedTime(&ms, t0, t1); ms /= 10.f;
        if (gflop > 0) printf("  %-30s %8.3f ms   %6.1f TFLOPS\n", nm, ms, gflop/ms);
        else            printf("  %-30s %8.3f ms\n", nm, ms);
        musaEventDestroy(t0); musaEventDestroy(t1);
    };
    const double gf = 2.0*nb*(double)MW*NR*K/1e9;
    printf("=== timing (%d experts, %.1f GFLOP) ===\n", nb, gf);
    bench("dequant -> FP16 (ref)", [&]{ deq_full<<<nb*MW, 256>>>(dWQ, dW16, nb*MW); }, 0.0);
    bench("GEMM f16, mma32", [&]{ gemm4<false><<<grid, NT>>>(dX, dW16, nullptr, dC1, NR, K); }, gf);
    bench("GEMM fused, mma32", [&]{ gemm4<true ><<<grid, NT>>>(dX, nullptr, dWQ, dC2, NR, K); }, gf);
    return 0;
}
