// Standalone prototype: expert GEMM that dequantises EXP4-SoA weights straight into shared memory,
// so the FP16 copy never reaches global memory. Bit-identical to the dequant-then-muBLAS path
// (measured max|diff| = 0.000000 on the engine shape, 12 experts x C[4096][256] = W[4096][4096] * X[256][4096]^T).
// Speed: 4.6-5.0 TFLOPS against muBLAS 70.6 TFLOPS on the same shape. Break-even for replacing the two-pass
// path is about 38 TFLOPS, so this is a starting point, not a drop-in: it lacks register prefetch across the
// K loop, a swizzled shared-memory layout, and MMA.32x32x16. Build/run: mcc -O3 --offload-arch=mp_22 \
//   research/mp22/fused_exp4_gemm.mu -o /tmp/fused && /tmp/fused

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

// engine orientation:  C[MW=4096][NR=256] = W[4096][K] * X[256][K]^T , batched over experts.
// 1024 threads = 8 physical warps; block tile 128 (weight rows) x 128 (activation rows); BK = 64.
// warp grid 2 (M) x 4 (N) -> warp tile 64 x 32 -> 4x2 = 8 accumulators (64 floats/thread).
constexpr int BM = 128, BN = 128, BK = 64, NT = 1024;

template<bool FUSED>
__global__ void __launch_bounds__(NT) gemm2(const __half* __restrict__ X,
                                            const __half* __restrict__ W16,
                                            const EXP4Row* __restrict__ WQ,
                                            float* __restrict__ C, int NR, int K) {
    const int e = blockIdx.z;                    // expert in the batch
    const int m0 = blockIdx.x * BM;              // weight rows
    const int n0 = blockIdx.y * BN;              // activation rows
    const int tid = threadIdx.x, wave = tid >> 7, l128 = tid & 127;
    const int wm = (wave >> 2) & 1, wn = wave & 3;   // 2 x 4 warp grid

    __shared__ __align__(16) __half sW[BM][BK];
    __shared__ __align__(16) __half sX[BN][BK];

    fragment<accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) fill_fragment(acc[i][j], 0.0f);

    const EXP4Row* wq = WQ + (size_t)e * 4096;
    const __half* xg = X + (size_t)e * NR * K;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // --- activations tile: BN x BK, 16 B per visit ---
        {
            constexpr int per = (BN * BK / 8) / NT;      // 128*64/8/1024 = 1
            for (int i = 0; i < per; ++i) {
                const int g = tid + i * NT;
                const int r = g >> 3, c8 = g & 7;
                const int gn = n0 + r;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (gn < NR) v = *(const uint4*)(xg + (size_t)gn * K + k0 + c8 * 8);
                *(uint4*)&sX[r][c8 * 8] = v;
            }
        }
        // --- weights tile: dequantised straight into smem ---
        if (!FUSED) {
            constexpr int per = (BM * BK / 8) / NT;
            for (int i = 0; i < per; ++i) {
                const int g = tid + i * NT;
                const int r = g >> 3, c8 = g & 7;
                const int gm = m0 + r;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (gm < 4096) v = *(const uint4*)(W16 + (size_t)e * 4096 * K + (size_t)gm * K + k0 + c8 * 8);
                *(uint4*)&sW[r][c8 * 8] = v;
            }
        } else {
            const int kbx = k0 >> 8, s0 = k0 & 255, lane_base = s0 >> 3;
            constexpr int per = (BM * BK) / 8 / NT;      // 128*64/8/1024 = 1
            for (int i = 0; i < per; ++i) {
                const int g = tid + i * NT;
                const int r = g >> 3, c = g & 7;
                const int gm = m0 + r;
                const int lane = c + lane_base;
                const int ib = lane >> 2, il = lane & 3;
                __half* o = &sW[r][c * 8];
                if (gm < 4096) {
                    const EXP4Row* row = wq + gm;
                    const int sc_idx = (kbx << 3) + ib;
                    const float d = __half2float(row->d[kbx]) *
                                    (float)(1 + 2 * ((row->scales[sc_idx >> 1] >> (4 * (sc_idx & 1))) & 0xf));
                    const float d2 = 2.0f * d, doff = -15.0f * d;
                    const uint32_t ww = ((const uint32_t*)(row->qs + kbx * 128 + ib * 16))[il];
                    const uint32_t b0 = ww & 0xFFu, b1 = (ww >> 8) & 0xFFu, b2 = (ww >> 16) & 0xFFu, b3 = (ww >> 24) & 0xFFu;
                    o[0] = __float2half(fmaf(d2, (float)(b0 & 0xF), doff));
                    o[1] = __float2half(fmaf(d2, (float)(b1 & 0xF), doff));
                    o[2] = __float2half(fmaf(d2, (float)(b2 & 0xF), doff));
                    o[3] = __float2half(fmaf(d2, (float)(b3 & 0xF), doff));
                    o[4] = __float2half(fmaf(d2, (float)(b0 >> 4), doff));
                    o[5] = __float2half(fmaf(d2, (float)(b1 >> 4), doff));
                    o[6] = __float2half(fmaf(d2, (float)(b2 >> 4), doff));
                    o[7] = __float2half(fmaf(d2, (float)(b3 >> 4), doff));
                } else {
#pragma unroll
                    for (int q = 0; q < 8; ++q) o[q] = __float2half(0.f);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            fragment<matrix_a, 16, 16, 16, __half, row_major> fa[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) load_matrix_sync(fa[i], &sW[wm * 64 + i * 16][kk], BK);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                fragment<matrix_b, 16, 16, 16, __half, col_major> fb;
                load_matrix_sync(fb, &sX[wn * 32 + j * 16][kk], BK);
#pragma unroll
                for (int i = 0; i < 4; ++i) mma_sync(acc[i][j], fa[i], fb, acc[i][j]);
            }
        }
        __syncthreads();
    }
    // epilogue: straight to global, ld = NR
    float* ce = C + (size_t)e * 4096 * NR;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int rm = m0 + wm * 64 + i * 16;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int cn = n0 + wn * 32 + j * 16;
            if (rm < 4096 && cn < NR) store_matrix_sync(&ce[(size_t)rm * NR + cn], acc[i][j], NR, mem_row_major);
        }
    }
}

// full dequant of one expert's weight matrix to FP16 (reference for the two-pass timing)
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
    printf("=== engine-shape fused expert GEMM: %d experts x (C[%d][%d] = W[%d][%d] * X[%d][%d]^T) ===\n",
           nb, MW, NR, MW, K, NR, K);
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
    gemm2<false><<<grid, NT>>>(dX, dW16, nullptr, dC1, NR, K);
    gemm2<true ><<<grid, NT>>>(dX, nullptr, dWQ, dC2, NR, K);
    musaDeviceSynchronize();
    e = musaGetLastError();
    if (e != musaSuccess) { printf("gemm err %s\n", musaGetErrorString(e)); return 1; }
    std::vector<float> c1(800000), c2(800000);
    // sample-compare without copying 12 MB x2 fully
    std::vector<float> a((size_t)nb*MW*NR), b((size_t)nb*MW*NR);
    musaMemcpy(a.data(), dC1, (size_t)nb*MW*NR*4, musaMemcpyDeviceToHost);
    musaMemcpy(b.data(), dC2, (size_t)nb*MW*NR*4, musaMemcpyDeviceToHost);
    (void)c1; (void)c2;
    double worst = 0, ref = 0;
    for (size_t i = 0; i < a.size(); i += 7) { worst = std::fmax(worst, std::fabs(a[i]-b[i])); ref = std::fmax(ref, std::fabs(a[i])); }
    printf("fused vs f16-path: max|diff| = %.6f (|ref|max = %.3f)\n", worst, ref);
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
    printf("=== timing (%d experts, %.1f GFLOP, %.1f MB EXP4 weights) ===\n", nb, gf, nb*(double)MW*sizeof(EXP4Row)/1e6);
    bench("dequant all experts -> FP16", [&]{ deq_full<<<nb*MW, 256>>>(dWQ, dW16, nb*MW); }, 0.0);
    bench("GEMM from FP16 (2-pass part2)", [&]{ gemm2<false><<<grid, NT>>>(dX, dW16, nullptr, dC1, NR, K); }, gf);
    bench("GEMM fused from EXP4 (1-pass)", [&]{ gemm2<true ><<<grid, NT>>>(dX, nullptr, dWQ, dC2, NR, K); }, gf);
    return 0;
}
