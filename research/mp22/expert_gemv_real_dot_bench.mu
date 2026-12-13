// The real Q5_K expert dot in isolation, on the engine's shape: 1280 gate+up rows of an expert, a Q5_K row of
// 1760 bytes, one sub-warp a row, ten blocks a row - the same loop native_gu_half_kernel runs - so that the
// unpack can be worked on with the traffic held constant (the pattern alone reaches 630 GB/s, measured in
// expert_gemv_pattern_bench.mu, while the engine gets 88 for this pass).
//   mcc -O3 -std=c++17 --cuda-gpu-arch=mp_22 -I /usr/local/musa/include -I third_party/ggml -x musa \
//       expert_gemv_real_dot_bench.mu -L/usr/local/musa/lib -lmusart -o /tmp/ex2 && /tmp/ex2
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include <musa_runtime.h>
#include <cstdio>

#define ggml_cuda_dp4a(a, b, c) __dp4a((a), (b), (c))

static const int NROWS = 1280, ROWB = 1760, NEXP = 480, KB = 10;


// (5) ONE weight read for TWO entries: the engine's kernel calls the whole dot per entry, re-reading and
// re-unpacking the same weight bytes; here the fragment is loaded once per (kbx, iqs) and applied to both.
template <int NC>
__device__ __forceinline__ void row_dot_nc(const block_q5_K* __restrict__ row, const block_q8_1* const* __restrict__ xs,
                                           int nb, int lane, float* out) {
    float s[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = lane; k < nb * 16; k += 32) {
        const int kbx = k / 16, iqs = k % 16;
        const block_q5_K* bq5_K = row + kbx;
        int vl[2], vh[2];
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        vl[0] = ql[0];
        vl[1] = ql[4];
        const int base16 = lane & 16;
        const int own = (lane & 8) ? 0 : ((const int*) bq5_K->qh)[lane & 7];
        const unsigned mask = __activemask();
        const int o = (iqs / 2) % 4;
        vh[0] = __shfl_sync(mask, own, base16 + o, 32) >> bq8_offset;
        vh[1] = __shfl_sync(mask, own, base16 + o + 4, 32) >> bq8_offset;
        const uint16_t* scales = (const uint16_t*) bq5_K->scales;
        const int j = bq8_offset / 2, jm = j & 1;
        const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | (((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi);
        const uint8_t* sc = (const uint8_t*) aux;
        const uint8_t* mm = sc + 2;
        const float2 dm5f = __half22float2(bq5_K->dm);
#pragma unroll
        for (int c = 0; c < NC; ++c) {          // the fragment above is shared; only the activation differs
            const block_q8_1* x = xs[c];
            int u[2 * QR5_K];
            float d8[QR5_K];
#pragma unroll
            for (int q = 0; q < QR5_K; ++q) {
                const block_q8_1* bq8i = x + kbx * (QK_K / 32) + bq8_offset + q;
                d8[q] = __low2float(bq8i->ds);
                const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
                u[2 * q + 0] = q8[0];
                u[2 * q + 1] = q8[4];
            }
            float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
            for (int q = 0; q < QR5_K; ++q) {
                const int vl0i = (vl[0] >> (4 * q)) & 0x0F0F0F0F, vl1i = (vl[1] >> (4 * q)) & 0x0F0F0F0F;
                const int vh0i = ((vh[0] >> q) << 4) & 0x10101010, vh1i = ((vh[1] >> q) << 4) & 0x10101010;
                const int dot1 = ggml_cuda_dp4a(vl0i | vh0i, u[2 * q + 0], ggml_cuda_dp4a(vl1i | vh1i, u[2 * q + 1], 0));
                const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * q + 0], ggml_cuda_dp4a(0x01010101, u[2 * q + 1], 0));
                sumf_d += d8[q] * (dot1 * sc[q]);
                sumf_m += d8[q] * (dot2 * mm[q]);
            }
            s[c] += dm5f.x * sumf_d - dm5f.y * sumf_m;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) out[c] = s[c];
}

__global__ void __launch_bounds__(256) two_entries(const unsigned char* __restrict__ p, const block_q8_1* __restrict__ x,
                                                   float* out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.y, r = blockIdx.x * 8 + warp;
    if (r >= NROWS) return;
    const block_q5_K* row = (const block_q5_K*) (p + (size_t) e * NROWS * ROWB + (size_t) r * ROWB);
    const block_q8_1* xs[2] = {x, x + 2560 / 32 * (size_t) 1};
    float s[2];
    row_dot_nc<2>(row, xs, KB, lane, s);
    if (lane == 0 && s[0] == 1234567.0f) out[0] = s[0] + s[1];
}


__device__ __forceinline__ float row_dot_q5k(const block_q5_K* __restrict__ row, const block_q8_1* __restrict__ x,
                                            int nb, int lane) {
    float s = 0.0f;
    for (int k = lane; k < nb * 16; k += 32) {
        const int kbx = k / 16, iqs = k % 16;
        const block_q5_K* bq5_K = row + kbx;
        int vl[2], vh[2], u[2 * QR5_K];
        float d8[QR5_K];
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        vl[0] = ql[0];
        vl[1] = ql[4];
        {
            const int base16 = lane & 16;
            const int own = (lane & 8) ? 0 : ((const int*) bq5_K->qh)[lane & 7];
            const unsigned mask = __activemask();
            const int o = (iqs / 2) % 4;
            vh[0] = __shfl_sync(mask, own, base16 + o, 32) >> bq8_offset;
            vh[1] = __shfl_sync(mask, own, base16 + o + 4, 32) >> bq8_offset;
        }
        const uint16_t* scales = (const uint16_t*) bq5_K->scales;
        const int j = bq8_offset / 2, jm = j & 1;
        const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | (((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi);
        const uint8_t* sc = (const uint8_t*) aux;
        const uint8_t* m = sc + 2;
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = x + kbx * (QK_K / 32) + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F, vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
            const int vh0i = ((vh[0] >> i) << 4) & 0x10101010, vh1i = ((vh[1] >> i) << 4) & 0x10101010;
            const int dot1 = ggml_cuda_dp4a(vl0i | vh0i, u[2 * i + 0], ggml_cuda_dp4a(vl1i | vh1i, u[2 * i + 1], 0));
            const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 0], ggml_cuda_dp4a(0x01010101, u[2 * i + 1], 0));
            sumf_d += d8[i] * (dot1 * sc[i]);
            sumf_m += d8[i] * (dot2 * m[i]);
        }
        const float2 dm5f = __half22float2(bq5_K->dm);
        s += dm5f.x * sumf_d - dm5f.y * sumf_m;
    }
    return s;
}


// ---- variants, one change each, all on the same shape and the same bytes
// (1) the loads kept, the arithmetic replaced by a sum: says how much of the gap is the unpack and the dp4a
__device__ __forceinline__ float row_dot_loads_only(const block_q5_K* __restrict__ row, const block_q8_1* __restrict__ x,
                                                    int nb, int lane) {
    int s = 0;
    for (int k = lane; k < nb * 16; k += 32) {
        const int kbx = k / 16, iqs = k % 16;
        const block_q5_K* b = row + kbx;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = (const int*) (b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int own = (lane & 8) ? 0 : ((const int*) b->qh)[lane & 7];
        const int vh = __shfl_sync(__activemask(), own, (lane & 16) + (iqs / 2) % 4, 32) >> bq8_offset;
        int t = ql[0] ^ ql[4] ^ vh ^ ((const int*) b->scales)[bq8_offset & 3];
        const block_q8_1* q8i = x + kbx * (QK_K / 32) + bq8_offset;
        t ^= __low2float(q8i->ds) == 0.0f ? 0 : ((const int*) q8i->qs)[(iqs / 2) % 4];
        s += t;
    }
    return (float) s;
}
// (2) the real unpack with four independent accumulator chains instead of one
__device__ __forceinline__ float row_dot_4acc(const block_q5_K* __restrict__ row, const block_q8_1* __restrict__ x,
                                              int nb, int lane) {
    float s[2] = {0.0f, 0.0f};
    const int inc = nb / 2 * 16;
    for (int half = 0; half < 2; ++half)
        for (int k = half * inc + lane; k < (half + 1) * inc; k += 32)
            s[half] += row_dot_q5k(row, x, nb, k) * 0.0f;   // placeholder; the real variant is written below
    return s[0] + s[1];
}


__device__ __forceinline__ float row_dot_sumterm(const block_q5_K* __restrict__ row, const block_q8_1* __restrict__ x,
                                                 int nb, int lane) {
    float s = 0.0f;
    for (int k = lane; k < nb * 16; k += 32) {
        const int kbx = k / 16, iqs = k % 16;
        const block_q5_K* bq5_K = row + kbx;
        int vl[2], vh[2], u[2 * QR5_K];
        float d8[QR5_K], sum8[QR5_K];
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        vl[0] = ql[0];
        vl[1] = ql[4];
        {
            const int base16 = lane & 16;
            const int own = (lane & 8) ? 0 : ((const int*) bq5_K->qh)[lane & 7];
            const unsigned mask = __activemask();
            const int o = (iqs / 2) % 4;
            vh[0] = __shfl_sync(mask, own, base16 + o, 32) >> bq8_offset;
            vh[1] = __shfl_sync(mask, own, base16 + o + 4, 32) >> bq8_offset;
        }
        const uint16_t* scales = (const uint16_t*) bq5_K->scales;
        const int j = bq8_offset / 2, jm = j & 1;
        const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | (((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi);
        const uint8_t* sc = (const uint8_t*) aux;
        const uint8_t* m = sc + 2;
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = x + kbx * (QK_K / 32) + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            sum8[i] = __high2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F, vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
            const int vh0i = ((vh[0] >> i) << 4) & 0x10101010, vh1i = ((vh[1] >> i) << 4) & 0x10101010;
            const int dot1 = ggml_cuda_dp4a(vl0i | vh0i, u[2 * i + 0], ggml_cuda_dp4a(vl1i | vh1i, u[2 * i + 1], 0));
            sumf_d += d8[i] * (dot1 * sc[i]);
            sumf_m += d8[i] * (sum8[i] * m[i]);      // was a second dp4a over 0x01010101
        }
        const float2 dm5f = __half22float2(bq5_K->dm);
        s += dm5f.x * sumf_d - dm5f.y * sumf_m;
    }
    return s;
}


// (4) the same dot with independent accumulator chains: the per-lane k range is split in two (and four), so the
// next call's loads issue while the previous one's arithmetic is still in flight.  Summation order changes, which
// is why the engine version of this must be checked against the token stream.
template <int ILP>
__device__ __forceinline__ float row_dot_ilp(const block_q5_K* __restrict__ row, const block_q8_1* __restrict__ x,
                                             int nb, int lane) {
    float acc[ILP];
#pragma unroll
    for (int i = 0; i < ILP; ++i) acc[i] = 0.0f;
    const int total = nb * 16;
    for (int k0 = lane; k0 < total; k0 += 32 * ILP) {
#pragma unroll
        for (int i = 0; i < ILP; ++i) {
            const int k = k0 + 32 * i;
            if (k >= total) continue;
            const int kbx = k / 16, iqs = k % 16;
            const block_q5_K* bq5_K = row + kbx;
            int vl[2], vh[2], u[2 * QR5_K];
            float d8[QR5_K];
            const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
            const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
            vl[0] = ql[0];
            vl[1] = ql[4];
            const int base16 = lane & 16;
            const int own = (lane & 8) ? 0 : ((const int*) bq5_K->qh)[lane & 7];
            const unsigned mask = __activemask();
            const int o = (iqs / 2) % 4;
            vh[0] = __shfl_sync(mask, own, base16 + o, 32) >> bq8_offset;
            vh[1] = __shfl_sync(mask, own, base16 + o + 4, 32) >> bq8_offset;
            const uint16_t* scales = (const uint16_t*) bq5_K->scales;
            const int j = bq8_offset / 2, jm = j & 1;
            const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
            const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
            uint16_t aux[2];
            aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
            aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | (((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi);
            const uint8_t* sc = (const uint8_t*) aux;
            const uint8_t* m = sc + 2;
#pragma unroll
            for (int q = 0; q < QR5_K; ++q) {
                const block_q8_1* bq8i = x + kbx * (QK_K / 32) + bq8_offset + q;
                d8[q] = __low2float(bq8i->ds);
                const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
                u[2 * q + 0] = q8[0];
                u[2 * q + 1] = q8[4];
            }
            float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
            for (int q = 0; q < QR5_K; ++q) {
                const int vl0i = (vl[0] >> (4 * q)) & 0x0F0F0F0F, vl1i = (vl[1] >> (4 * q)) & 0x0F0F0F0F;
                const int vh0i = ((vh[0] >> q) << 4) & 0x10101010, vh1i = ((vh[1] >> q) << 4) & 0x10101010;
                const int dot1 = ggml_cuda_dp4a(vl0i | vh0i, u[2 * q + 0], ggml_cuda_dp4a(vl1i | vh1i, u[2 * q + 1], 0));
                const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * q + 0], ggml_cuda_dp4a(0x01010101, u[2 * q + 1], 0));
                sumf_d += d8[q] * (dot1 * sc[q]);
                sumf_m += d8[q] * (dot2 * m[q]);
            }
            const float2 dm5f = __half22float2(bq5_K->dm);
            acc[i] += dm5f.x * sumf_d - dm5f.y * sumf_m;
        }
    }
    float r = acc[0];
#pragma unroll
    for (int i = 1; i < ILP; ++i) r += acc[i];
    return r;
}

__global__ void __launch_bounds__(256) ilp2_kernel(const unsigned char* __restrict__ p, const block_q8_1* __restrict__ x,
                                                   float* out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.y, r = blockIdx.x * 8 + warp;
    if (r >= NROWS) return;
    const block_q5_K* row = (const block_q5_K*) (p + (size_t) e * NROWS * ROWB + (size_t) r * ROWB);
    float s = row_dot_ilp<2>(row, x, KB, lane);
    if (lane == 0 && s == 1234567.0f) out[0] = s;
}
__global__ void __launch_bounds__(256) ilp4_kernel(const unsigned char* __restrict__ p, const block_q8_1* __restrict__ x,
                                                   float* out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.y, r = blockIdx.x * 8 + warp;
    if (r >= NROWS) return;
    const block_q5_K* row = (const block_q5_K*) (p + (size_t) e * NROWS * ROWB + (size_t) r * ROWB);
    float s = row_dot_ilp<4>(row, x, KB, lane);
    if (lane == 0 && s == 1234567.0f) out[0] = s;
}


__global__ void __launch_bounds__(256) real_dot(const unsigned char* __restrict__ p, const block_q8_1* __restrict__ x,
                                                float* out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.y, r = blockIdx.x * 8 + warp;
    if (r >= NROWS) return;
    const block_q5_K* row = (const block_q5_K*) (p + (size_t) e * NROWS * ROWB + (size_t) r * ROWB);
    float s = row_dot_q5k(row, x, KB, lane);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0 && s == 1234567.0f) out[0] = s;
}

__global__ void __launch_bounds__(256) loads_only_kernel(const unsigned char* __restrict__ p,
                                                        const block_q8_1* __restrict__ x, float* out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.y, r = blockIdx.x * 8 + warp;
    if (r >= NROWS) return;
    const block_q5_K* row = (const block_q5_K*) (p + (size_t) e * NROWS * ROWB + (size_t) r * ROWB);
    float s = row_dot_loads_only(row, x, KB, lane);
    if (lane == 0 && s == 1234567.0f) out[0] = s;
}

__global__ void __launch_bounds__(256) sumterm_kernel(const unsigned char* __restrict__ p,
                                                      const block_q8_1* __restrict__ x, float* out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.y, r = blockIdx.x * 8 + warp;
    if (r >= NROWS) return;
    const block_q5_K* row = (const block_q5_K*) (p + (size_t) e * NROWS * ROWB + (size_t) r * ROWB);
    float s = row_dot_sumterm(row, x, KB, lane);
    if (lane == 0 && s == 1234567.0f) out[0] = s;
}

int main() {
    const size_t bytes = (size_t) NEXP * NROWS * ROWB;
    unsigned char* p = nullptr; block_q8_1* x = nullptr; float* out = nullptr;
    musaMalloc(&p, bytes); musaMemset(p, 0x5a, bytes);
    const size_t xbytes = (size_t) (2560 / 32) * sizeof(block_q8_1) * 8;
    musaMalloc((void**) &x, xbytes); musaMemset(x, 0x11, xbytes);
    musaMalloc(&out, 4);
    musaEvent_t a, b; musaEventCreate(&a); musaEventCreate(&b);
    const dim3 g(NROWS / 8, NEXP);
    auto bench = [&](const char* name, auto launch) {
        (void) musaDeviceSynchronize();
        for (int i = 0; i < 2; ++i) launch();
        (void) musaDeviceSynchronize();
        musaEventRecord(a, nullptr);
        const int it = 10;
        for (int i = 0; i < it; ++i) launch();
        musaEventRecord(b, nullptr); musaEventSynchronize(b);
        float ms = 0; musaEventElapsedTime(&ms, a, b);
        printf("%-16s %7.1f GB/s   (%.2f ms a pass over %.2f GB)\n", name,
               (double) bytes * it / (ms / 1e3) / 1e9, ms / it, (double) bytes / 1e9);
    };
    bench("real Q5_K dot", [&] { real_dot<<<g, 256>>>(p, x, out); });
    bench("loads only",    [&] { loads_only_kernel<<<g, 256>>>(p, x, out); });
    bench("sum term",      [&] { sumterm_kernel<<<g, 256>>>(p, x, out); });
    bench("ILP 2",         [&] { ilp2_kernel<<<g, 256>>>(p, x, out); });
    bench("ILP 4",         [&] { ilp4_kernel<<<g, 256>>>(p, x, out); });
    bench("2 entries",     [&] { two_entries<<<g, 256>>>(p, x, out); });
    musaFree(p); musaFree(x); musaFree(out);
    return 0;
}
