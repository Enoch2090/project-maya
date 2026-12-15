// src/kernels/cuda/verify_kernels.cu - see include/strata/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int S = 128;          // GDN state size
constexpr int RG = 4;
constexpr int RPG = S / RG;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

__global__ void __launch_bounds__(S) gdn_conv_l2_multi_kernel(const float* __restrict__ hist,
                                                              const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin) {
    __shared__ float part[S / 32];
    const int t = t_begin + blockIdx.y;
    const int c = blockIdx.x * S + threadIdx.x;
    // the window of token t: [hist0, hist1, hist2, x_0, ..., x_t], its last four entries
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;          // index into [hist(3) | x...]
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

__global__ void gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

// The conv (one channel a thread, a block a 128-channel slice) and the two alpha/beta projections (a warp a row
// of 2*h_v) are independent of each other and both feed the recurrence, so they share ONE launch: the first
// `conv_blocks` take the conv role, the rest take a/b, four rows a block.  Each role keeps its own index math
// and its own reductions, so the arithmetic is what the two kernels did.
__global__ void __launch_bounds__(S) gdn_conv_ab_multi_kernel(
    const float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
    float* __restrict__ h, const float* __restrict__ x, const uint16_t* __restrict__ wa,
    const uint16_t* __restrict__ wb, const float* __restrict__ dt, const float* __restrict__ ssm_a,
    float* __restrict__ gate, float* __restrict__ beta, int C, int qk_heads, float eps, int t_begin, int T,
    int h_v, int n, unsigned conv_blocks) {
    if (blockIdx.x < conv_blocks) {
        __shared__ float part[S / 32];
        const unsigned bx = blockIdx.x;
        const int t = t_begin + (int) (bx / (unsigned) (C / S));
        const int c = (int) (bx % (unsigned) (C / S)) * S + threadIdx.x;
        float win[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int src = t + j;
            win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
        }
        const float v0 = win[0], v1 = win[1], v2 = win[2], xv = qkv[(size_t) t * C + c];
        const float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + xv * w[c * 4 + 3];
        float y = sum / (1.0f + __expf(-sum));
        if ((int) (bx % (unsigned) (C / S)) < qk_heads) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            y *= rsqrtf(ss + eps);
        }
        h[(size_t) t * C + c] = y;
        return;
    }
    const int row = (int) ((blockIdx.x - conv_blocks) * (S / 32) + (threadIdx.x >> 5)), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[kVerifyMaxT];
#pragma unroll
    for (int t = 0; t < kVerifyMaxT; ++t) acc[t] = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
#pragma unroll
        for (int t = 0; t < kVerifyMaxT; ++t) {
            if (t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = *reinterpret_cast<const float4*>(xt + j * 8);
            const float4 xb = *reinterpret_cast<const float4*>(xt + j * 8 + 4);
            float a = acc[t];
            a = fmaf(__uint_as_float(wv.x << 16), xa.x, a); a = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, a);
            a = fmaf(__uint_as_float(wv.y << 16), xa.z, a); a = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, a);
            a = fmaf(__uint_as_float(wv.z << 16), xb.x, a); a = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, a);
            a = fmaf(__uint_as_float(wv.w << 16), xb.z, a); a = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < kVerifyMaxT; ++t) {
        if (t >= T) break;
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

__global__ void __launch_bounds__(256) gdn_ab_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                           const uint16_t* __restrict__ wb,
                                                           const float* __restrict__ dt,
                                                           const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                           float* __restrict__ beta, int n, int h_v, int T) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[kVerifyMaxT];
#pragma unroll
    for (int t = 0; t < kVerifyMaxT; ++t) acc[t] = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
#pragma unroll
        for (int t = 0; t < kVerifyMaxT; ++t) {
            if (t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = *reinterpret_cast<const float4*>(xt + j * 8);
            const float4 xb = *reinterpret_cast<const float4*>(xt + j * 8 + 4);
            float a = acc[t];
            a = fmaf(__uint_as_float(wv.x << 16), xa.x, a); a = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, a);
            a = fmaf(__uint_as_float(wv.y << 16), xa.z, a); a = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, a);
            a = fmaf(__uint_as_float(wv.z << 16), xb.x, a); a = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, a);
            a = fmaf(__uint_as_float(wv.w << 16), xb.z, a); a = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < kVerifyMaxT; ++t) {
        if (t >= T) break;
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

template <int RGv>
__global__ void __launch_bounds__(S * RGv) gdn_step_norm_multi_kernel(float* __restrict__ state,
                                                                     const float* __restrict__ hbuf, int C,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ z,
                                                                     const float* __restrict__ gamma, float eps,
                                                                     float* __restrict__ y, int h_k, int h_v, int T,
                                                                     const int32_t* __restrict__ n_keep, int t_out_begin,
                                                                     char* __restrict__ xq) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RGv][S];
    __shared__ float wsum[S * RGv / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * S + col;
    const int qh = head % h_k;
    const int qk = S * h_k;             // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
    const int value_dim = S * h_v;
    const int n = n_keep ? *n_keep : T;
    constexpr int RPGv = S / RGv;
    float s[RPGv];
    float* base = state + ((size_t) (rg * RPGv) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPGv; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();                // the previous token is done with sk/sq/red/wsum
        if (tid < S) { sk[tid] = ht[qk + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPGv; ++r) kv = fmaf(s[r], sk[rg * RPGv + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        float kv_col = 0;
        for (int q = 0; q < RGv; ++q) kv_col += red[q][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPGv; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPGv + r] * delta);
            o = fmaf(s[r], sq[rg * RPGv + r], o);
        }
        __syncthreads();
        red[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            for (int q = 0; q < RGv; ++q) oc += red[q][col];
            oc *= rsqrtf((float) S);
            sq_part = oc * oc;
        }
        if (t < t_out_begin) continue;   // a replayed token: its state update is needed, its output is not
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            float ss = 0;
            for (int q = 0; q < S * RGv / 32; ++q) ss += wsum[q];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
            const long long yidx = (long long) t * value_dim + head * S + col;
            y[yidx] = yv;
            if (xq != nullptr) {
                // the out-projection's input, quantised here: a warp's 32 lanes hold exactly one q8_1 block
                // (S is a multiple of 32 and the blocks run contiguously over value_dim)
                float amax = fabsf(yv), sum = yv;
#pragma unroll
                for (int o3 = 16; o3 > 0; o3 >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o3));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o3);
                }
                const float dq = fminf(amax / 127.0f, 65504.0f);
                const int8_t q = amax == 0.0f ? 0 : fmaxf(-127.0f, fminf(127.0f, roundf(yv / dq)));
                char* blk = xq + (yidx / 32) * 36;      // half2 ds + 32 int8
                blk[4 + (yidx % 32)] = q;
                if (yidx % 32 == 0) *((__half2*) blk) = make_half2(dq, fmaxf(-65504.0f, fminf(65504.0f, sum)));
            }
        }
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPGv; ++r) base[r * row_stride] = s[r];
    }
}

__global__ void embedding_gather_dev_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                            const float* __restrict__ offsets, const int32_t* __restrict__ tokens,
                                            int64_t n, int code_bits, int code_bias, int group_elems,
                                            unsigned long long row_codes, unsigned long long row_groups,
                                            float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long token = (unsigned long long) tokens[t];
    const uint8_t* c = codes + token * row_codes;
    const float* sc = scales + token * row_groups;
    const float* of = offsets ? offsets + token * row_groups : nullptr;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (c[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), sc[group]);
    out[(size_t) t * n + i] = __fadd_rn(product, of ? of[group] : 0.0f);
}

__global__ void broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = x[(size_t) t * n + i % n];
}

__global__ void copy_indexed_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t stride,
                                    const int32_t* __restrict__ index, int64_t n) {
    const int idx = *index;
    if (idx < 0) return;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[(size_t) idx * stride + i];
}

__global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                   uint4* __restrict__ dst, long long per) {
    const long long total = (long long) *n * per;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        dst[i] = ((const uint4*) src[k])[off];
    }
}

__global__ void rebase_ptrs_kernel(unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes) {
    const int k = threadIdx.x;
    if (k < *n) ptr[k] = base + (unsigned long long) k * (unsigned long long) bytes;
}

__global__ void add_streams_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ e,
                                             float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = h[(size_t) t * n * hc + i] + e[(size_t) t * n + i % n];
}

__global__ void ident_hits_kernel(const int32_t* __restrict__ ids, int n, int32_t* __restrict__ slot,
                                  int32_t* __restrict__ dst, int32_t* __restrict__ count) {
    const int i = threadIdx.x;
    if (i < n) { slot[i] = ids[i]; dst[i] = i; }
    if (i == 0) *count = n;
}

// E = the widest element the row size divides into (16, 4 or 1 bytes): a Q6_K head row of 2560 values is 2100 bytes
template<typename E>
__global__ void gather_rows_kernel(const E* __restrict__ src, long long row_e, const int32_t* __restrict__ ids,
                                   long long n, E* __restrict__ dst) {
    const long long total = n * row_e;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / row_e, o = i - r * row_e;
        dst[i] = src[(long long) ids[r] * row_e + o];
    }
}

__global__ void map_ids_kernel(int32_t* ids, const int32_t* __restrict__ table, int n) {
    const int i = threadIdx.x;
    if (i < n) ids[i] = table[ids[i]];
}

__global__ void row_top_prob_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                    float* __restrict__ probs) {
    __shared__ float part[32];
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    const float m = l[ids[t]];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tot += part[w];
        probs[t] = 1.0f / tot;
    }
}

__global__ void mtp_select_kernel(const float* __restrict__ R_src, int64_t stride, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                  int32_t* __restrict__ tok_dst, int32_t* out, int j, const float* probs, float* out_p) {
    const int row = *row_dev;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += (int64_t) gridDim.x * blockDim.x)
        R_dst[i] = R_src[(size_t) row * stride + i];
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t tok = ids[row];
        *tok_dst = tok;
        if (out != nullptr) ((volatile int32_t*) out)[j] = tok;
        if (probs != nullptr && out_p != nullptr) ((volatile float*) out_p)[j] = probs[row];
    }
}

__global__ void dense_steps_kernel(const int32_t* __restrict__ cells, int n, int32_t* __restrict__ steps) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int c = cells[i];
    steps[i * 4 + 0] = c;
    steps[i * 4 + 1] = c + 1;
    steps[i * 4 + 2] = (c + 1) / 4;
    steps[i * 4 + 3] = c + 1;
}

}  // namespace

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { std::fprintf(stderr, "fetch_blobs: blob size must be a multiple of 16\n"); std::exit(1); }
    fetch_blobs_kernel<<<48 * 8, 256, 0, (cudaStream_t) stream>>>(src, n, (uint4*) dst, (long long) (blob_bytes / 16));
    check("fetch_blobs");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, (unsigned long long) base, (long long) blob_bytes);
    check("rebase_ptrs");
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    add_streams_broadcast_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                                   (cudaStream_t) stream>>>(h, e, R, n_embd, hc);
    check("add_streams_broadcast");
}

void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    if (n < 1 || n > 1024) { std::fprintf(stderr, "ident_hits: n out of range\n"); std::exit(1); }
    ident_hits_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(ids, n, slot, dst, count);
    check("ident_hits");
}

void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
    mtp_select_kernel<<<16, 256, 0, (cudaStream_t) stream>>>(R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j,
                                                             probs, out_p);
    check("mtp_select");
}

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    if (row_bytes % 16 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint4*) src, row_bytes / 16, ids, n, (uint4*) dst);
    else if (row_bytes % 4 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint32_t*) src, row_bytes / 4, ids, n, (uint32_t*) dst);
    else
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>(src, row_bytes, ids, n, dst);
    check("gather_rows");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    map_ids_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(ids, table, n);
    check("map_ids");
}

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    row_top_prob_kernel<<<n_rows, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, ids, probs);
    check("row_top_prob");
}

namespace {
__global__ void window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = n_kv > window ? n_kv - window : 0;
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    window_ids_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride);
    check("window_ids");
}

void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream) {
    dense_steps_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(cells, n, steps);
    check("dense_steps");
}

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_conv_l2_multi: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_multi_kernel<<<dim3((unsigned) (channels / S), (unsigned) n_tok), S, 0, (cudaStream_t) stream>>>(
        history, qkv, conv_w, h, channels, qk_heads, eps, t_begin);
    check("gdn_conv_l2_multi");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

// ---------------------------------------------------------------------------------------------------------------
// THE GDN MIXER IN ONE LAUNCH: conv, the alpha/beta projections, the recurrence, the output norm and the
// out-projection's q8_1.  The token indexing is the three kernels' exactly: the conv and alpha/beta cover this
// group's rows [t_begin, T_end) and write them through to the global history/gate/beta buffers, and the
// recurrence runs from the untouched state over the GLOBAL tokens [0, T_end) - reading the earlier groups' rows
// from those global buffers - emitting outputs only from t_out_begin.  Summation orders are unchanged on purpose
// (the conv's four-warp part[0..3] group reduction, alpha/beta as one warp a row stepping 32) because the check
// this has to pass is a token-identical decode stream.
// PAR: the conv and alpha/beta run token-parallel inside the block (RGv groups of 128 threads, two rounds for
// RGv=4, double-buffered partials: one barrier a round; the 16 warps compute 8 tokens x {alpha,beta} one warp
// each) instead of 3*T*2 barriers and 7 of 8 warps idle.  Same per-token arithmetic and warp reductions, so
// bitwise the serial form; mixer_bench (T=8, h_v=48): engine 260.9 us -> 190.8 us, all outputs 0 diff.
// RGv=4 is bitwise the historical kernel; RGv=8 (MAYA_MIX_RG8=1, opt-in) halves the per-thread row chain and
// doubles the block to 1024 threads, changing kv_col's grouping (not bitwise).
template <int RGv, bool PAR>
__global__ void __launch_bounds__(S * RGv) gdn_mixer_fused_kernel(
    float* __restrict__ state, const float* __restrict__ history, const float* __restrict__ qkv,
    const float* __restrict__ conv_w, const float* __restrict__ x, const uint16_t* __restrict__ wa,
    const uint16_t* __restrict__ wb, const float* __restrict__ dt, const float* __restrict__ ssm_a,
    const float* __restrict__ z, const float* __restrict__ gamma, float* __restrict__ hbuf, float* __restrict__ gate,
    float* __restrict__ beta, float eps, int C, float* __restrict__ y, int h_k, int h_v, int T_end, int t_begin,
    int t_out_begin, char* __restrict__ xq, int n_embed) {
    __shared__ float partq[2][RGv][4], partk[2][RGv][4];
    __shared__ float part4[4];
    __shared__ float sk[kVerifyMaxT][S], sq[kVerifyMaxT][S], sv[kVerifyMaxT][S];
    __shared__ float red[RGv][S], red2[RGv][S];
    __shared__ float wsum[S * RGv / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * S + col, lane = tid & 31, warp = tid >> 5;
    const int qh = head % h_k, qk = S * h_k;
    const int T = T_end - t_begin;
    const int cq = qh * S + col, ck = qk + qh * S + col, cv = 2 * qk + head * S + col;
    if constexpr (PAR) {
        const int cwarp = col >> 5;
        constexpr int ROUNDS = (kVerifyMaxT + RGv - 1) / RGv;
        for (int round = 0; round < ROUNDS; ++round) {
            const int i = rg + round * RGv;
            const bool act = i < T;
            float yq = 0.0f, yk = 0.0f, yv = 0.0f, pq = 0.0f, pk = 0.0f;
            if (act) {
                const int gt = t_begin + i;
                auto conv = [&](int c) -> float {
                    float win[3];
#pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        const int src = gt + j;
                        win[j] = src < 3 ? history[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
                    }
                    const float v0 = win[0], v1 = win[1], v2 = win[2], xv = qkv[(size_t) gt * C + c];
                    const float sum = v0 * conv_w[c * 4] + v1 * conv_w[c * 4 + 1] + v2 * conv_w[c * 4 + 2] + xv * conv_w[c * 4 + 3];
                    return sum / (1.0f + __expf(-sum));
                };
                yq = conv(cq); yk = conv(ck); yv = conv(cv);
                pq = yq * yq; pk = yk * yk;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    pq += __shfl_xor_sync(0xffffffffu, pq, o);
                    pk += __shfl_xor_sync(0xffffffffu, pk, o);
                }
                if (lane == 0) { partq[round][rg][cwarp] = pq; partk[round][rg][cwarp] = pk; }
            }
            __syncthreads();
            if (act) {
                yq *= rsqrtf(partq[round][rg][0] + partq[round][rg][1] + partq[round][rg][2] + partq[round][rg][3] + eps);
                yk *= rsqrtf(partk[round][rg][0] + partk[round][rg][1] + partk[round][rg][2] + partk[round][rg][3] + eps);
                const int gt = t_begin + i;
                hbuf[(size_t) gt * C + cq] = yq;
                hbuf[(size_t) gt * C + ck] = yk;
                hbuf[(size_t) gt * C + cv] = yv;
            }
        }
        if (warp < 2 * T) {
            const int t = warp >> 1, is_beta = warp & 1;
            const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) head * n_embed);
            float a = 0.0f;
            const float* xt = x + (size_t) (t_begin + t) * n_embed;
            for (int j = lane; j < n_embed / 8; j += 32) {
                const uint4 wv = __ldg(w4 + j);
                const float4 xa = *reinterpret_cast<const float4*>(xt + j * 8);
                const float4 xb = *reinterpret_cast<const float4*>(xt + j * 8 + 4);
                a = fmaf(__uint_as_float(wv.x << 16), xa.x, a); a = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, a);
                a = fmaf(__uint_as_float(wv.y << 16), xa.z, a); a = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, a);
                a = fmaf(__uint_as_float(wv.z << 16), xb.x, a); a = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, a);
                a = fmaf(__uint_as_float(wv.w << 16), xb.z, a); a = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, a);
            }
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) {
                if (is_beta) beta[(size_t) (t_begin + t) * h_v + head] = 1.0f / (1.0f + __expf(-a));
                else {
                    const float v = a + dt[head];
                    const float sp = v > 20.0f ? v : log1pf(__expf(v));
                    gate[(size_t) (t_begin + t) * h_v + head] = sp * ssm_a[head];
                }
            }
        }
    } else {
        for (int which = 0; which < 3; ++which) {
            const int c = which == 0 ? cq : (which == 1 ? ck : cv);
            for (int i = 0; i < T; ++i) {
                const int gt = t_begin + i;
                float yv = 0.0f, partial = 0.0f;
                if (tid < S) {
                    float win[3];
#pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        const int src = gt + j;
                        win[j] = src < 3 ? history[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
                    }
                    const float v0 = win[0], v1 = win[1], v2 = win[2], xv = qkv[(size_t) gt * C + c];
                    const float sum = v0 * conv_w[c * 4] + v1 * conv_w[c * 4 + 1] + v2 * conv_w[c * 4 + 2] + xv * conv_w[c * 4 + 3];
                    yv = sum / (1.0f + __expf(-sum));
                    if (which < 2) {
                        partial = yv * yv;
                        for (int o = 16; o > 0; o >>= 1) partial += __shfl_xor_sync(0xffffffffu, partial, o);
                    }
                }
                if (tid < S && which < 2 && (tid & 31) == 0) part4[tid >> 5] = partial;
                __syncthreads();
                if (tid < S) {
                    if (which < 2) yv *= rsqrtf(part4[0] + part4[1] + part4[2] + part4[3] + eps);
                    hbuf[(size_t) gt * C + c] = yv;
                }
                __syncthreads();
            }
        }
        if (warp < 2) {
            const bool is_beta = warp == 1;
            const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) head * n_embed);
            float acc[kVerifyMaxT];
#pragma unroll
            for (int t = 0; t < kVerifyMaxT; ++t) acc[t] = 0.0f;
            for (int j = lane; j < n_embed / 8; j += 32) {
                const uint4 wv = __ldg(w4 + j);
#pragma unroll
                for (int t = 0; t < kVerifyMaxT; ++t) {
                    if (t >= T) break;
                    const float* xt = x + (size_t) (t_begin + t) * n_embed;
                    const float4 xa = *reinterpret_cast<const float4*>(xt + j * 8);
                    const float4 xb = *reinterpret_cast<const float4*>(xt + j * 8 + 4);
                    float a = acc[t];
                    a = fmaf(__uint_as_float(wv.x << 16), xa.x, a); a = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, a);
                    a = fmaf(__uint_as_float(wv.y << 16), xa.z, a); a = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, a);
                    a = fmaf(__uint_as_float(wv.z << 16), xb.x, a); a = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, a);
                    a = fmaf(__uint_as_float(wv.w << 16), xb.z, a); a = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, a);
                    acc[t] = a;
                }
            }
#pragma unroll
            for (int t = 0; t < kVerifyMaxT; ++t) {
                if (t >= T) break;
                float a = acc[t];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane != 0) continue;
                if (is_beta) beta[(size_t) (t_begin + t) * h_v + head] = 1.0f / (1.0f + __expf(-a));
                else {
                    const float v = a + dt[head];
                    const float sp = v > 20.0f ? v : log1pf(__expf(v));
                    gate[(size_t) (t_begin + t) * h_v + head] = sp * ssm_a[head];
                }
            }
        }
    }
    __syncthreads();
    for (int t = 0; t < T_end; ++t) {
        if (tid < S) {
            sq[t][tid] = hbuf[(size_t) t * C + qh * S + tid];
            sk[t][tid] = hbuf[(size_t) t * C + qk + qh * S + tid];
            sv[t][tid] = hbuf[(size_t) t * C + 2 * qk + head * S + tid];
        }
    }
    __syncthreads();
    const int value_dim = S * h_v;
    constexpr int RPGv = S / RGv;
    float s[RPGv];
    float* base = state + ((size_t) (rg * RPGv) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPGv; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T_end; ++t) {
        const float g = __expf(gate[(size_t) t * h_v + head]);
        const float bt = beta[(size_t) t * h_v + head];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPGv; ++r) kv = fmaf(s[r], sk[t][rg * RPGv + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        float kv_col = 0;
        for (int q = 0; q < RGv; ++q) kv_col += red[q][col];
        const float vv = sv[t][col];
        const float delta = (vv - g * kv_col) * bt;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPGv; ++r) {
            s[r] = fmaf(g, s[r], sk[t][rg * RPGv + r] * delta);
            o = fmaf(s[r], sq[t][rg * RPGv + r], o);
        }
        if (t < t_out_begin) { __syncthreads(); continue; }
        red2[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            for (int q = 0; q < RGv; ++q) oc += red2[q][col];
            oc *= rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            float ss = 0;
            for (int q = 0; q < S * RGv / 32; ++q) ss += wsum[q];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
            const long long yidx = (long long) t * value_dim + head * S + col;
            y[yidx] = yv;
            if (xq != nullptr) {
                float amax = fabsf(yv), sum = yv;
#pragma unroll
                for (int o3 = 16; o3 > 0; o3 >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o3));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o3);
                }
                const float dq = fminf(amax / 127.0f, 65504.0f);
                const int8_t qb = amax == 0.0f ? 0 : fmaxf(-127.0f, fminf(127.0f, roundf(yv / dq)));
                char* blk = xq + (yidx / 32) * 36;
                blk[4 + (yidx % 32)] = qb;
                if (yidx % 32 == 0) *((__half2*) blk) = make_half2(dq, fmaxf(-65504.0f, fminf(65504.0f, sum)));
            }
        }
    }
    // Speculative window: leave `state` untouched; `record_commit` advances it by `n_keep` accepted tokens.
}

void gdn_mixer_fused(float* state, const float* history, const float* qkv, const float* conv_w, const float* x,
                     const uint16_t* wa, const uint16_t* wb, const float* dt, const float* ssm_a, const float* z,
                     const float* gamma, float* hbuf, float* gate, float* beta, float eps, int C, float* y, int h_k,
                     int h_v, int T_end, int t_begin, int t_out_begin, void* xq, int n_embed, void* stream) {
    if (T_end < 1 || T_end > kVerifyMaxT) return;
    const char* e_rg = std::getenv("MAYA_MIX_RG8");
    const bool rg8 = e_rg != nullptr && std::atoi(e_rg) != 0;
    const char* e_par = std::getenv("MAYA_MIX_PAR");
    const bool par = e_par == nullptr || std::atoi(e_par) != 0;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    char* xqp = static_cast<char*>(xq);
    if (rg8) {
        if (par)
            gdn_mixer_fused_kernel<8, true><<<(unsigned) h_v, dim3(S, 8), 0, st>>>(
                state, history, qkv, conv_w, x, wa, wb, dt, ssm_a, z, gamma, hbuf, gate, beta, eps, C, y, h_k, h_v,
                T_end, t_begin, t_out_begin, xqp, n_embed);
        else
            gdn_mixer_fused_kernel<8, false><<<(unsigned) h_v, dim3(S, 8), 0, st>>>(
                state, history, qkv, conv_w, x, wa, wb, dt, ssm_a, z, gamma, hbuf, gate, beta, eps, C, y, h_k, h_v,
                T_end, t_begin, t_out_begin, xqp, n_embed);
    } else {
        if (par)
            gdn_mixer_fused_kernel<4, true><<<(unsigned) h_v, dim3(S, 4), 0, st>>>(
                state, history, qkv, conv_w, x, wa, wb, dt, ssm_a, z, gamma, hbuf, gate, beta, eps, C, y, h_k, h_v,
                T_end, t_begin, t_out_begin, xqp, n_embed);
        else
            gdn_mixer_fused_kernel<4, false><<<(unsigned) h_v, dim3(S, 4), 0, st>>>(
                state, history, qkv, conv_w, x, wa, wb, dt, ssm_a, z, gamma, hbuf, gate, beta, eps, C, y, h_k, h_v,
                T_end, t_begin, t_out_begin, xqp, n_embed);
    }
}

void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt,
                       const float* ssm_a, float* gate, float* beta, int n_embd, int h_v, int n_tok, float eps,
                       void* stream, int t_begin) {
    const unsigned conv_blocks = (unsigned) (channels / S) * (unsigned) n_tok;
    const unsigned ab_blocks = ((unsigned) (2 * h_v) + (S / 32) - 1) / (S / 32);
    gdn_conv_ab_multi_kernel<<<conv_blocks + ab_blocks, S, 0, (cudaStream_t) stream>>>(
        history, qkv, conv_w, h, x, w_alpha, w_beta, dt, ssm_a, gate, beta, channels, qk_heads, eps, t_begin, n_tok,
        h_v, n_embd, conv_blocks);
    check("gdn_conv_ab_multi");
}

void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    gdn_ab_multi_kernel<<<(unsigned) ((2 * h_v + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    check("gdn_ab_multi");
}

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* xq_q8_1) {
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_step_norm_multi: invalid arguments\n");
        std::exit(1);
    }
    // (MUSA: the upstream 4-row block is what the graph instantiates - a 128-thread block of this kernel is
    //  refused at instantiation, found by leaving one kernel out at a time - and src/kernels/gdn_multi_parity.cpp
    //  checks it against the verified single-token kernel.)
    gdn_step_norm_multi_kernel<4><<<(unsigned) h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(
        state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin,
        static_cast<char*>(xq_q8_1));
    check("gdn_step_norm_multi");
}

namespace {
__global__ void wait_flag_ge_kernel(const volatile uint32_t* flag, uint32_t value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    while (*flag < value) {}   // Pascal (sm_6x) has no __nanosleep: a plain spin
#else
    while (*flag < value) __nanosleep(100);
#endif
    __threadfence_system();
}
}  // namespace

namespace {
// One warp builds the plan in shared memory and the whole block writes it out: the old single-thread version read
// ids[] and wrote dst[]/tok[]/ptr[] in global memory in an O(n^2) loop (80 entries, ~60 groups: 0.28 ms a layer,
// the largest item of the HC read + router path).  Content and order are the host loop's: groups in first-
// occurrence order, a group's entries ascending.
__global__ void resident_plan_kernel_old(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring) {
    __shared__ int32_t s_ids[128], s_slot[128], g_cnt[128], g_start[129], g_entry[128], crs[128], g_slot[128];
    __shared__ int32_t e_dst[128], e_tok[128];
    __shared__ int16_t g_of[1024];        // expert -> group index (the expert count is 512 here)
    __shared__ int32_t s_groups;
    const int t = threadIdx.x;
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (n <= 0 || n > 128 || n_expert > 1024) {
        if (t == 0) { counts[0] = 0; counts[1] = 0; counts[2] = 0; start[0] = 0; start2[0] = 0; *skip = 0; }
        return;
    }
    bool bad = false;
    for (int i = t; i < n; i += blockDim.x) {
        const int32_t e = ids[i];
        const int32_t s = (e >= 0 && e < n_expert) ? res[e] : -1;
        s_ids[i] = e; s_slot[i] = s;
        if (s < 0) bad = true;
    }
    for (int e = t; e < n_expert; e += blockDim.x) g_of[e] = -1;
    __syncthreads();
    if (__syncthreads_or(bad)) { if (t == 0) *skip = 0; return; }
    if (t == 0) {
        int groups = 0;
        for (int i = 0; i < n; ++i) {
            const int32_t e = s_ids[i];
            int g = g_of[e];
            if (g < 0) { g = groups; g_of[e] = (int16_t) g; g_cnt[g] = 0; g_slot[g] = s_slot[i]; ++groups; }
            g_entry[i] = g;
            ++g_cnt[g];
        }
        int sum = 0;
        for (int g = 0; g < groups; ++g) { g_start[g] = sum; crs[g] = sum; sum += g_cnt[g]; }
        g_start[groups] = sum;
        for (int i = 0; i < n; ++i) {
            const int g = g_entry[i];
            const int pos = crs[g]++;
            e_dst[pos] = i;
            e_tok[pos] = i / k;
        }
        s_groups = groups;
    }
    __syncthreads();
    const int groups = s_groups;
    for (int i = t; i < n; i += blockDim.x) { dst[i] = e_dst[i]; tok[i] = e_tok[i]; }
    for (int g = t; g < groups; g += blockDim.x) {
        const uint32_t slot = (uint32_t) g_slot[g];
        start[g] = g_start[g];
        ptr[g] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
    }
    if (t == 0) {
        counts[0] = groups; counts[1] = n; counts[2] = 0;
        start[groups] = n;
        start2[0] = n;
    }
    // No __threadfence: the plan and *skip are consumed by the next kernels in this stream (wait_flag_ge_or, the
    // grouped expert kernel), and kernel completion already publishes every write to them.
    __syncthreads();
    if (t == 0) *skip = ring;
}
// Parallel build of the per-layer expert plan (MAYA_PLAN_OLD=1 switches back to the serial-thread build).
// The old kernel spent ~78 us/layer and the first parallel version still ~53 us: the remaining cost was two
// serial prefix loops by one thread over shared ints (a lone thread's shared accesses are ~130-200 ns each on
// MUSA).  Here every entry finds its expert's first occurrence and its rank among earlier equal entries itself,
// and both prefixes are Hillis-Steele scans over shared ints (barriers cost only ~0.2 us).  The plan's contents
// and order are exactly the old kernel's: groups in first-occurrence order, entries ascending within a group.
__global__ void resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring) {
    __shared__ int32_t s_ids[128], s_slot[128], s_rank[128], s_first[128];
    __shared__ int32_t s_flag[128], s_tmp[128], s_group[128], s_cnt[128], s_start[129], s_fent[128];
    __shared__ int32_t s_bad;
    const int t = threadIdx.x, B = blockDim.x;
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (n <= 0 || n > 128 || n_expert > 1024) {
        if (t == 0) { counts[0] = 0; counts[1] = 0; counts[2] = 0; start[0] = 0; start2[0] = 0; *skip = 0; }
        return;
    }
    if (t == 0) s_bad = 0;
    for (int i = t; i < n; i += B) {
        const int32_t e = ids[i];
        const int32_t s = (e >= 0 && e < n_expert) ? res[e] : -1;
        s_ids[i] = e; s_slot[i] = s;
        if (s < 0) s_bad = 1;
    }
    for (int g = t; g < 128; g += B) s_cnt[g] = 0;
    __syncthreads();
    if (s_bad) { if (t == 0) *skip = 0; return; }
    // per entry: rank among earlier entries of the same expert (its position inside the group), first
    // occurrence index (identifies the group) and first-occurrence flag
    for (int i = t; i < n; i += B) {
        const int32_t e = s_ids[i];
        int rank = 0, first = i;
        for (int j = 0; j < i; ++j)
            if (s_ids[j] == e) { if (rank == 0) first = j; ++rank; }
        s_rank[i] = rank;
        s_first[i] = first;
        s_flag[i] = (rank == 0) ? 1 : 0;
    }
    __syncthreads();
    // inclusive prefix of the first-occurrence flags (Hillis-Steele, in place): a group's index is the number of
    // first occurrences at earlier indices, i.e. the prefix just before its first occurrence
    for (int off = 1; off < n; off <<= 1) {
        for (int i = t; i < n; i += B) s_tmp[i] = (i >= off) ? s_flag[i - off] : 0;
        __syncthreads();
        for (int i = t; i < n; i += B) s_flag[i] += s_tmp[i];
        __syncthreads();
    }
    for (int i = t; i < n; i += B) {
        const int f = s_first[i];
        const int g = (f == 0) ? 0 : s_flag[f - 1];
        s_group[i] = g;
        if (s_rank[i] == 0) s_fent[g] = i;   // group g's first occurrence: its slot is the group's slot
        atomicAdd((unsigned int*) &s_cnt[g], 1u);
    }
    __syncthreads();
    const int groups = s_flag[n - 1];
    // inclusive prefix of the group sizes -> exclusive group starts
    for (int off = 1; off < groups; off <<= 1) {
        for (int g = t; g < groups; g += B) s_tmp[g] = (g >= off) ? s_cnt[g - off] : 0;
        __syncthreads();
        for (int g = t; g < groups; g += B) s_cnt[g] += s_tmp[g];
        __syncthreads();
    }
    for (int g = t; g < groups; g += B) s_start[g] = (g == 0) ? 0 : s_cnt[g - 1];
    __syncthreads();
    for (int i = t; i < n; i += B) {
        const int g = s_group[i];
        const int pos = s_start[g] + s_rank[i];
        dst[pos] = i;
        tok[pos] = i / k;
    }
    for (int g = t; g < groups; g += B) {
        start[g] = s_start[g];
        const uint32_t slot = (uint32_t) s_slot[s_fent[g]];
        ptr[g] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
    }
    if (t == 0) {
        counts[0] = groups; counts[1] = n; counts[2] = 0;
        start[groups] = n;
        start2[0] = n;
        // No fence: the next kernels in this stream consume the plan, and kernel completion publishes writes.
        *skip = ring;
    }
}


// Single-token (T=1, n == k <= 32) warp fast path: avoids O(n^2) shared-memory scans, Hillis-Steele barriers,
// and atomicAdd when top-k expert IDs are distinct (falling back in-warp if any duplicate appears).
__global__ void resident_plan_t1_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                        int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                        long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                        uint32_t ring) {
    const int t = threadIdx.x;
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (n <= 0 || n > 32 || n_expert > 1024) {
        if (t == 0) { counts[0] = 0; counts[1] = 0; counts[2] = 0; start[0] = 0; start2[0] = 0; *skip = 0; }
        return;
    }

    const int32_t e = (t < n) ? ids[t] : -1;
    const int32_t s = (t < n && e >= 0 && e < n_expert) ? res[e] : -1;
    const bool bad = (t < n) && (s < 0);
    if (__any_sync(0xffffffffu, bad)) {
        if (t == 0) *skip = 0;
        return;
    }

    bool dup = false;
    for (int j = 0; j < n; ++j) {
        const int32_t ej = __shfl_sync(0xffffffffu, e, j);
        if (t < n && j < t && ej == e) dup = true;
    }
    if (__any_sync(0xffffffffu, dup)) {
        __shared__ int32_t s_ids[32], s_slot[32], s_rank[32], s_first[32];
        __shared__ int32_t s_flag[32], s_group[32], s_cnt[32], s_start[33], s_fent[32];
        if (t < n) { s_ids[t] = e; s_slot[t] = s; }
        s_cnt[t] = 0;
        __syncwarp();
        if (t < n) {
            int rank = 0, first = t;
            for (int j = 0; j < t; ++j)
                if (s_ids[j] == e) { if (rank == 0) first = j; ++rank; }
            s_rank[t] = rank;
            s_first[t] = first;
            s_flag[t] = (rank == 0) ? 1 : 0;
        }
        __syncwarp();
        if (t == 0) {
            int gacc = 0;
            for (int i = 0; i < n; ++i) { gacc += s_flag[i]; s_flag[i] = gacc; }
        }
        __syncwarp();
        const int groups = s_flag[n - 1];
        if (t < n) {
            const int f = s_first[t];
            const int g = (f == 0) ? 0 : s_flag[f - 1];
            s_group[t] = g;
            if (s_rank[t] == 0) s_fent[g] = t;
            atomicAdd((unsigned int*) &s_cnt[g], 1u);
        }
        __syncwarp();
        if (t == 0) {
            int acc = 0;
            for (int g = 0; g < groups; ++g) { s_start[g] = acc; acc += s_cnt[g]; }
        }
        __syncwarp();
        if (t < n) {
            const int g = s_group[t];
            const int pos = s_start[g] + s_rank[t];
            dst[pos] = t;
            tok[pos] = t / k;
        }
        if (t < groups) {
            start[t] = s_start[t];
            const uint32_t slot = (uint32_t) s_slot[s_fent[t]];
            ptr[t] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        }
        if (t == 0) {
            counts[0] = groups; counts[1] = n; counts[2] = 0;
            start[groups] = n;
            start2[0] = n;
            *skip = ring;
        }
        return;
    }

    if (t < n) {
        start[t] = t;
        dst[t] = t;
        tok[t] = 0;
        const uint32_t slot = (uint32_t) s;
        ptr[t] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
    }
    if (t == 0) {
        counts[0] = n; counts[1] = n; counts[2] = 0;
        start[n] = n;
        start2[0] = n;
        *skip = ring;
    }
}

__global__ void record_u32x3_kernel(const volatile uint32_t* a, const volatile uint32_t* b, const volatile uint32_t* c,
                                        uint32_t* out) {
    if (threadIdx.x == 0) { out[0] = *a; out[1] = *b; out[2] = *c; }
}
__global__ void wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip) {
    if (*skip == value) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    while (*flag < value) {}   // Pascal (sm_6x) has no __nanosleep: a plain spin
#else
    while (*flag < value) __nanosleep(100);
#endif
    __threadfence_system();
}
__global__ void copy_i32_unless_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n,
                                       const uint32_t* skip, uint32_t value) {
    if (*skip == value) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4,
                                    const uint32_t* skip, uint32_t value) {
    const bool zero = *skip == value;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        dst[i] = zero ? make_float4(0.f, 0.f, 0.f, 0.f) : const_cast<const float4*>(src)[i];
}
}  // namespace

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream) {
    // 128 threads: a physical warp on MUSA is 128 lanes; a 64-thread block measured ~0.10 ms for this kernel.
    static const bool plan_old = [] { const char* v = std::getenv("MAYA_PLAN_OLD"); return v != nullptr && std::atoi(v) != 0; }();
    if (plan_old)
        resident_plan_kernel_old<<<1, 128, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base,
                                                                       slot_off, blob, plan, capx, skip, ring);
    else if (n_entries == k && n_entries > 0 && n_entries <= 32)
        resident_plan_t1_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base,
                                                                     slot_off, blob, plan, capx, skip, ring);
    else
        resident_plan_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base,
                                                                   slot_off, blob, plan, capx, skip, ring);
    check("resident_plan");
}
void record_u32x3(const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out, void* stream) {
    record_u32x3_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(a, b, c, out);
}

void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    wait_flag_ge_or_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, skip);
    check("wait_flag_ge_or");
}
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0) return;
    copy_i32_unless_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n, skip, value);
    check("copy_i32_from_mapped_unless");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_or_zero_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    wait_flag_ge_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value);
    check("wait_flag_ge");
}

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
    embedding_gather_dev_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tok), 256, 0,
                                  (cudaStream_t) stream>>>(codes, scales, offsets, tokens, n, code_bits, code_bias,
                                                           group_elems, row_codes, row_groups, out);
    check("embedding_gather_dev");
}

__global__ void strided_rows_copy_kernel(float* __restrict__ dst, size_t dst_pitch, const float* __restrict__ src,
                                         size_t src_pitch, size_t n_float) {
    const size_t r = blockIdx.y;
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_float)
        *(float*) ((unsigned char*) dst + r * dst_pitch + i * 4) = *(const float*) ((const unsigned char*) src + r * src_pitch + i * 4);
}

bool memcpy2d_rows(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t n_rows, void* stream) {
#if defined(STRATA_USE_MUSA)
    if (n_rows == 0 || width == 0) return true;
    if (width % 4 == 0 && dst_pitch % 4 == 0 && src_pitch % 4 == 0) {
        const size_t n_float = width / 4;
        strided_rows_copy_kernel<<<dim3((unsigned) ((n_float + 255) / 256), (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(
            (float*) dst, dst_pitch, (const float*) src, src_pitch, n_float);
    } else {   // not float-aligned (none of the callers): row by row on the copy engine
        for (size_t r = 0; r < n_rows; ++r)
            if (cudaMemcpyAsync((unsigned char*) dst + r * dst_pitch, (const unsigned char*) src + r * src_pitch, width,
                                cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess)
                return false;
    }
    return cudaGetLastError() == cudaSuccess;
#else
    return cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, n_rows, cudaMemcpyDeviceToDevice, (cudaStream_t) stream) == cudaSuccess;
#endif
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    broadcast_streams_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                               (cudaStream_t) stream>>>(x, R, n_embd, hc);
    check("broadcast_streams");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    copy_indexed_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, stride, index, n);
    check("copy_indexed");
}

// a GPU timestamp (ns, %globaltimer) into buf[i] - the verify window's stage profiler
namespace { __global__ void gpu_stamp_kernel(unsigned long long* buf, int i) {
    unsigned long long t;
#if defined(__HIPCC__)
    t = wall_clock64();   // MUSA/HIP: SM clock64 cycles, NOT ns (the host converts with the measured rate)
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    buf[i] = t;
} }
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    gpu_stamp_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(buf, i);
}

}  // namespace strata::kernels
