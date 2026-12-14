// GDN mixer: engine gdn_mixer_fused (conv + alpha/beta + recurrence + norm + q8_1 in one launch) against a version
// that (a) computes the three conv rows of a token together with one barrier per token (double-buffered partials)
// instead of 3*T*2 barriers, (b) preloads sk/sq/sv for all tokens so the recurrence loop has no per-token shared
// load barrier, (c) uses a second reduction buffer so the o write needs no barrier before it, (d) skips the o
// loop for tokens whose output is not wanted.  Same arithmetic and summation order; compared bitwise.
// RESULT: bitwise identical on state/y/hbuf/gate/beta/xq, but 264 vs 265 us - no gain: the kernel is limited by
// 48 blocks x 512 threads (4 physical warps/SM) and memory latency, not by barriers.  A 3-kernel column-split
// form (192 blocks x 128 threads = the same total warps) was slower still (281 us, and not bitwise until the
// q/k row vectors are staged per block, not per column); not pursued.
// Build (from worktree):
//   mcc -O3 -std=c++20 --cuda-gpu-arch=mp_22 -DSTRATA_USE_MUSA=1 -Iinclude/strata/musa_compat -Iinclude \
//       -I/usr/local/musa/include -Ithird_party/ggml -include include/strata/musa_compat/cuda_runtime.h -x musa \
//       research/mp22/mixer_bench.mu -x none build-musa/libstrata_kernels.a build-musa/libstrata_mmq.a \
//       -L/usr/local/musa/lib -lmusart -lmusa -lm -o /tmp/mixerbench
// Run: flock /tmp/gpu23.lock env MUSA_VISIBLE_DEVICES=2,3 /tmp/mixerbench
#include <musa_runtime.h>
#include "strata/kernels/verify_kernels.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace strata::kernels;
static constexpr int S = 128, RGv = 4, RPGv = S / RGv, TMAX = 8;
static constexpr int N = 2560, C = 10240, HV = 48, HK = 16;
static uint32_t g_rng = 777u;
static uint32_t rnd() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }
static float frand() { return ((int) (rnd() % 2001) - 1000) / 1000.0f; }

__global__ void __launch_bounds__(S * RGv) mixer_new_kernel(
    float* __restrict__ state, const float* __restrict__ history, const float* __restrict__ qkv,
    const float* __restrict__ conv_w, const float* __restrict__ x, const uint16_t* __restrict__ wa,
    const uint16_t* __restrict__ wb, const float* __restrict__ dt, const float* __restrict__ ssm_a,
    const float* __restrict__ z, const float* __restrict__ gamma, float* __restrict__ hbuf, float* __restrict__ gate,
    float* __restrict__ beta, float eps, int Cc, float* __restrict__ y, int h_k, int h_v, int T_end, int t_begin,
    int t_out_begin, char* __restrict__ xq, int n_embed) {
    __shared__ float hbs[3][TMAX][S];
    __shared__ float sk[TMAX][S], sq[TMAX][S], sv[TMAX][S];
    __shared__ float sgate[TMAX], sbeta[TMAX];
    __shared__ float partq[2][4], partk[2][4];
    __shared__ float red[RGv][S], red2[RGv][S];
    __shared__ float wsum[S * RGv / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * S + col, lane = tid & 31, warp = tid >> 5;
    const int qh = head % h_k, qk = S * h_k;
    const int T = T_end - t_begin;
    const int cq = qh * S + col, ck = qk + qh * S + col, cv = 2 * qk + head * S + col;
    for (int i = 0; i < T; ++i) {
        const int gt = t_begin + i, ii = i & 1;
        float yq = 0.0f, yk = 0.0f, yv = 0.0f, pq = 0.0f, pk = 0.0f;
        if (tid < S) {
            auto conv = [&](int c) -> float {
                float win[3];
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int src = gt + j;
                    win[j] = src < 3 ? history[c * 3 + src] : qkv[(size_t) (src - 3) * Cc + c];
                }
                const float v0 = win[0], v1 = win[1], v2 = win[2], xv = qkv[(size_t) gt * Cc + c];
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
        }
        if (tid < S && (tid & 31) == 0) { partq[ii][tid >> 5] = pq; partk[ii][tid >> 5] = pk; }
        __syncthreads();
        if (tid < S) {
            yq *= rsqrtf(partq[ii][0] + partq[ii][1] + partq[ii][2] + partq[ii][3] + eps);
            yk *= rsqrtf(partk[ii][0] + partk[ii][1] + partk[ii][2] + partk[ii][3] + eps);
            hbs[0][i][col] = yq; hbuf[(size_t) gt * Cc + cq] = yq;
            hbs[1][i][col] = yk; hbuf[(size_t) gt * Cc + ck] = yk;
            hbs[2][i][col] = yv; hbuf[(size_t) gt * Cc + cv] = yv;
        }
    }
    if (warp < 2) {
        const bool is_beta = warp == 1;
        const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) head * n_embed);
        float acc[TMAX];
#pragma unroll
        for (int t = 0; t < TMAX; ++t) acc[t] = 0.0f;
        for (int j = lane; j < n_embed / 8; j += 32) {
            const uint4 wv = __ldg(w4 + j);
#pragma unroll
            for (int t = 0; t < TMAX; ++t) {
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
        for (int t = 0; t < TMAX; ++t) {
            if (t >= T) break;
            float a = acc[t];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane != 0) continue;
            if (is_beta) {
                sbeta[t] = 1.0f / (1.0f + __expf(-a));
                beta[(size_t) (t_begin + t) * h_v + head] = sbeta[t];
            } else {
                const float v = a + dt[head];
                const float sp = v > 20.0f ? v : log1pf(__expf(v));
                sgate[t] = sp * ssm_a[head];
                gate[(size_t) (t_begin + t) * h_v + head] = sgate[t];
            }
        }
    }
    __syncthreads();
    for (int t = 0; t < T_end; ++t) {
        if (tid < S) {
            if (t >= t_begin) {
                const int ii = t - t_begin;
                sq[t][tid] = hbs[0][ii][tid];
                sk[t][tid] = hbs[1][ii][tid];
                sv[t][tid] = hbs[2][ii][tid];
            } else {
                sk[t][tid] = hbuf[(size_t) t * Cc + qk + qh * S + tid];
                sq[t][tid] = hbuf[(size_t) t * Cc + qh * S + tid];
                sv[t][tid] = hbuf[(size_t) t * Cc + 2 * qk + head * S + tid];
            }
        }
    }
    __syncthreads();
    const int value_dim = S * h_v;
    float s[RPGv];
    float* base = state + ((size_t) (rg * RPGv) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPGv; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T_end; ++t) {
        const float g = __expf(t >= t_begin ? sgate[t - t_begin] : gate[(size_t) t * h_v + head]);
        const float bt = t >= t_begin ? sbeta[t - t_begin] : beta[(size_t) t * h_v + head];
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
#pragma unroll
    for (int r = 0; r < RPGv; ++r) base[r * row_stride] = s[r];
}


// Same recurrence as mixer_new_kernel, but conv and alpha/beta run token-parallel inside the 512-thread block:
// 4 groups of 128 threads handle tokens i = group and group+4 (two rounds, double-buffered partials -> 2
// barriers), and the 16 warps compute the 8 tokens x {alpha,beta} one warp a (token, projection).  Per-token
// arithmetic and summation order are unchanged, so this is bitwise mixer_new_kernel / the engine.
__global__ void __launch_bounds__(S * RGv) mixer_par_kernel(
    float* __restrict__ state, const float* __restrict__ history, const float* __restrict__ qkv,
    const float* __restrict__ conv_w, const float* __restrict__ x, const uint16_t* __restrict__ wa,
    const uint16_t* __restrict__ wb, const float* __restrict__ dt, const float* __restrict__ ssm_a,
    const float* __restrict__ z, const float* __restrict__ gamma, float* __restrict__ hbuf, float* __restrict__ gate,
    float* __restrict__ beta, float eps, int Cc, float* __restrict__ y, int h_k, int h_v, int T_end, int t_begin,
    int t_out_begin, char* __restrict__ xq, int n_embed) {
    __shared__ float partq[2][4][4], partk[2][4][4];
    __shared__ float sk[TMAX][S], sq[TMAX][S], sv[TMAX][S];
    __shared__ float red[RGv][S], red2[RGv][S];
    __shared__ float wsum[S * RGv / 32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int grp = tid / S, col = tid % S, gwarp = col >> 5;
    const int head = blockIdx.x, qh = head % h_k, qk = S * h_k;
    const int T = T_end - t_begin;
    const int cq = qh * S + col, ck = qk + qh * S + col, cv = 2 * qk + head * S + col;
    for (int round = 0; round < 2; ++round) {
        const int i = grp + round * 4;
        const bool active = i < T;
        float yq = 0.0f, yk = 0.0f, yv = 0.0f, pq = 0.0f, pk = 0.0f;
        if (active) {
            const int gt = t_begin + i;
            auto conv = [&](int c) -> float {
                float win[3];
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int src = gt + j;
                    win[j] = src < 3 ? history[c * 3 + src] : qkv[(size_t) (src - 3) * Cc + c];
                }
                const float v0 = win[0], v1 = win[1], v2 = win[2], xv = qkv[(size_t) gt * Cc + c];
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
            if (lane == 0) { partq[round][grp][gwarp] = pq; partk[round][grp][gwarp] = pk; }
        }
        __syncthreads();
        if (active) {
            yq *= rsqrtf(partq[round][grp][0] + partq[round][grp][1] + partq[round][grp][2] + partq[round][grp][3] + eps);
            yk *= rsqrtf(partk[round][grp][0] + partk[round][grp][1] + partk[round][grp][2] + partk[round][grp][3] + eps);
            const int gt = t_begin + i;
            hbuf[(size_t) gt * Cc + cq] = yq;
            hbuf[(size_t) gt * Cc + ck] = yk;
            hbuf[(size_t) gt * Cc + cv] = yv;
        }
    }
    if (warp < 16) {
        const int t = warp >> 1, is_beta = warp & 1;
        if (t < T) {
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
    }
    __syncthreads();
    for (int t = 0; t < T_end; ++t) {
        if (tid < S) {
            if (t >= t_begin) {
                const int ii = t - t_begin;
                sq[t][tid] = hbuf[(size_t) t * Cc + qh * S + tid];
                sk[t][tid] = hbuf[(size_t) t * Cc + qk + qh * S + tid];
                sv[t][tid] = hbuf[(size_t) t * Cc + 2 * qk + head * S + tid];
            } else {
                sk[t][tid] = hbuf[(size_t) t * Cc + qk + qh * S + tid];
                sq[t][tid] = hbuf[(size_t) t * Cc + qh * S + tid];
                sv[t][tid] = hbuf[(size_t) t * Cc + 2 * qk + head * S + tid];
            }
        }
    }
    __syncthreads();
    const int rg = tid / S, rcol = tid % S, vlane = tid & 31;
    (void) rg; (void) rcol; (void) vlane;
    const int value_dim = S * h_v;
    const int rgg = tid >> 7; (void) rgg;
    // recurrence: same thread layout as the other kernels (col = threadIdx.x, rg = threadIdx.y), here the linear
    // tid encodes rg = tid/S, col = tid%S; the warp shuffles in the RMS use lanes 0..31 of rg==0.
    float s[RPGv];
    float* base = state + ((size_t) ((tid / S) * RPGv) * h_v + head) * S + (tid % S);
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPGv; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T_end; ++t) {
        const float g = __expf(t >= t_begin ? gate[(size_t) t * h_v + head] : gate[(size_t) t * h_v + head]);
        const float bt = beta[(size_t) t * h_v + head];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPGv; ++r) kv = fmaf(s[r], sk[t][(tid / S) * RPGv + r], kv);
        red[tid / S][tid % S] = kv;
        __syncthreads();
        float kv_col = 0;
        for (int q = 0; q < RGv; ++q) kv_col += red[q][tid % S];
        const float vv = sv[t][tid % S];
        const float delta = (vv - g * kv_col) * bt;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPGv; ++r) {
            s[r] = fmaf(g, s[r], sk[t][(tid / S) * RPGv + r] * delta);
            o = fmaf(s[r], sq[t][(tid / S) * RPGv + r], o);
        }
        if (t < t_out_begin) { __syncthreads(); continue; }
        red2[tid / S][tid % S] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (tid / S == 0) {
            for (int q = 0; q < RGv; ++q) oc += red2[q][tid % S];
            oc *= rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (tid / S == 0) {
            float ss = 0;
            for (int q = 0; q < S * RGv / 32; ++q) ss += wsum[q];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + (tid % S)];
            const float yv = oc * scale * gamma[tid % S] * (1.0f / (1.0f + __expf(-zz)));
            const long long yidx = (long long) t * value_dim + head * S + (tid % S);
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
#pragma unroll
    for (int r = 0; r < RPGv; ++r) base[r * row_stride] = s[r];
}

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
    uint4* fbuf; float* sink; size_t fl = 64ull << 20;
    musaMalloc((void**) &fbuf, fl); musaMemset(fbuf, 0x11, fl); musaMalloc((void**) &sink, 16);
    const int T = 8;
    std::vector<float> hstate((size_t) HV * S * S), hhist((size_t) C * 3), hqkv((size_t) T * C), hconv((size_t) C * 4), hx((size_t) T * N);
    std::vector<uint16_t> hwa((size_t) HV * N), hwb((size_t) HV * N);
    std::vector<float> hdt(HV), ha(HV), hz((size_t) T * HV * S), hgamma(S);
    for (auto& v : hstate) v = frand() * 0.05f;
    for (auto& v : hhist) v = frand() * 0.05f;
    for (auto& v : hqkv) v = frand() * 0.05f;
    for (auto& v : hconv) v = frand() * 0.3f;
    for (auto& v : hx) v = frand() * 0.1f;
    for (auto& v : hwa) v = (uint16_t) (0x3c00 + (rnd() & 0x1ff));
    for (auto& v : hwb) v = (uint16_t) (0x3c00 + (rnd() & 0x1ff));
    for (auto& v : hdt) v = frand() * 0.1f;
    for (auto& v : ha) v = -0.5f - (rnd() % 100) / 100.0f;
    for (auto& v : hz) v = frand() * 0.1f;
    for (auto& v : hgamma) v = 0.5f + (rnd() % 1000) / 1000.0f;
    float *dstate, *dhist, *dqkv, *dconv, *dx, *ddt, *da, *dz, *dgamma, *dhbuf, *dgate, *dbeta, *dy, *dwpart;
    uint16_t *dwa, *dwb; char* dxq;
    auto cp = [](void* d, const void* s, size_t n) { musaMemcpy(d, s, n, musaMemcpyHostToDevice); };
    dstate = (float*) dev(hstate.size() * 4); dhist = (float*) dev(hhist.size() * 4); dqkv = (float*) dev(hqkv.size() * 4);
    dconv = (float*) dev(hconv.size() * 4); dx = (float*) dev(hx.size() * 4); ddt = (float*) dev(HV * 4); da = (float*) dev(HV * 4);
    dz = (float*) dev(hz.size() * 4); dgamma = (float*) dev(S * 4); dhbuf = (float*) dev((size_t) T * C * 4);
    dgate = (float*) dev(T * HV * 4); dbeta = (float*) dev(T * HV * 4); dy = (float*) dev(hz.size() * 4); dwpart = (float*) dev(HV * 4 * 4);
    dwa = (uint16_t*) dev(hwa.size() * 2); dwb = (uint16_t*) dev(hwb.size() * 2); dxq = (char*) dev((size_t) T * HV * S / 32 * 36);
    cp(dstate, hstate.data(), hstate.size() * 4); cp(dhist, hhist.data(), hhist.size() * 4); cp(dqkv, hqkv.data(), hqkv.size() * 4);
    cp(dconv, hconv.data(), hconv.size() * 4); cp(dx, hx.data(), hx.size() * 4); cp(ddt, hdt.data(), HV * 4); cp(da, ha.data(), HV * 4);
    cp(dz, hz.data(), hz.size() * 4); cp(dgamma, hgamma.data(), S * 4); cp(dwa, hwa.data(), hwa.size() * 2); cp(dwb, hwb.data(), hwb.size() * 2);
    std::vector<float> s0((size_t) HV * S * S); musaMemcpy(s0.data(), dstate, s0.size() * 4, musaMemcpyDeviceToHost);
    auto reset_state = [&]() { musaMemcpy(dstate, s0.data(), s0.size() * 4, musaMemcpyHostToDevice); };
    auto call_old = [&] { gdn_mixer_fused(dstate, dhist, dqkv, dconv, dx, dwa, dwb, ddt, da, dz, dgamma, dhbuf, dgate, dbeta, 1e-6f, C, dy, HK, HV, T, 0, 0, dxq, N, st); };
    auto call_new = [&] { mixer_new_kernel<<<HV, dim3(S, RGv), 0, st>>>(dstate, dhist, dqkv, dconv, dx, dwa, dwb, ddt, da, dz, dgamma, dhbuf, dgate, dbeta, 1e-6f, C, dy, HK, HV, T, 0, 0, dxq, N); };
    auto call_par = [&] { mixer_par_kernel<<<HV, 512, 0, st>>>(dstate, dhist, dqkv, dconv, dx, dwa, dwb, ddt, da, dz, dgamma, dhbuf, dgate, dbeta, 1e-6f, C, dy, HK, HV, T, 0, 0, dxq, N); };
    auto snap = [&](std::vector<float>& sv, std::vector<float>& yv, std::vector<float>& hbv, std::vector<float>& gv, std::vector<float>& bv, std::vector<char>& xv) {
        sv.resize(s0.size()); yv.resize(hz.size()); hbv.resize((size_t) T * C); gv.resize(T * HV); bv.resize(T * HV); xv.resize((size_t) T * HV * S / 32 * 36);
        musaMemcpy(sv.data(), dstate, sv.size() * 4, musaMemcpyDeviceToHost);
        musaMemcpy(yv.data(), dy, yv.size() * 4, musaMemcpyDeviceToHost);
        musaMemcpy(hbv.data(), dhbuf, hbv.size() * 4, musaMemcpyDeviceToHost);
        musaMemcpy(gv.data(), dgate, gv.size() * 4, musaMemcpyDeviceToHost);
        musaMemcpy(bv.data(), dbeta, bv.size() * 4, musaMemcpyDeviceToHost);
        musaMemcpy(xv.data(), dxq, xv.size(), musaMemcpyDeviceToHost);
    };
    std::vector<float> s1, y1, hb1, g1, b1, s2, y2, hb2, g2, b2; std::vector<char> x1, x2;
    reset_state(); call_old(); musaStreamSynchronize(st); snap(s1, y1, hb1, g1, b1, x1);
    reset_state(); call_new(); musaStreamSynchronize(st); snap(s2, y2, hb2, g2, b2, x2);
    std::vector<float> s3, y3, hb3, g3, b3; std::vector<char> x3;
    reset_state(); call_par(); musaStreamSynchronize(st); snap(s3, y3, hb3, g3, b3, x3);
    auto cmp = [&](const char* nm, const std::vector<float>& a, const std::vector<float>& b) {
        int bad = 0; double mx = 0;
        for (size_t i = 0; i < a.size(); ++i) { if (a[i] != b[i]) ++bad; mx = std::fmax(mx, std::fabs((double) a[i] - (double) b[i])); }
        printf("  %-8s bitwise diff %d/%zu max|d| %.3g\n", nm, bad, a.size(), mx);
    };
    printf("== GDN mixer (T=%d, h_v=%d): engine vs new ==\n", T, HV);
    cmp("state", s1, s2); cmp("y", y1, y2); cmp("hbuf", hb1, hb2); cmp("gate", g1, g2); cmp("beta", b1, b2);
    { int bad = 0; for (size_t i = 0; i < x1.size(); ++i) if (x1[i] != x2[i]) ++bad; printf("  xq       byte diff %d/%zu\n", bad, x1.size()); }
    printf("  -- token-parallel conv/alpha-beta --\n");
    cmp("state", s1, s3); cmp("y", y1, y3); cmp("hbuf", hb1, hb3); cmp("gate", g1, g3); cmp("beta", b1, b3);
    { int bad = 0; for (size_t i = 0; i < x1.size(); ++i) if (x1[i] != x3[i]) ++bad; printf("  xq       byte diff %d/%zu\n", bad, x1.size()); }
    auto timeit = [&](const char* nm, auto launch) {
        reset_state(); launch(); musaStreamSynchronize(st);
        double sum = 0; const int iters = 100;
        for (int i = 0; i < iters; ++i) {
            reset_state();
            flush_kernel<<<64, 256, 0, st>>>(fbuf, fl / 16, sink);
            musaEventRecord(e0, st); launch(); musaEventRecord(e1, st); musaEventSynchronize(e1);
            float ms; musaEventElapsedTime(&ms, e0, e1); sum += ms;
        }
        printf("  %-12s %8.2f us\n", nm, sum / iters * 1000);
    };
    timeit("engine", call_old);
    timeit("fewer-barrier", call_new);
    timeit("token-parallel", call_par);
    (void) dwpart;
    return 0;
}
