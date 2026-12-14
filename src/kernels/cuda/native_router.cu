// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include <cstdlib>
#include "strata/kernels/native_router.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {

// The block the router runs with.  CUDA: the pinned 32x8 geometry, whose rows 1..7 return at once.  MUSA: a
// physical warp is 128 lanes, so in that block the live row shares its warp with three rows that have exited,
// and the row's __syncthreads() / full-mask shuffles then wait for lanes that never come - the kernel hangs
// when it runs from a CUDA graph (launched on its own it happens to complete).  One 32-lane block with every
// lane live is the shape both the barriers and the shuffles are written for, and the arithmetic is unchanged.
static inline dim3 route_block() {
#if defined(STRATA_USE_MUSA)
    return dim3(32, 1);
#else
    return dim3(32, 8);
#endif
}
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
__launch_bounds__(256, 1)
__global__ void route_old(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights, int n_tok) {
    // One warp a token; the multi-token call packs all tokens into ONE 256-thread block (32 threads a token
    // measured ~0.11 ms a layer on MUSA - 8 blocks of one 32-lane sub-warp).  The per-token lane mapping, the
    // 16 values a lane holds, the shuffles and the arithmetic are unchanged.
    const int token = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (token >= n_tok) return;
    logits += (size_t) token * 512; ids += (size_t) token * 10; weights += (size_t) token * 10;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
#pragma unroll
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        const int wl = expert & 31, wi = expert >> 5;
        if (wl == lane) {
            // Constant indices only: a dynamic `values[expert / 32]` put the whole array in local memory, and the
            // ten rank passes then cost 0.11 ms a layer for eight warps of work.
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (i == wi) values[i] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
// MAYA_ROUTER_OLD=1 keeps the per-rank full rescan.  Here each lane caches its local best (value, expert)
// across ranks and only the winning lane rescans after clearing its value; every other lane's local best is
// unchanged.  The rank's best/expert, tie-break, the winning-lane accumulation of selected_sum and the weights
// are exactly the old kernel's (bench_top10_4: 60.1 us vs 66.9 us, bitwise equal on random and tied logits).
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights, int n_tok) {
    const int token = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (token >= n_tok) return;
    logits += (size_t) token * 512; ids += (size_t) token * 10; weights += (size_t) token * 10;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float lb = values[0];
    int le = lane;
#pragma unroll
    for (int i = 1; i < 16; ++i) if (values[i] > lb) { lb = values[i]; le = lane + i * 32; }
    float selected = 0.0f, selected_sum = 0.0f;
#pragma unroll
    for (int rank = 0; rank < 10; ++rank) {
        float best = lb;
        int expert = le;
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        const int wl = expert & 31, wi = expert >> 5;
        if (wl == lane) {
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (i == wi) values[i] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
            lb = values[0];
            le = lane;
#pragma unroll
            for (int i = 1; i < 16; ++i) if (values[i] > lb) { lb = values[i]; le = lane + i * 32; }
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    static const bool router_old = [] { const char* v = std::getenv("MAYA_ROUTER_OLD"); return v != nullptr && std::atoi(v) != 0; }();
    if (router_old) route_old<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, 1);
    else route<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, 1);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
    static const bool router_old = [] { const char* v = std::getenv("MAYA_ROUTER_OLD"); return v != nullptr && std::atoi(v) != 0; }();
    if (n_tok <= 8) {
        if (router_old) route_old<<<1, (unsigned) (32 * n_tok), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
        else route<<<1, (unsigned) (32 * n_tok), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
    } else {
        route_old<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
