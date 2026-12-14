// include/strata/prefill/qsa_dense.hpp - dense-base prompt attention fast path (MUSA, FP16 KV pools).
//
// When every full-width query of a prompt chunk selects the same prefix cells 0..2047 plus 3 cells (the shape
// measured from MAYA_QSA_DUMP for Qwen3.8-Flash-Next; see src/kernels/cuda/qsa_prompt_attn.cu), attention over the
// shared prefix is two dense GEMMs on the vendor BLAS: S = [Qhi|Qlo].[K|K]^T (K = 512; q is pre-scaled by
// log2(e)/16 so S is in log2 units) and O = [Phi|Plo].[V^T|V^T]^T (K = 2*sp).  The base is exactly cells 0..2047
// (no mask for full-width queries; the early identity queries of a chunk mask by width), and every cell a query
// selected beyond the prefix - the tie-fill cells 2048..2050 and/or its recent cells, at most 3 - goes to a small
// FP32 tail kernel that merges them into the GEMM output.  Returns false (nothing written) when the selection
// structure does not hold or the pools are not FP16, so the caller falls back to qsa_prompt_attn_batch / the
// decode kernel.
//
// The workspace is caller-owned (the prefill arena): qsa_dense_workspace_bytes(n_q) gives the bytes needed for
// a chunk of n_q queries, and qsa_prompt_attn_dense carves its buffers out of `ws`.  Short chunks (n_q <= 1024)
// use 256-query blocks and a ~61 MB workspace; long chunks use 2048-query blocks (~458 MB) so the PV GEMM runs at
// ~69 TF (M = 24576) and costs ~0.4 ms per block, and the QK GEMM at ~42 TF (M = 24576).
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::prefill {

/// Bytes the dense path needs for a chunk of n_q queries (fixed block geometry + per-query info).
size_t qsa_dense_workspace_bytes(int64_t n_q);

bool qsa_prompt_attn_dense(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids,
                           const int32_t* steps, int64_t cap, const strata::kernels::QsaShapes& s, float* attn,
                           int64_t n_q, int64_t pos0, Gemm& gemm, void* stream, void* ws, size_t ws_bytes);

}  // namespace strata::prefill
