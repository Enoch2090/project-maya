// include/strata/prefill/qsa_dense.hpp - dense-base prompt attention fast path (MUSA, FP16 KV pools).
//
// When every query of a prompt chunk selects the same prefix cells 0..2047 plus 3 cells (the shape measured from
// MAYA_QSA_DUMP for Qwen3.8-Flash-Next; see src/kernels/cuda/qsa_prompt_attn.cu), attention over the shared
// prefix is two dense GEMMs on the vendor BLAS (Q x K_base^T and P x V_base) with a per-query mask and a small
// FP32 tail kernel for the recent cells.  Returns false (nothing written) when the selection structure does not
// hold or the pools are not FP16, so the caller falls back to qsa_prompt_attn_batch / the decode kernel.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>

namespace strata::prefill {

bool qsa_prompt_attn_dense(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids,
                           const int32_t* steps, int64_t cap, const strata::kernels::QsaShapes& s, float* attn,
                           int64_t n_q, int64_t pos0, Gemm& gemm, void* stream);

}  // namespace strata::prefill
