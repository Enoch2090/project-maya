// include/strata/kernels/qsa_dense_musa.hpp - MUSA-only pieces of the dense-base prompt attention.
//
// `strata::prefill::qsa_prompt_attn_dense` (src/prefill/qsa_dense.cpp) verifies that the prompt's QSA selections
// have the shape measured from MAYA_QSA_DUMP (every query selects the same prefix cells 0..2047 plus 3 cells; see
// src/kernels/cuda/qsa_prompt_attn.cu) and then drives two muBLAS GEMMs over the shared base cells per query
// block: S = [Qhi|Qlo] . [K|K]^T (one product, K = 512, log2 scores) and O = [Phi|Plo] . [V^T|V^T]^T (one product,
// K = 2*sp).  These kernels are the rest of that path: structure check and per-query masks/tails, Q hi/lo split,
// base K/V gather, masked log2-softmax and the <=3-cell tail merge.
#pragma once

#if defined(STRATA_USE_MUSA)

#include <cstdint>

namespace strata::kernels {

constexpr int kQsaDenseInfo = 6;   ///< per query: width, base-mask bits (cells 2048..2050), 3 tail cells, tail count

void dense_check(const int32_t* ids, const int32_t* steps, int cap, int64_t n_q, int64_t pos0, int base_cells,
                 int32_t* info, int32_t* flag, cudaStream_t st);
void dense_qsplit(const float* q, int64_t q0, int nq, int kvh, float g, uint16_t* qcat, cudaStream_t st);
void dense_gather_k(const uint16_t* kpool, const int32_t* pt, int nkv, int ps, int kvh, int cells, uint16_t* kbase2,
                    cudaStream_t st);
void dense_gather_vt(const uint16_t* vpool, const int32_t* pt, int nkv, int ps, int kvh, int cells, int sp,
                     uint16_t* vt2, cudaStream_t st);
void dense_softmax_full(const float* S, int rows, const int32_t* info, uint16_t* Pcat, float* mbuf, float* lbuf,
                        cudaStream_t st);
void dense_softmax_full2(const float* S, int rows, const int32_t* info, uint16_t* Pcat, float* mbuf, float* lbuf,
                         cudaStream_t st);
void dense_softmax(const float* S, int rows, int base_cells, int sp, const int32_t* info, uint16_t* Pcat,
                   float* mbuf, float* lbuf, cudaStream_t st);
void dense_tail(const float* q, int64_t q0, int nq, int kvh, const uint16_t* kpool, const uint16_t* vpool,
                const int32_t* pt, int nkv, int ps, const int32_t* info, const float* O, const float* mbuf,
                const float* lbuf, float* attn, float g, cudaStream_t st);

}  // namespace strata::kernels

#endif  // defined(STRATA_USE_MUSA)
