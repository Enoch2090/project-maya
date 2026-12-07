#pragma once
#include "strata/kernels/glm_fast.hpp"

namespace strata::kernels::glmf {

// Fused single-token KDA prep + recurrence for MUSA mp_22 (head_dim == 128).
// Eliminates global round-trips for conv[0..2]/g1/g2 and uses float4 state loads/stores.
void kda_prep_rec_fused(const KdaPrepArgs& a, const float* beta_raw, float* state,
                        const float* norm_w, float eps, void* out_q8_1, cudaStream_t s);

// Fast MUSA mp_22 moe_down for IQ4_XS (type 23: BS=512, NR=2, uint2, u16 smem tab)
// and Q5_K (type 13: BS=256, NR=2, shared activation). Returns true if handled.
bool moe_down_musa(int d_type, const MoeDev& d, int k, int n_embd, int n_ff, size_t down_off,
                   const void* hq, const float* sh_out, float* out, const int* skip, cudaStream_t s);

}  // namespace strata::kernels::glmf
