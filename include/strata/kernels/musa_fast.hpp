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

// Fast MUSA mp_22 decode DSA indexer score (mtmusa::wmma m16n16k16, FP16 -> FP32 acc).
// Returns true if handled (idx_heads == 32 && key_dim == 128).
bool dsa_score_wmma_musa(const float* iq, const float* pooled, const float* iw,
                         int key_dim, int idx_heads, int n_pools, float* score, cudaStream_t s);

// Fast MUSA mp_22 decode DSA top-k pool selection (2-barrier float4 exact rank-count).
// Bit-identical to dsa_select_kernel. Returns true if handled (n_vis <= 2048 && top_pools <= 64).
bool dsa_select_fast_musa(const float* score, int n_vis, int kpool, int top_pools,
                          int n_sel, int pos, int* cells, cudaStream_t s);

// Fast MUSA mp_22 decode MLA (vectorized BF16 q_abs->FP16 + 1-wave WMMA split-K FlashMLA
// + vectorized BF16 mla_out->q8_1). Returns true if handled (H=64, qk=128, kv=512, vh=128, !lat_q8).
bool mla_wmma_musa(const float* q, const uint16_t* wk_b, const uint16_t* wv_b, const uint16_t* lat,
                   const int* cells, int n_sel, int n_head, int qk_nope, int kv_lora, int v_head,
                   void* out_q8_1, cudaStream_t s, bool lat_q8, const MlaMarks* marks);

// Fast MUSA mp_22 multi-column GEMV for Q4_K (type 12, unsigned dp4a + 16B coalesced loads)
// and Q6_U8 (type 102, single weight pass across 1..8 columns).
// Marks handled jobs in `done` and returns true if no launch error occurred.
bool mv_cols_musa(const MvJob* jobs, int n, bool* done, cudaStream_t s);

// Fast MUSA mp_22 single-launch fused Q6_U8 + BF16 GEMV (ncol == 1).
// Returns true if all jobs were handled in one launch, false to fall back to gf::mv.
bool mv_q6u8_bf16_musa(const MvJob* jobs, int n, const int* skip, cudaStream_t s);

// Expand IQ3_S rows (n_embd=4096, 16 blocks/row) into 16B-aligned SoA rows (2144 B/row = 134 B/block).
bool iq3_expand_soa_2144(const void* src, void* dst, size_t n_blocks, cudaStream_t s);

// Fast MUSA mp_22 moe_gate_up for EXP4-SoA (type 101) and IQ3_S (type 21), fusing Q6_U8 sh_down
// into the same kernel launch when eligible. Returns true if handled (including sh_down if non-null).
bool moe_gate_up_musa(int gu_type, const MoeDev& d, int k, int n_embd, int n_ff, float limit,
                      const void* xq, void* hq, const void* sh_down, int sh_type,
                      const void* sh_hq, int n_ff_sh, float* sh_out, const int* skip, cudaStream_t s);

// Fast MUSA mp_22 mHC read+write (64-block uint4 w_fn phase1 + 32x128 block-0-only Sinkhorn tail).
// Requires a.n_embd == 4096 and a.part sized for >= 35 * 64 floats. Returns true if handled.
bool hc_musa(const HcArgs& a, cudaStream_t s);

}  // namespace strata::kernels::glmf
