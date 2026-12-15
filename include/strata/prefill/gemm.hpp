// include/strata/prefill/gemm.hpp - plan v0.3 P5: the batched projections of prompt processing.
//
// Every projection of a chunk of T tokens is Y[T, N] = X[T, K] . W[N, K]^T with W row-major (the GGUF / pack layout)
// and FP32 outputs.  Weights are BF16 on the device - either already (the pack's BF16 tensors) or dequantized from
// their native GGUF blocks into a reusable scratch (`dequant_bf16`) right before the product - and activations are
// rounded to BF16, which is also what llama.cpp's batched CUDA path does.  Tensor-core GEMM through cuBLAS.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::prefill {

class Gemm {
public:
    Gemm() = default;
    ~Gemm();
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    /// `scratch_elems`: BF16 elements of the dequantization scratch (the largest weight dequantized at once).
    bool init(void* stream, int64_t scratch_elems, std::string& err);
    /// The same with caller-owned device buffers (the prompt path borrowing expert-cache slots).
    bool init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                       std::string& err);

    /// Y[T, N] (fp32, row stride ldy) = X[T, K] (bf16, row-major) . W[N, K]^T (bf16, row-major).  `beta` = 1 adds.
    void bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
              float beta = 0.0f);

    /// Y = X . W^T with both in FP16 (bits).
    void f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
             float beta = 0.0f);

    /// Batched Y[b] = X[b] . W[b]^T in FP16 -> FP32 with constant strides (elements) across `batch_count`.
    void f16_strided_batched(const uint16_t* X, int64_t stride_x, const uint16_t* W, int64_t stride_w, float* Y,
                             int64_t stride_y, int64_t T, int64_t N, int64_t K, int batch_count, float beta = 0.0f);

    /// General column-major strided batched FP16 GEMM (C = A * B) for chunked WY GDN recurrence (`c_f16`: FP16 C, else FP32 C).
    void strided_batched_f16_gemm(bool trans_a, bool trans_b, int m, int n, int k, const void* A, int lda,
                                  int64_t stride_a, const void* B, int ldb, int64_t stride_b, void* C, int ldc,
                                  int64_t stride_c, bool c_f16, int batch_count);

    /// Y[T, N] (fp32) = X[T, K] . W[N, K]^T with FP32 operands (row strides ldx / ldw; ldx = 0: K).
    /// The QSA indexer's block scores: a dense GEMM reads the pooled keys and the queries once per batch where the
    /// warp kernel re-reads both for every (query, block) pair.  FP32 arithmetic, not the warp kernel's order.
    void f32(const float* X, const float* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldx = 0,
             int64_t ldw = 0, int64_t ldy = 0);

    /// W given as native GGUF blocks of `ggml_type`, dequantized to FP16 in the scratch, X in FP16.
    void native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                int64_t ldy = 0, float beta = 0.0f);

    /// Caller-owned buffers only: the scratch and workspace moved (the prompt path laid its buffers out again).
    void rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes);

    uint16_t* scratch() const { return scratch_; }
    int64_t scratch_elems() const { return scratch_elems_; }
    void* stream() const { return stream_; }

private:
    void* handle_ = nullptr;
    void* stream_ = nullptr;
    uint16_t* scratch_ = nullptr;
    int64_t scratch_elems_ = 0;
    void* workspace_ = nullptr;
    bool external_ = false;
    void* hipblaslt_state_ = nullptr;
};



}  // namespace strata::prefill
