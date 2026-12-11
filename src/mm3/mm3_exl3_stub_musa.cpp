// EXL3-format kernels on MUSA.  MiniMax's Maya-XS is a GGUF set (IQ1_S experts) and its engine's GGUF path never
// selects these - they are the EXL3-format path, and mcc's code generation on those kernels is extremely slow.
// Each one therefore answers "not available": an EXL3 pack is refused instead of being computed with the wrong
// kernels, and the GGUF path is unaffected.
#include "mm3_exl3.hpp"

namespace strata::mm3::exl3 {

bool supported(const Mat&) { return false; }
int mv_cols(const Mat&) { return 0; }
bool mv(const MvJob*, int, cudaStream_t) { return false; }
bool prepare(cudaStream_t) { return false; }
void moe_gate_up(const MoeArgs&, const float*, float*, cudaStream_t) {}
void moe_down(const MoeArgs&, const float*, const float*, float*, cudaStream_t) {}
bool win_experts(const WinArgs&, cudaStream_t) { return false; }
void set_gate_up(const SetArgs&, const float*, int, const int*, uint16_t*, int, cudaStream_t) {}
void set_down(const SetArgs&, const uint16_t*, int, float*, int, cudaStream_t) {}
void gemm_rows(const Mat&, const uint16_t*, int, int, float*, int, float, cudaStream_t) {}
bool blas_enable(cudaStream_t, size_t) { return false; }
size_t blas_bytes(cudaStream_t) { return 0; }
bool blas_wanted() { return false; }
int launch_errors() { return 0; }

}  // namespace strata::mm3::exl3
