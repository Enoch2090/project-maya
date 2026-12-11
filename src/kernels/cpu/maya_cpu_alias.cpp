// The engines taken from the upstream tree (src/hy4) include include/maya/kernels/cpu/*.hpp, where the CPU-lane
// helpers are declared in maya::kernels::cpu.  This tree implements them in strata::kernels::cpu (the same code,
// built once for every engine), so this file forwards the upstream names onto them: a definition a function.
#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {
long long pin_current_thread(int core);
}

namespace maya::kernels::cpu {

long long pin_current_thread(int core) { return ::strata::kernels::cpu::pin_current_thread(core); }

}  // namespace maya::kernels::cpu
