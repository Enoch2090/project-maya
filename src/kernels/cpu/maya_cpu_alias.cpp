// The engines taken from the upstream tree (src/hy4) include include/maya/kernels/cpu/*.hpp, where the CPU-lane
// helpers are declared in maya::kernels::cpu.  This tree implements them in strata::kernels::cpu (the same code,
// built once for every engine), so this file forwards the upstream names onto them: a definition a function.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::kernels::cpu {
long long pin_current_thread(int core);
std::vector<int> physical_cores(bool skip_first);
int exl3_cpu_tier();
}

namespace maya::kernels::cpu {

long long pin_current_thread(int core) { return ::strata::kernels::cpu::pin_current_thread(core); }
std::vector<int> physical_cores(bool skip_first) { return ::strata::kernels::cpu::physical_cores(skip_first); }
int exl3_cpu_tier() { return ::strata::kernels::cpu::exl3_cpu_tier(); }

}  // namespace maya::kernels::cpu
