// The smallest possible MUSA program: does this card work at all?
//   SetDevice -> GetDeviceProperties -> Malloc 4 KB -> a 32-thread kernel -> sync -> D2H -> print
// It allocates nothing else, launches one trivial kernel, and touches no model files.
// A card that cannot do this is not a card this engine can use, and no engine arm will tell you
// that faster (a full start is a minute of loading 45 GB).
#include "cuda_runtime.h"
#include <cstdio>
#include <cstdlib>

__global__ void touch(float* p) { p[threadIdx.x] = threadIdx.x * 2.0f; }

int main(int argc, char** argv) {
    const int idx = argc > 1 ? std::atoi(argv[1]) : 0;
    std::printf("[dev %d] SetDevice\n", idx); std::fflush(stdout);
    const cudaError_t e0 = cudaSetDevice(idx);
    if (e0 != cudaSuccess) { std::printf("[dev %d] FAIL SetDevice: %s\n", idx, cudaGetErrorString(e0)); return 1; }

    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, idx);
    std::printf("[dev %d] %s SMs=%d pci=%02x:%02x.%x\n", idx, p.name, p.multiProcessorCount,
                p.pciBusID >> 8, p.pciBusID & 0xff, p.pciDeviceID & 0xff);
    std::fflush(stdout);

    float* d = nullptr;
    const cudaError_t e1 = cudaMalloc(&d, 4096);
    if (e1 != cudaSuccess) { std::printf("[dev %d] FAIL Malloc: %s\n", idx, cudaGetErrorString(e1)); return 1; }
    std::printf("[dev %d] Malloc ok\n", idx); std::fflush(stdout);

    touch<<<1, 32>>>(d);
    std::printf("[dev %d] kernel launched\n", idx); std::fflush(stdout);

    const cudaError_t e2 = cudaDeviceSynchronize();
    std::printf("[dev %d] Sync: %s\n", idx, cudaGetErrorString(e2)); std::fflush(stdout);
    if (e2 != cudaSuccess) return 1;

    float h[32]{};
    const cudaError_t e3 = cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
    std::printf("[dev %d] D2H: %s\n", idx, cudaGetErrorString(e3)); std::fflush(stdout);
    if (e3 != cudaSuccess) return 1;

    cudaFree(d);
    const bool good = h[0] == 0.0f && h[31] == 62.0f;
    std::printf("[dev %d] %s  (h[0]=%g h[31]=%g)\n", idx, good ? "OK" : "WRONG RESULT", h[0], h[31]);
    return good ? 0 : 2;
}
