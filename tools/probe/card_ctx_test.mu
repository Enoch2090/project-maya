#include "cuda_runtime.h"
#include <cstdio>
__global__ void k(float* p){ p[threadIdx.x] = threadIdx.x*2.0f; }
int main(){ cudaSetDevice(0); float* d=nullptr;
  if (cudaMalloc(&d, 4096)!=cudaSuccess){printf("malloc FAIL %s\n",cudaGetErrorString(cudaGetLastError()));return 1;}
  k<<<1,32>>>(d); if(cudaDeviceSynchronize()!=cudaSuccess){printf("sync FAIL\n");return 1;}
  float h[32]; cudaMemcpy(h,d,128,cudaMemcpyDeviceToHost);
  printf("OK %.1f %.1f\n", h[0], h[31]); return 0; }
