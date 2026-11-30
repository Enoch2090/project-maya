#!/bin/bash
# Build mv_shape_bench standalone against the already-built static libraries (no CMake edit, no rebuild of the engine).
# usage: bash tools/experiments/nonmoe8/build_bench.sh
set -eu
cd /root/autodl-tmp/project-maya
B=build-musa-q6-dense
export PATH=/usr/local/musa/bin:$PATH
/usr/local/musa/bin/mcc \
  -DSTRATA_USE_MUSA=1 -DSTRATA_MUSA_ARCHS='"mp_22"' -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_PREFILL_MMQ=1 \
  -DSTRATA_VERSION='"0.1.27"' -DSTRATA_HAS_WMMA=0 -DDS4_CUDA_PEER_AR=1 \
  -I include -I include/strata/musa_compat -I third_party/ggml -I /usr/local/musa/include \
  -include include/strata/musa_compat/cuda_runtime.h \
  -O3 -DNDEBUG -std=c++20 -fno-strict-aliasing \
  -x musa --cuda-gpu-arch=mp_22 \
  tools/experiments/nonmoe8/mv_shape_bench.cu -x none \
  -o tools/experiments/nonmoe8/mv_shape_bench \
  $B/libstrata_kernels.a $B/libstrata_kernels_cpu.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a \
  -lmusart -lmusa -lmublas -lm -lpthread
echo "BUILD=0"
