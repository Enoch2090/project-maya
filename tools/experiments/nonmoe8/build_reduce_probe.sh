#!/bin/bash
# Build the collectives probe standalone (pure CUDA-API, no engine libraries needed).
set -eu
cd /root/autodl-tmp/project-maya
export PATH=/usr/local/musa/bin:$PATH
/usr/local/musa/bin/mcc -DSTRATA_USE_MUSA=1 \
  -I include/strata/musa_compat -I /usr/local/musa/include \
  -include include/strata/musa_compat/cuda_runtime.h \
  -O3 -DNDEBUG -std=c++20 -x musa --cuda-gpu-arch=mp_22 \
  tools/experiments/nonmoe8/reduce_probe.cu -o tools/experiments/nonmoe8/reduce_probe \
  -lmusart -lmusa -lm -lpthread
echo BUILD=0
