#!/bin/bash
# Maya-L on 4x MTT S4000: the configuration every number in docs/musa/MAYA_L_PERF.md was
# measured on. 32K context and 32K output, one request, no profiling:
#
#   decode  20.31 tok/s
#   prefill 960 tok/s
#
# Each change is a separate effect, measured against the engine default; they do not add up
# into one number. Every one is bit identical (the token md5 is unchanged on 16K, 32K and the
# delivered arm).
#
#   decode  18.81 -> 20.5 (+9%): 32K output, on a long-period cycle
#     MAYA_GLM_HC_SPLIT=1         hc3's 32-block spin barrier split into two kernels     +3.88%
#     MAYA_GLM_Q6_MERGED=1        Q6_K GEMV: one 32-bit load, not two 16-bit halves      +2.53%
#     MAYA_GLM_KDA_PREP_FAST=1    kda_prep: head_dim as a compile-time 128, loops unrolled +0.235%
#     MAYA_GLM_MV_SHAPE=2,1,4,-1  dense GEMVs: 4 waves a block, not the APU's 8          +0.22%
#     MAYA_GLM_SPEC_BOUNDARY_N=8  the spec boundary runs every 8 positions              +0.5%
#
#   prefill 780.6 -> 960 (+23.0%)
#     MAYA_GLM_DEQ_FAST=1         dequantise CTAs widened (IQ3_S, IQ4_XS, Q5_K)         +10.04%
#     MAYA_GLM_PREFILL_BAND_PACK=1 one GEMM call carries 14 row panels, not 2.4           +6.99%
#     --layer-split 12,23,34      the four-card prefill chain is more even               +5.9%
#     --prefill 5120              a smaller chunk, a thinner fill (the optimum moved)    +4.49%
#     MAYA_GLM_PREFILL_ROW_CAP=2048  2048-row staging cap, >512-row experts join the merged path +0.63%
#
# Usage:
#   tools/run_mayal_final.sh < prompt.txt
#
# MAYA_L_PACK overrides the pack directory (default /root/autodl-tmp/models/Maya-L/pack).
# MUSA_VISIBLE_DEVICES overrides the four cards.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"

export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/musa/lib}"
# The same text must route the same way both runs, or the token streams cannot be compared.
export MAYA_GLM_REPEATABLE=1
export MAYA_GLM_FIXED_MOVES=0
export MAYA_GLM_LANE_STEPS=0
# decode: the spec boundary runs every 8 positions rather than every one
export MAYA_GLM_SPEC_BOUNDARY_N=8
# decode: hc3 as two kernels (phase 1 and the tail) instead of one with a grid barrier
export MAYA_GLM_HC_SPLIT=1
# prefill: the dequantise kernels take four warps a CTA and write 16 bytes a lane
export MAYA_GLM_DEQ_FAST=1
# prefill: the merged expert GEMM packs 14 row panels into one call
export MAYA_GLM_PREFILL_BAND_PACK=1
# decode: the Q6_K GEMV reads one 32-bit word instead of two 16-bit halves
export MAYA_GLM_Q6_MERGED=1
# decode: kda_prep unrolls its loads by taking head_dim as a compile-time 128
export MAYA_GLM_KDA_PREP_FAST=1
# decode: four waves a block for the dense GEMVs (re-swept on MUSA; 8 came from an APU sweep)
export MAYA_GLM_MV_SHAPE=2,1,4,-1
# NOT in the delivery: MAYA_GLM_NGRAM_DRAFT=1 measured -0.73% on a real chat prompt
# (19.225 -> 19.085 over two runs each). It is worth +23.7% only when the output
# degenerates into a repeat cycle, which a properly formatted chat prompt does not.
export MAYA_GLM_NGRAM_DRAFT=0
# prefill +0.63%: a 2048-row staging cap puts the >512-row experts on the merged
# GEMM path instead of the single-expert one (2048 is the sweep's peak; 4096 collapses)
export MAYA_GLM_PREFILL_ROW_CAP=2048

exec "$root/build-musa/maya" --serve \
  --glm-pack "${MAYA_L_PACK:-/root/autodl-tmp/models/Maya-L/pack}" \
  --max-context 131072 \
  --expert-cache auto --prefill 5120 --kv-streaming off \
  --layer-split 12,23,34 \
  --prompt-cache 0
