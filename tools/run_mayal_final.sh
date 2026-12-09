#!/bin/bash
# Maya-L on 4x MTT S4000 (48 GB each, MUSA 5.2.0, mp_22).
#
# Usage:
#   tools/run_mayal_final.sh [extra maya flags...] < prompt.txt
#
# MAYA_L_PACK overrides the pack directory. MUSA_VISIBLE_DEVICES overrides the cards.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"

export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/musa/lib}"

# Repeatability
export MAYA_GLM_REPEATABLE="${MAYA_GLM_REPEATABLE:-1}"
export MAYA_GLM_FIXED_MOVES="${MAYA_GLM_FIXED_MOVES:-4}"
export MAYA_GLM_LANE_STEPS="${MAYA_GLM_LANE_STEPS:-1}"

# Speculative decode & pipeline settings
export MAYA_GLM_SPEC_HEAD="${MAYA_GLM_SPEC_HEAD:-3}"
export MAYA_GLM_SPEC_PIPE="${MAYA_GLM_SPEC_PIPE:-1}"
export MAYA_GLM_SPEC_SCR_RING="${MAYA_GLM_SPEC_SCR_RING:-2}"
export MAYA_GLM_SPEC_HOP="${MAYA_GLM_SPEC_HOP:-4}"
export MAYA_GLM_SPEC_HEAD_RING="${MAYA_GLM_SPEC_HEAD_RING:-4}"
export MAYA_GLM_SPEC_BOUNDARY_N="${MAYA_GLM_SPEC_BOUNDARY_N:-1000}"
export MAYA_GLM_NGRAM_DRAFT="${MAYA_GLM_NGRAM_DRAFT:-0}"

# Decode kernels: split hc3, lossless 16B-aligned Q6_U8_288 dense weights,
# in-place IQ3_S->EXP4 with 2550 MiB VRAM safety reserve, and on-device
# all-resident MoE routing (no PCIe ring / __threadfence_system() per layer).
export MAYA_GLM_HC_SPLIT="${MAYA_GLM_HC_SPLIT:-1}"
export MAYA_GLM_Q6_MERGED="${MAYA_GLM_Q6_MERGED:-1}"
export MAYA_GLM_Q6_U8="${MAYA_GLM_Q6_U8:-1}"
export MAYA_GLM_Q6_U8_SKIP_HEAD="${MAYA_GLM_Q6_U8_SKIP_HEAD:-0}"
export MAYA_GLM_EXP4_RESERVE_MB="${MAYA_GLM_EXP4_RESERVE_MB:-256}"
export MAYA_GLM_KDA_PREP_FAST="${MAYA_GLM_KDA_PREP_FAST:-1}"
export MAYA_GLM_MV_SHAPE="${MAYA_GLM_MV_SHAPE:-2,1,4,-1}"
export MAYA_GLM_ROUTE_RESIDENT="${MAYA_GLM_ROUTE_RESIDENT:-1}"
export MAYA_GLM_KDA_FUSED="${MAYA_GLM_KDA_FUSED:-1}"
export MAYA_GLM_DOWN_FAST="${MAYA_GLM_DOWN_FAST:-1}"
export MAYA_GLM_DSA_FAST="${MAYA_GLM_DSA_FAST:-1}"
export MAYA_GLM_MLA_WMMA="${MAYA_GLM_MLA_WMMA:-1}"

# Prefill kernels: wide dequant CTAs, band-packed merged GEMMs, BF16 TC
# KDA/DSA projections, DSA indexer score TC (deadlock fixed), and DSA sub-batch
# 2048 + compact MoE scratch to save ~1.17 GB/GPU of prefill borrow.
export MAYA_GLM_DEQ_FAST="${MAYA_GLM_DEQ_FAST:-1}"
export MAYA_GLM_PREFILL_BAND_PACK="${MAYA_GLM_PREFILL_BAND_PACK:-1}"
export MAYA_GLM_PREFILL_BAND_P="${MAYA_GLM_PREFILL_BAND_P:-12}"
export MAYA_GLM_PREFILL_ROW_CAP="${MAYA_GLM_PREFILL_ROW_CAP:-2048}"
export MAYA_GLM_PF_BF16_TC="${MAYA_GLM_PF_BF16_TC:-1}"
export MAYA_GLM_DSA_SCORE_TC="${MAYA_GLM_DSA_SCORE_TC:-1}"
export MAYA_GLM_PREFILL_DSA_SUB="${MAYA_GLM_PREFILL_DSA_SUB:-1536}"
export MAYA_GLM_KDA_FAST="${MAYA_GLM_KDA_FAST:-2}"

# Layer split 13,24,35 places 10/11/11/11 MoE layers (including blk.45 MTP)
# across CUDA0..3 so all four cards form complete 100%-resident expert pools
# with zero RAM-tier misses and CPU lane off (no startup calibration variance).
MAYA=("$root/build-musa/maya" --serve
  --glm-pack "${MAYA_L_PACK:-/root/autodl-tmp/models/Maya-L/pack}"
  --max-context 131072
  --expert-cache auto --prefill 5504 --kv-streaming off
  --layer-split 13,24,35
  --prompt-cache 0)

exec "${MAYA[@]}" "$@"
