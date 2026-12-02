#!/bin/bash
# task-5, phase 2a (deterministic variant): Maya-L single GPU, env=0 vs env=1, greedy, same prompt, ABBA.
# The CPU lane's split is pinned (MAYA_GLM_CPU_PLAN / MAYA_GLM_CPU_RETIME=0): the engine calibrates that split from
# timings at start-up and re-times it while decoding, so two stock runs of the SAME binary can already differ (seen:
# 0.208 vs 0.167 ms an expert on the CPU).  With the split pinned the engine is deterministic; only the switch varies.
set -u
export MUSA_VISIBLE_DEVICES=2
export LD_LIBRARY_PATH=/usr/local/musa/lib:${LD_LIBRARY_PATH:-}
export MAYA_GLM_SPLIT=0
export MAYA_GLM_RAM_GB=160
export MAYA_GLM_NO_SPEC=1
export MAYA_GLM_NO_MTP=1
export MAYA_GLM_CPU_PLAN=011233455
export MAYA_GLM_CPU_RETIME=0
cd /root/autodl-tmp/project-maya || exit 1
D=tools/experiments/q6_dense_dispatch
M=/root/autodl-tmp/models/Maya-L/pack
TOK=154822,154824,154827,198,74198,279,10053,18745,304,825,11646,13,154828,198,154842
BIN=build-musa-q6-dense/maya
OUT=$D/maya_ab2.result
rm -f "$OUT"

run() {
  local tag=$1 gu=$2
  MAYA_GLM_Q6_DENSE_GU=$gu timeout 2400 "$BIN" --glm-pack "$M" --tokens "$TOK" --max-new 8 \
      --max-context 512 --expert-cache auto --glm-ram-resident --greedy > "$D/maya2_${tag}.log" 2>&1
  local rc=$?
  {
    echo "--- $tag (env=$gu) rc=$rc"
    grep -a '^T ' "$D/maya2_${tag}.log" | tr '\n' ' '
    echo
    grep -a 'q6 dense process totals' "$D/maya2_${tag}.log" | tail -1
  } >> "$OUT"
}

run off 0
run on 1
run on2 1
run off2 0
echo MAYA_AB2_DONE >> "$OUT"
