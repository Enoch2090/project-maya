#!/bin/bash
# task-5, phase 2a: Maya-L single GPU, env=0 vs env=1, greedy, same prompt, ABBA.
#
# Maya-L's routed experts are IQ3_S (type 21, every MoE layer; pack/native_experts.txt), so the Q6 dense entry must
# fall back on FORMAT before anything else.  This run therefore proves the no-regression claim only: the IQ3_S output
# is identical with the switch on, and the counters say why the entry did not run (requested > 0, taken = 0, format > 0,
# every other fallback 0).  It is NOT a run of the new path on a real model.
set -u
export MUSA_VISIBLE_DEVICES=2
export LD_LIBRARY_PATH=/usr/local/musa/lib:${LD_LIBRARY_PATH:-}
export MAYA_GLM_SPLIT=0            # one card
export MAYA_GLM_RAM_GB=160        # hold every expert the VRAM pool does not (the resident check wanted more than 120)
export MAYA_GLM_NO_SPEC=1
export MAYA_GLM_NO_MTP=1
cd /root/autodl-tmp/project-maya || exit 1
D=tools/experiments/q6_dense_dispatch
M=/root/autodl-tmp/models/Maya-L/pack
TOK=154822,154824,154827,198,74198,279,10053,18745,304,825,11646,13,154828,198,154842
BIN=build-musa-q6-dense/maya
OUT=$D/maya_ab.result
rm -f "$OUT"

run() {
  local tag=$1 gu=$2
  MAYA_GLM_Q6_DENSE_GU=$gu timeout 2400 "$BIN" --glm-pack "$M" --tokens "$TOK" --max-new 4 \
      --max-context 512 --expert-cache auto --glm-ram-resident --greedy > "$D/maya_${tag}.log" 2>&1
  local rc=$?
  {
    echo "--- $tag (env=$gu) rc=$rc"
    grep -a '^T ' "$D/maya_${tag}.log" | tr '\n' ' '
    echo
    grep -a 'q6 dense process totals' "$D/maya_${tag}.log" | tail -1
  } >> "$OUT"
}

run off 0
run on 1
run on2 1
run off2 0
echo MAYA_AB_DONE >> "$OUT"
