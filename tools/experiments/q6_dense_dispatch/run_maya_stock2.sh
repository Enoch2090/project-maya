#!/bin/bash
# a second STOCK ABBA (the CPU-lane split left to its start-up timing): is the first stock ABBA's env split reproducible?
set -u
export MUSA_VISIBLE_DEVICES=2
export LD_LIBRARY_PATH=/usr/local/musa/lib:${LD_LIBRARY_PATH:-}
export MAYA_GLM_SPLIT=0
export MAYA_GLM_RAM_GB=160
export MAYA_GLM_NO_SPEC=1
export MAYA_GLM_NO_MTP=1
cd /root/autodl-tmp/project-maya || exit 1
D=tools/experiments/q6_dense_dispatch
M=/root/autodl-tmp/models/Maya-L/pack
TOK=154822,154824,154827,198,74198,279,10053,18745,304,825,11646,13,154828,198,154842
BIN=build-musa-q6-dense/maya
OUT=$D/maya_stock2.result
rm -f "$OUT"
run() {
  local tag=$1 gu=$2
  MAYA_GLM_Q6_DENSE_GU=$gu timeout 2400 "$BIN" --glm-pack "$M" --tokens "$TOK" --max-new 8 \
      --max-context 512 --expert-cache auto --glm-ram-resident --greedy > "$D/mayastock2_${tag}.log" 2>&1
  local rc=$?
  {
    echo "--- $tag (env=$gu) rc=$rc"
    grep -a 'CPU lane:' "$D/mayastock2_${tag}.log" | sed 's/.*expert/calib: expert/'
    grep -a '^T ' "$D/mayastock2_${tag}.log" | tr '\n' ' '
    echo
  } >> "$OUT"
}
run off 0
run on 1
run on2 1
run off2 0
echo STOCK2_DONE >> "$OUT"
