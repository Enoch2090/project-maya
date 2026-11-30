#!/bin/bash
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
for spec in off:0 on:1 off2:0 on2:1; do
  tag=${spec%%:*}; gu=${spec##*:}
  MAYA_GLM_Q6_DENSE_GU=$gu timeout 1500 build-musa-q6-dense/maya --glm-pack "$M" --tokens "$TOK" \
    --max-new 1 --max-context 512 --expert-cache auto --glm-ram-resident --greedy \
    --dump-logits "$D/logits_$tag.txt" > "$D/logits_$tag.log" 2>&1
  echo "$tag rc=$? $(grep -a '^T ' $D/logits_$tag.log | tr '\n' ' ')" >> "$D/logits_ab.result"
done
echo LOGITS_AB_DONE >> "$D/logits_ab.result"
