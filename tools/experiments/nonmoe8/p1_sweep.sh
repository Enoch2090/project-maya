#!/bin/bash
# P1: which group limits a round of the pipelined spec decode, then whether moving the split boundary or the
# head-part count helps.  One engine run per arm; all arms use the same binary (the frozen 16:05 one), the same
# prompt ids and the same flags, so arms are comparable.
#
#   bash tools/experiments/nonmoe8/p1_sweep.sh <arm>
# arms: ledger32k base8k tail_light8k head_light8k h3_8k h5_8k bnd2_8k bnd4_8k bnd8_8k bnd16_8k bnd8_32k
#
# Ledger arm: MAYA_GLM_PROF=1 + MAYA_GLM_R63_STAGE=1 (slower, for the per-card MB/ms table only).
# Head group = the first MAYA_GLM_SPEC_HEAD parts (unset on glm-dsa = the split search's priced head, else n/2 = 4).
# Tail group = the rest; its last part carries the NextN block and the two output heads.
set -u
ARM=${1:?usage: p1_sweep.sh <arm>}
cd /root/autodl-tmp/project-maya || exit 1
BIN=tools/experiments/nonmoe8/maya-r63
PACK=/root/autodl-tmp/models/Maya-L/pack
OUT=/tmp/nonmoe8
mkdir -p "$OUT"
export MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export LD_LIBRARY_PATH=/usr/local/musa/lib:${LD_LIBRARY_PATH:-}
export MAYA_GLM_REPEATABLE=1 MAYA_GLM_LANE_STEPS=0 MAYA_GLM_FIXED_MOVES=0
export MAYA_GLM_CPU_CAL=/tmp/exp8/cpu_cal.txt
SPLIT=auto; CMDS=$OUT/gen_8k_256.txt; EXTRA=()
case "$ARM" in
  ledger32k)    CMDS=$OUT/gen_32k_256.txt; EXTRA=(env MAYA_GLM_PROF=1 MAYA_GLM_R63_STAGE=1) ;;
  base8k)       ;;
  tail_light8k) SPLIT=6,12,18,25,31,36,41 ;;   # head group [0,25), tail [25,45): the tail loses a layer
  head_light8k) SPLIT=6,12,18,23,29,35,40 ;;   # head group [0,23), tail [23,45): the head loses a layer
  h3_8k)        EXTRA=(env MAYA_GLM_SPEC_HEAD=3) ;;
  h5_8k)        EXTRA=(env MAYA_GLM_SPEC_HEAD=5) ;;
  # the pipelining arms: the spec path's boundary (a full stream sync + the pool table update) runs once every N
  # positions instead of every position.  With every expert resident nothing migrates in between, so the arithmetic
  # is unchanged (the corner case below says so in its own words: "the pool holds 99.5% of the routes"), and what
  # changes is that the host may enqueue the next position while this one still runs.
  bnd2_8k)      EXTRA=(env MAYA_GLM_SPEC_BOUNDARY_N=2) ;;
  bnd4_8k)      EXTRA=(env MAYA_GLM_SPEC_BOUNDARY_N=4) ;;
  bnd8_8k)      EXTRA=(env MAYA_GLM_SPEC_BOUNDARY_N=8) ;;
  bnd16_8k)     EXTRA=(env MAYA_GLM_SPEC_BOUNDARY_N=16) ;;
  bnd8_32k)     CMDS=$OUT/gen_32k_256.txt; EXTRA=(env MAYA_GLM_SPEC_BOUNDARY_N=8) ;;
  base_32k)     CMDS=$OUT/gen_32k_256.txt ;;
  # The 19 ms decomposition: MAYA_GLM_SPEC_PROF prints, at teardown, the 6 host phases of a step AND one line per
  # card with its own sub-timers (sync / boundary / embed / enqueue layers) plus "DEVICE token" and "gap before".
  # No code change, no GPU profiler: only host clocks.  Read the two line groups out of the log.
  prof_32k)     CMDS=$OUT/gen_32k_256.txt; EXTRA=(env MAYA_GLM_SPEC_PROF=1) ;;
  # R49's two: SCR_RING is a DEPTH (default 1 = off, so =1 is still off); PIPE only makes sense with RING>=2,
  # and R49 warns a ring slot 0 that does not alias the original buffer is a segfault - so test ring=2 alone first,
  # then ring=2 + pipe=1 together (the combination R49 actually measured).
  ring2_32k)    CMDS=$OUT/gen_32k_256.txt; EXTRA=(env MAYA_GLM_SPEC_SCR_RING=2) ;;
  pipe_32k)     CMDS=$OUT/gen_32k_256.txt; EXTRA=(env MAYA_GLM_SPEC_SCR_RING=2 MAYA_GLM_SPEC_PIPE=1) ;;
  pipeonly_32k) CMDS=$OUT/gen_32k_256.txt; EXTRA=(env MAYA_GLM_SPEC_PIPE=1) ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
LOG=$OUT/p1_${ARM}.log
{
  echo "=== ARM $ARM split=$SPLIT cmds=$CMDS md5=$(md5sum $BIN | cut -d' ' -f1) date=$(date -Is) extra=${EXTRA[*]:-} ==="
  "${EXTRA[@]}" ./$BIN --serve --glm-pack "$PACK" --max-context 131072 --expert-cache auto --prefill auto \
    --kv-streaming off --layer-split "$SPLIT" --prompt-cache 0 < "$CMDS" 2>&1
  echo "=== EXIT=$? $(date -Is) ==="
} > "$LOG"
{
  echo "=== $ARM split=$SPLIT ==="
  grep -E "glm split: layers" "$LOG" | tail -1
  grep -E "^DONE" "$LOG" | tail -1
  grep -E "^glm stat: decode" "$LOG" | tail -1
  grep -E "^glm fast gemv ledger" "$LOG"
  grep -E "^glm spec: [0-9]+ of" "$LOG" | tail -1
  echo "token stream md5: $(grep '^T ' "$LOG" | md5sum | cut -d' ' -f1) ($(grep -c '^T ' "$LOG") T lines)"
  grep -E "^glm spec prof" "$LOG"
} >> "$OUT/p1_summary.txt"
cat "$OUT/p1_summary.txt"
