#!/bin/bash
# Maya-L on 4x MTT S4000: the configuration the numbers in docs/musa/MAYA_L_PERF.md rest on.
#
#   prefill  897-913 tok/s on a 32K natural-text prompt (898.41 on the delivered split)
#   decode   19.65-19.67 tok/s on a real chat answer, after the start-up gate below
#
# Measured on a chat-formatted prompt. A bare run of token ids makes the model degenerate into
# repeating and every decode number measured that way is an artefact of the prompt.
#
# Each change is a separate effect, measured against the engine default. They do not add up.
#
#   decode, on a real chat answer, 4096 output, paired within one branch:
#     MAYA_GLM_HC_SPLIT=1         hc3's 32-block spin barrier split into two kernels     +4.58%
#     MAYA_GLM_Q6_MERGED=1        Q6_K GEMV: one 32-bit load, not two 16-bit halves      +2.80%
#     MAYA_GLM_KDA_PREP_FAST=1    kda_prep: head_dim as a compile-time 128, unrolled      +0.21%
#     MAYA_GLM_MV_SHAPE=2,1,4,-1  dense GEMVs: 4 waves a block, not the APU's 8          +0.14%
#
#   prefill, 32K prompt:
#     MAYA_GLM_DEQ_FAST=1         dequantise CTAs widened (IQ3_S, IQ4_XS, Q5_K)         +10.04%
#     MAYA_GLM_PREFILL_BAND_PACK=1 one GEMM call carries 14 row panels, not 2.4           +6.99%
#     --layer-split 12,23,34      the four-card prefill chain is more even               +5.9%
#     --prefill 5120              a smaller chunk, a thinner fill                        +1.57%
#     MAYA_GLM_PREFILL_ROW_CAP=2048  2048-row staging cap, >512-row experts join merged  +0.37%
#
# Usage:
#   tools/run_mayal_final.sh < prompt.txt
#
# MAYA_L_PACK overrides the pack directory. MUSA_VISIBLE_DEVICES overrides the cards.
# MAYA_L_NO_GATE=1 skips the start-up gate (the answer then has a 50% chance of being the
# degenerate branch - see "A long chat answer has two branches" in the perf page).
set -u
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"

export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/musa/lib}"

# Repeatability. The engine protects this with two switches that the launcher used to override
# with `=0`; that is what let half of all runs land on a different branch. Restore them.
export MAYA_GLM_REPEATABLE=1
export MAYA_GLM_FIXED_MOVES=4
export MAYA_GLM_LANE_STEPS=1

# decode: three parts on the head side, one on the tail (the default is n/2 = 2 + 2).
# Measured 19.65 -> 19.90 at 512 output and 19.33 -> 19.63 at 1024, both arms bit identical
# to the default's token stream on the 512 arm; the split stays 12,23,34 (11,22,33 measures 17.97).
export MAYA_GLM_SPEC_HEAD=3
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
# NOT in the delivery: MAYA_GLM_NGRAM_DRAFT=1 measured -0.73% on a real chat prompt. It is worth
# +23.7% only when the output degenerates into a repeat cycle.
export MAYA_GLM_NGRAM_DRAFT=0
# prefill +0.37%: a 2048-row staging cap puts the >512-row experts on the merged GEMM path
export MAYA_GLM_PREFILL_ROW_CAP=2048
# prefill +0.90%: the KDA/DSA projections as BF16 tensor-core buBLAS GEMMs (paired on one 32K prompt,
# same binary: 33.55 -> 33.18 s of chunk wall, every card down 0.2-0.3 s)
export MAYA_GLM_PF_BF16_TC=1

MAYA=("$root/build-musa/maya" --serve
  --glm-pack "${MAYA_L_PACK:-/root/autodl-tmp/models/Maya-L/pack}"
  --max-context 131072
  --expert-cache auto --prefill 5120 --kv-streaming off
  --layer-split 12,23,34
  --prompt-cache 0)

# The start-up gate. About 20 s into the load the engine prints
#   glm fast: CUDA3 CPU lane: ... an expert 0.166 ms ...
# and that calibration decides whether the whole answer lands on the clean branch or the
# degenerate one: below about 0.13 ms the run degrades (17.8-18.4 tok/s against 19.6). It is a
# coin toss per start, so read the value and restart when it lands on the fast side. A rejected
# start costs 20-25 s; a degenerate answer costs 9% of decode for its whole length.
# 0.12, not 0.13: the calibration is an absolute ms of the CPU lane, so it belongs to the CPU the
# campaign ran on.  This instance calibrates 0.125 every start (8 of 8) and 0.13 therefore refuses to
# start at all, while the runs it does start measure 22.5-24.6 tok/s, not the 17.8-18.4 the gate guards
# against.  Re-tune it on a new machine rather than trusting the number.
GATE_MAX="${MAYA_L_GATE_MS:-0.12}"
GATE_TRIES="${MAYA_L_GATE_TRIES:-8}"

if [ "${MAYA_L_NO_GATE:-0}" = "1" ]; then
  exec "${MAYA[@]}"
fi

# the engine's own output, kept (not a mktemp): a run is read after it finishes, and the trap
# that deleted it is why the numbers could not be checked against the log afterwards.
log=/tmp/mayal_gate_last.log
# POSIX: a non-interactive shell gives an asynchronous list /dev/null on stdin, so the prompt the
# caller piped in would never reach a backgrounded engine - each attempt read EOF and exited right
# after READY.  Keep the prompt in a file and feed every attempt from it.
prompt="$(mktemp -t mayal_prompt.XXXXXX)"
trap 'rm -f "$prompt"' EXIT
cat > "$prompt"
for try in $(seq 1 "$GATE_TRIES"); do
  "${MAYA[@]}" "$@" <"$prompt" >"$log" 2>&1 &
  pid=$!
  # Wait for the calibration line (about 20 s), then decide.
  cal=""
  for _ in $(seq 1 120); do
    sleep 0.5
    kill -0 "$pid" 2>/dev/null || break
    cal="$(sed -n 's/.*an expert \([0-9][0-9]*\.[0-9]*\) ms.*/\1/p' "$log" | head -1)"
    [ -n "$cal" ] && break
  done
  if [ -n "$cal" ] && awk -v c="$cal" -v m="$GATE_MAX" 'BEGIN{exit !(c < m)}'; then
    kill -9 "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
    # Let the driver release the cards before the next attempt.
    for _ in $(seq 1 30); do
      sleep 0.5
      busy=$(mthreads-gmi 2>/dev/null | grep -c '0MiB(49152MiB)')
      [ "$busy" = "4" ] && break
    done
    echo "run_mayal_final: start $try calibrated $cal ms (< $GATE_MAX), restarting" >&2
    continue
  fi
  wait "$pid"
  exit $?
done
echo "run_mayal_final: no start in $GATE_TRIES attempts calibrated at or above $GATE_MAX ms;" >&2
echo "run_mayal_final: pass MAYA_L_NO_GATE=1 to accept the degenerate branch, or raise MAYA_L_GATE_MS." >&2
exit 1
