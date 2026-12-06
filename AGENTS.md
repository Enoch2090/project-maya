# Working in this repository

This is a llama.cpp fork with `strata`, a second engine (`maya`) that runs GLM-5.3-Flash on MUSA,
ROCm, Metal and CUDA. Most of this file is about `maya`, because that is where the work is.

Read [`docs/README.md`](docs/README.md) first — it indexes everything. The engine's settings manual
is [`docs/SETTINGS.md`](docs/SETTINGS.md); the MUSA measurements are in [`docs/musa/`](docs/musa/) and
the campaign log in [`docs/musa/perf/ROUNDS.md`](docs/musa/perf/ROUNDS.md).

## Building and running

```bash
ninja -C build-musa -j32 maya          # the MUSA build (~5 min from cold, 1-6 min warm)
./build-musa/maya --help               # flags; the env vars are all MAYA_* (docs/SETTINGS.md)
```

`maya.sh` (repository root) sets up and launches; `tools/run_mayal_final.sh` is the measured
Maya-L delivery configuration and the place to start any reproduction.

**A local build is not a delivery.** Several `MAYA_GLM_*` switches default to off and are only worth
turning on with measurements behind them; the delivery config is the set that paid.

## What this project optimises for: ONE user, latency

**The owner's goal is single-user latency. It is not aggregate throughput, and it is not
requests-per-second.** He has said so repeatedly and the point has been missed repeatedly, so it goes
first here.

- **The number that matters is the tok/s one conversation sees, and the seconds it waits for its own
  answer.** Nothing else is a result.
- **Do not report, and do not spend GPU time measuring, aggregate throughput across concurrent
  conversations.** `--serve --parallel N` raises aggregate tokens/s (1.60x at four conversations) and
  **that is worthless here** - one user does not run four conversations. If a change only helps many
  conversations at once, it is not a change for this project; mention it in one line at most and move
  on. Do not build a table, do not sweep N, do not write it up as an achievement.
- **A result stated as "aggregate tok/s" or "efficiency against N conversations" is a non-answer.** The
  owner reads it as evasion.
- **Prefill and decode are both single-request latency.** A prompt's prefill time and one answer's
  decode tok/s, with the prompt and the output length stated.

**The single-conversation decoding wall, and why it is the wall**: per step 51 ms, of which each card
computes **19 ms** and waits **23.6 ms** (`wait tail token 40.16 | draft 3.05 | enqueue head 5.92 |
enqueue tail 1.68` per step; `DEVICE token 19.08 ms` inside `gap before 23.59 ms`). That wait is `h` in
`wall = (ΣBUSY + h)/2`, the price of a two-deep pipeline paid once a token. **Every arm that tried to
density the compute instead measured negative** - raising GEMV occupancy 23% → 31% (nothing), halving
the gate/up block (−11%), KDA graphs (−5.5%), expert prefetch (−6.4%), routing lookahead (−2.7%). The
remaining lever is to make one round produce more than one accepted token.

## Measuring: the rules that were learned the hard way

**A long chat answer has two branches, and the branch difference is 9% of decode - larger than most
changes worth measuring.** Three consecutive runs of the delivered configuration on the same chat prompt
gave 19.57 / 19.55 / **17.93** tok/s; the first two are bit-identical, the third diverged at **token 47**.
The cause is the CPU-lane accumulation order during pool refill: a near-tie at token 49 flips
differently. Branch B drifts into a self-referential degenerate tail, so it reads 79% acceptance against
90%. **Fingerprint before pairing: distinct ids 831 and acceptance 90.08% identify branch A.** Two runs
on one branch are bit-identical and 0.01% apart, so a single pair suffices.

**`MAYA_GLM_HC_SPLIT` is on if the variable merely exists** - `HC_SPLIT=0` does not disable it, it must be
left unset. Every control arm that used `=0` was running with the split on. `DEQ_FAST`, `BAND_PACK`,
`Q6_MERGED` and `KDA_PREP_FAST` parse with `atoi` and do accept `=0`.

**And format the prompt as chat.** A bare run of token ids (`GEN N temperature=0 100,8019,...`) gives the
model nothing to answer and it degenerates into repeating with a period of 3 or 103 - every decode number
measured that way is an artefact of the prompt, not of the engine. Use
`[gMASK]<sop><|system|>...<|user|>...<|assistant|>`; `tools/strata_tokenizer.py` encodes text to ids and
`pack/tokenizer/chat_template.jinja` has the format. A normal answer reads 79-90% acceptance and
17.8-19.2 tok/s; **acceptance above 95% means the output is repeating.**

**A performance claim needs an ABBA, not a run.** Interleave the two arms (A B B A), four pairs,
eight arms, and report the spread. A single run is a rumour: the 876 tok/s prefill that looked like
+8% was 865.10 under ABBA. This machine's run-to-run spread on prefill is 0.04-0.1%; a claim inside
that is not a claim.

**Never profile while measuring speed.** `MAYA_GLM_PROF` makes the stream 25% slower and the wall 11%
slower, and it moves the *wall* far more than the stream — which is how several "we optimised X" rounds
went sideways. Profile to explain a number you already have, never to produce it.

**The denominator must be the same shape, format and card as the thing you are measuring.** Three
denominator errors cost whole rounds:
- "pure read is 340 GB/s" — a flat 1-2 GB read on this card is **745-752 GB/s**; 340 was a 57.7 MB
  working set.
- "dsa_attn reaches 2% of F32 peak" — that counted one of its two GEMMs; two-phase it is **43%**.
- "a 256-row panel at 45% utilisation wastes half the cost" — inside one panel **the row count is
  free** (M=128 / 227 / 256 measure 14.535 / 14.707 / 14.693 ms).
- The four-card stage table cannot serve as the chain sum: under profiling it reads 102.41 ms, so
  `/2 = 51.2` — **larger than the wall it is meant to explain.** Use `MAYA_GLM_SPEC_GAP` instead.

**A default measured on one platform is not a default on another.** `wpb=8` for the dense GEMVs came
from a Radeon 8065S APU sweep; re-swept on MUSA, 4 is worth +0.22%.

**"This is near its ceiling" needs a number, and it is usually the wrong ceiling.** Ask "what does the
subsystem cost *per*, and what is that unit priced at" — the campaign's wins all came from changing the
unit: a wave of 3.5 panels for prefill's merged GEMM, a row for the decode GEMV (19.15 ns a row for
IQ3_S against 15.38 ns for Q6_K — 1.9x the bytes for 1.25x the cost), a spin barrier for `hc3`, a
runtime `head_dim` for `kda_prep`.

## Bit identity is the safety net

Every delivered change is bit identical: the token md5 must not move. That is what lets a change be
judged on speed alone instead of on "did the arithmetic change". The baselines:

| run | md5 |
|---|---|
| 16K prompt, 256 out, `MAYA_GLM_LOOP_THINK=0 MAYA_GLM_LOOP_ANSWER=0` | `448d3cf7fcc75d2e95d38e4ef06627b9` |
| 32K prompt, 256 out, `--eos-ids 99999999` (same loop vars) | `297f8d5ae7f2f6dfe6068f9acaeb4c3c` |
| 32K prompt, natural stop, `tools/run_mayal_final.sh` | `00dd6a7bb006dc3802980f67169f3c37` (11 tokens) |

**The 32K/256 arm needs `--eos-ids 99999999`**, or it stops at 11 tokens and hands you the delivery arm's
md5 instead.

`MAYA_GLM_DEQ_CHECK=1` compares the dequantise kernels elementwise; it must report `0 bad`.

## Traps that have already cost time

- **`--prefill 6144` and `--prefill 5120` produce different token streams** (different FP16 tiling, so
  different rounding, so occasionally a different token at temperature 0). A changed md5 across chunk
  sizes is expected, not a bug. Compare like with like.
- **`--layer-split`: keep every card that owns an expert pool at eleven MoE layers or fewer.** Twelve
  MoE layers on one card doubles that card per-layer cost (2.0 -> 3.7 ms) and takes **29% off decode
  and 25% off prefill**, with `vram_hit 100%` and no paging - so the reflex of checking residency finds
  nothing. The delivered `12,23,34` is already on the right side (9 / 11 / 11 / 11 MoE; CUDA0 three
  dense layers do not count). Rearranging the same layers does not move the wall otherwise - the
  invariant is `wall = (sum BUSY + h) / 2` - but tripping this cliff changes sum BUSY itself. The
  trigger may be the layer count or the pool crossing ~44 GB; not separated. **`auto` is not tuned for
  this machine:** it resolves to `12,24,36` here and costs 29% of decode against the delivered split.
- **PROF's stage ledger is not free, and `MAYA_GLM_R63_STAGE=1` much less so** (28.49 against 24.88 ms
  for the same configuration). And a MUSA event pair carries about 80 µs; wrapping nine launches in one
  invents ~11 µs a launch.
- **`moe_route`'s 0.986 ms is not its kernel** — the routing kernel is 1825 cycles; the interval is
  fetch, wait and host.
- **`__match_any_sync` is unusable on MUSA** (355 µs a call). Ballot works.
- **MUSAs physical warp is 128 threads.** Code written for 32-lane substreams inside a 256-thread block
  must account for it (this was a real correctness bug in `MAYA_PF_WMMA`).

## The same three steps have destroyed a machine twice

**Both times: something wedged inside the engine, I `SIGKILL`'d it, and I started the next arm 5-25 s
later on cards that had not drained.** First machine (`blaz5eh0g2`): `--expert-cache 350` shrank the pool
and the watchdog stopped the run, leaving 45.8/46.1/46.2 GB on cards 1-3 with no process listed and
`mthreads-gmi -r` unable to free it - that instance was abandoned. Second machine (`p5m4fn65fq`): an
out-of-bounds write in `moe_gate_up_exp4_kernel` gave `-nan`, and card 3 has been unable to create a MUSA
context since, through an instance restart.

**So the rule is not "don't write that bug"** - a kernel change can wedge a process again tomorrow. It is
that **a wedged four-card process ends the session's use of the cards until they are proven drained.**
`SIGTERM`, wait, poll `mthreads-gmi` for four idle cards, and if one does not come back, stop and report
it. Never `kill -9` and retry in a loop.

## A bad kernel wedged a card, and `kill -9` made it permanent

**On 2026-12-06 I wrote `moe_gate_up_exp4_kernel` with an out-of-bounds device write** (the block's q8_1
store started at `hq + ei*(n_ff/32) + chunk` with `chunk` in 0..63, so at `chunk = 63` it wrote 31 slots
past a 64-slot expert and into the next one's rows). It produced `decode=-nan`; the watchdog stopped the
engine; **and every four-card start after it hung on card 3, including after a full instance restart.**
`docs/musa/GPU_DAMAGE.md` has the account.

**The lesson is not only "check the index". It is that a wedged four-card process must not be
`kill -9`'d and then followed by another arm.** 200 engine starts that day, most ending in
`pkill -9 -f "maya --serve"` with 5-25 s before the next, is what turned one bad kernel into a card that
cannot create a context. **Before writing to a device buffer, compute its last written byte and compare it
with the allocation** - especially in a kernel that runs across a split, where an overrun lands in another
card's live pass.

## Stopping the engine: never `kill -9`, and always confirm the cards drained

`docs/musa/GPU_DAMAGE.md` has the evidence; this is the rule.**

`--serve` holds a 45 GB expert pool across four cards. `SIGKILL` gives the driver no chance to tear the
context down - the engine's own teardown (two stream synchronises, the pool freed) never runs, and the
driver is left to notice by itself. A card that reaches this state looks perfect (`0 MiB` used, `0%`,
normal temperature, no processes) and **cannot create a MUSA context at all**: the nine-line probe in
`GPU_DAMAGE.md` prints `OK` on three cards and hangs on that one, and an instance restart does not clear
it.

    kill -TERM <pid>       # let it run its own teardown
    sleep 20
    mthreads-gmi           # every card must read 0MiB(49152MiB)
    # still alive after that? kill -9 and then stop using the cards for a while

**And do not start the next run until all four cards read `0MiB(49152MiB)` with no `maya`/`probe`
process.** 5-25 s is not enough for that pool to come back; 30 s is normal, 60 s is not unusual. A run
begun on a card that has not drained is how the earlier `pack: out of memory` at startup happened, and it
is the condition that leaves an orphaned context behind.

**Before blaming the code for a multi-card hang, run `/tmp/t3` on each card.** Three fine and one hanging
is a card problem. Only then read the engine log.

## Working alongside other agents

The GPU is shared. `GPU_LEASE` in the working directory is a mutex: write your name before taking the
cards, put it back when done. Run `pgrep -af "maya|probe"` before and after a measurement. If a probe
crashes, `rm -f core_*.mudmp`. Never `pkill` a process you did not start.

**After something goes wrong, wait for the VRAM before starting the next run.** An engine stopped by its
own watchdog (`no progress for N s`, exit 3) can leave its allocations behind with no process holding
them: `/proc/*/maps` shows nothing mapped, `mthreads-gmi` lists no process, and yet the cards read 45 GB
in use. Starting another run on top of that ends in `pack: out of memory` at startup, and the engine
will have already shrunk the chunk to fit the phantom pressure — which reads as if the configuration
were the problem. Check `mthreads-gmi` for four idle cards before any run that follows a crash.

**`mthreads-gmi -r` is not a recovery tool on this machine.** `-r 0` reports success for all four cards
and frees nothing; `-r 2` deadlocks in `futex_wait_queue_me` and leaves a defunct process (there was a
23-hour-old one already). Killing a stuck reset only adds a zombie. A driver-side orphan allocation of
this kind needs an instance restart; sysfs PCI reset is not writable inside the container and
`reboot`/`kill -9 1` are refused by the kernel.

**`--expert-cache N` counts experts per card, not per layer.** `auto` sizes the pool to fit every expert
plus a small lendable tail and stops — it does not fill the card. An explicit `N` can only be smaller:
`350` shrank CUDA0's pool from 33.68 GB / 328 slots to 4.21 GB / 41 slots, the engine cut the prefill
chunk from 5120 to 2560, and the watchdog stopped the run. **There is no value above `auto` to try.**

**Do not `git commit` without being asked to**, and never push: work is reviewed locally first.
`docs/` and `tools/` belong to whoever is documenting; do not reformat them as a side effect.
