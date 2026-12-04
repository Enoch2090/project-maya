# Maya-L on 4× MTT S4000: what was changed and what it bought

A one-page summary of the campaign in [`MAYA_L_PERF.md`](MAYA_L_PERF.md), which carries the full
measurements, the nine routes that measured zero or negative, and the seven counting mistakes.

## The numbers

Two prompts, because they behave differently. `in_real32k_256out` packs 32768 tokens into only **88
distinct ids**, which collapses the routing; `nat32k256` has **4337** distinct ids and behaves like text.

**Measured on a real chat prompt.** Everything before 2026-12-04 was measured on a bare run of token
ids, which makes the model degenerate into repeating - those decode figures were an artefact of the
prompt and have been withdrawn. Prefill was never affected, because it only encodes the prompt.

| | 24K-token chat context | 32K natural text |
|---|---:|---:|
| **prefill** | **812.9 tok/s** | **898.4 tok/s** (was 780.6 on the old benchmark, **+15%**) |
| **decode** | **18.15–18.95 tok/s**, 84–85% acceptance | **19.2–19.4 tok/s** at 1024 output |

Decode depends on how long the answer runs: about 19.6 at 512 output, 19.2-19.4 at 1024, 18.9 at
4096, 18.15 for a 1729-token answer to a 24K-token document. The model ends its own answer at a
`<|user|>` turn boundary, so the natural length is whatever it decides.

**A 50% decode bug was found and fixed on 2026-12-04.** The launcher was overriding two engine
switches that exist for reproducibility (`MAYA_GLM_FIXED_MOVES=0`, `MAYA_GLM_LANE_STEPS=0`), which let
the CPU-lane calibration redraw on every start and made about half of all runs land on a degenerate
branch at 17.9 instead of 19.5. Restored to `4` and `1`; the token stream is now identical across
starts.

**Decode depends on the repeat period of the output, not on its length.** Greedy output of this
quantised model always collapses into a cycle; what matters is the period. A 3-token cycle puts the MTP
head's near-tie on one of the three positions — acceptance floors at 66.7% and decode at 16.5. A
103-token cycle is tracked completely — acceptance 99.7% and decode 20.5, flat across all 32K.
`MAYA_GLM_NGRAM_DRAFT=1` supplies the position the MTP head misses on the short cycle (**+23.7%**) and is
declined by its own selector on the long one (neutral, 8144 of 8146 candidates declined).

**Both are greedy loops, not chat workloads.** Sampled runs were then measured: the model collapses
into a cycle under sampling too (period 160 or 171 rather than 3 or 103), and only the first 64–200 tokens
are in the high-entropy phase — which is why decode is a function of answer length. The widest sampler
(`top_k=64 top_p=1.0`) does break the cycle, at 18.79.

**A fixed seed is bit-reproducible only when the expert-residency state matches** (the `STAT` lines
report the CPU-lane count; compare that, do not assume). When experts are fetched from RAM and computed
on the CPU lane, the host's accumulation order shifts with thread scheduling, a logit's last bits move,
and a near-tie flips — one same-length pair reproduced and another did not, so `max_new` is not the cause.

**Read decode carefully.** The campaign's ABBA arms used `MAYA_GLM_SPEC_FOLLOW`, which forces the draft
down the same continuation and lifts acceptance from 93.7% to 98.8%; that harness reads **20.27**.
It is an internally consistent comparison, **not a delivery number** — free generation on the same
prompt is 19.35.

**The benchmark flatters prefill by 8.2%.** The eleven-layer cards (CUDA1/2/3) grow 13–14% on natural
text while the nine-layer card (CUDA0) grows 4%, from the first chunk on; chunk 1 agrees to 0.7%. A
collapsed routing keeps the hot experts' weights in L2.

## The nine changes that paid

Every one is bit identical — the token md5 does not move on any of the three baselines.

| change | gain | what it is |
|---|---:|---|
| `MAYA_GLM_DEQ_FAST=1` | prefill **+10.04%** | the dequantise kernels take four warps a CTA and write 16 bytes a lane (17% → 67% occupancy) |
| `MAYA_GLM_PREFILL_BAND_PACK=1` | prefill **+6.99%** | one merged GEMM call carries 14 row panels, not 2.4 — a call costs `ceil(P/3.5)` waves |
| `--layer-split 12,23,34` | prefill +5.9% | a more even four-card prefill chain |
| `--prefill 5120` | prefill +4.5% | a smaller chunk, a thinner fill |
| `MAYA_GLM_HC_SPLIT=1` | decode **+3.88%** | `hc3`'s 32-block spin barrier becomes two kernels |
| `MAYA_GLM_Q6_MERGED=1` | decode **+2.53%** | the Q6_K GEMV reads one 32-bit word, not two 16-bit halves |
| `MAYA_GLM_PREFILL_ROW_CAP=2048` | prefill +0.63% | experts over 512 rows join the merged path |
| `MAYA_GLM_SPEC_BOUNDARY_N=8` | decode +0.5% | the spec boundary runs every 8 positions |
| `MAYA_GLM_KDA_PREP_FAST=1` | decode +0.235% | `head_dim` as a compile-time 128, loops unrolled |
| `MAYA_GLM_MV_SHAPE=2,1,4,-1` | decode +0.22% | four waves a block, not the APU's eight |
| `MAYA_GLM_NGRAM_DRAFT=1` | decode **+23.7%** on a 3-token cycle, neutral otherwise | a third draft source that proposes from the output's own history; the engine takes it only when it beats the MTP draft |

## What the costs are, and where they stop

Prefill is a flow shop: `makespan = (n + 3) × a(T)`, `a(T) = α + βT`, with **α ≈ 1.00 s/card/chunk**
(was 1.53) and **β ≈ 0.520 ms/token/card** (was 0.530). **Every change above moved α; none moved β.**

- **α** is the weight bytes: 130.4 GB written at 223.6 GB/s against a format-weighted ceiling of
  223.2 (**100.2%**), then read back through a 256-row-panel GEMM whose per-panel price is
  108.5–117.0 µs against a probe's 115.2–117.0 (**93–100%, the engine is cheaper**). It is the floor of
  the panel design: 288 experts, one panel each, 131 useful rows inside it.
- **β** is 37.8% `dsa_attn` (three rewrites measured 0.19× / 0.20× / 0.58×), 19.9% `moe_resident` (88% of
  it the >512-row experts, 90% of which is real work), 11.9% `kda_rec` (a bit-exact rewrite was slower).
  No item left is worth >5%.
- **Decode's wall** is `(ΣBUSY + h)/2` on five lengths to 0.1 ms, where h ≈ 5.9 ms is one round trip.
  It is not removable: both halves would have to vanish, and the round trip *is* depth 2. The same h at
  depth 3 would be 30.4 tok/s, which needs six cards.

## Seven ways this campaign was nearly wrong

Each of these pointed at an optimisation that did not exist. **They are the most reusable part.**

| mistake | the truth |
|---|---|
| "pure read is 340 GB/s" | a flat 1–2 GB read reaches **745–752**; 340 was a 57.7 MB working set |
| "dsa_attn reaches 2% of F32 peak" | two-phase it is **43%** — only one of its two GEMMs was counted |
| "a 256-row panel at 45% utilisation wastes half" | **rows inside a panel are free** (M=128/227/256 measure 14.535/14.707/14.693 ms) |
| "the four-card stage table is the chain sum" | under profiling it reads 102.41, so `/2 = 51.2` — **larger than the wall it explains** |
| "the GEMM runs at 43 against a probe's 66 TFLOP/s" | both are fill-rate artefacts, and the 43 counted 37,888 rows over an interval covering 29,497 |
| "res_deq is at 105% of its ceiling" | 100.2% — the 105% compared a mixed-format workload to a single-format probe |
| "eight waves a block is the default" | that came from a Radeon 8065S APU sweep; re-swept on MUSA, four is worth +0.22% |

Two more measurement traps: `MAYA_GLM_R63_STAGE=1` costs 3.6 ms of the numbers it reports, and a MUSA
event pair carries about 80 µs — wrapping nine launches in one invents ~11 µs a launch.

## Settings that look like knobs and are not

- **`--prefill N` does not run chunks of N.** The chunk is `ceil(n/ceil(n/N))` rounded up to 64, so a
  32768-token prompt has four sizes: 4096 (8 chunks), **4736** (7), **5504** (6), 8192 (4). Asking for
  5120 gives 4736; 6144 gives 5504.
- **`--max-context` cannot be lowered for speed.** 131072 → 40960 leaves both numbers inside 0.1%
  while `expert_slots` *falls*; `auto` sizes the pool to fit every expert, not to fill the card.
- **`--expert-cache N` counts experts per card.** `auto` is the ceiling; `350` shrank CUDA0's pool to
  4.21 GB / 41 slots and tripped the watchdog.
