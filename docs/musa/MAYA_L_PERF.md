# Maya-L on MUSA: the decode and prefill campaign (2026-12-02)

Maya-L (147 GB, IQ3_S experts, 321B MoE) on **4× MTT S4000 48 GB**, MUSA 5.2.0. This is a
different model and a different question from [`../MUSA_MAYA.md`](../MUSA_MAYA.md), which covers
Maya-S-v2-IQ2_XXS (96.5 GB, every expert resident): Maya-L's expert bytes do not fit, so this
campaign is about the pipeline over them, not about the kernels alone.

**The engine default** is `--layer-split auto`; the delivered configuration below is what the
campaign settled on. Every number is a `DONE` line from a run with no `MAYA_GLM_PROF`.

| | delivered configuration | engine default |
|---|---|---|
| **decode**, 32K context + 32K output, one stream | **19.70 tok/s** (50.8 ms/token) | 18.81 tok/s |
| **prefill**, 32K prompt | **811 tok/s** (40.4 s) | 780.6 tok/s |
| start to `READY` | ~40 s | |

```bash
--layer-split 12,23,34
--prefill 6144
MAYA_GLM_SPEC_BOUNDARY_N=8
MAYA_GLM_HC_SPLIT=1
```

`tools/run_mayal_final.sh` is the launcher that was measured. Two independent runs of it agree
to 0.02% on prefill.

## The three changes that paid

Each is a separate effect; they do not add up into one number.

### 1. `MAYA_GLM_HC_SPLIT=1`: split hc3's grid barrier into two kernels (decode +3.88%)

`hc3_kernel` runs 32 blocks each 256 threads and has one `grid_barrier` (a spin on a counter in
device memory) between its phase 1 (the residual mix, the 24 mix dot products, the Gram terms)
and its tail (the Sinkhorn, the gates, the output). Splitting the two halves into two kernels
and letting the kernel boundary do the synchronisation is **1.637× on the kernel itself**
(81.44 → 49.76 µs/call, measured by rebuilding the probe against the new library) and
**+3.88% end to end** (18.81 → 19.54 tok/s alone, 18.81 → 19.69 with the boundary flag).

**Why a 7.3%-of-stream stage bought 3.9%:** the spin barrier occupies the SM and warp slots
while it waits, so it blocks other kernels on the same card. Isolated single-stream measurement
cannot see that, which is why the isolated 1.637× only predicts −2.6% and the engine gave
−3.9%. The stage table's own share for hc is also overstated: it counts the stream's idle gaps
between marks, so hc is 7.3% of the busy time, not the 10.7% a stage-table read gives.

The change is bit identical: token md5 unchanged on 8 runs across 16K and 32K inputs, and two
different binaries (before/after the change) give the same md5 with the flag off.

### 2. `--prefill 6144`: six chunks instead of four (prefill +3.9%)

Prefill is a flow shop over four cards. With four chunks for four stations the fill and drain
is **42% of the makespan**; six chunks spread it to **32%**. Fitting `a(T) = α + βT` to the
measured chunk walls gives α ≈ 1.53 s/card/chunk, β ≈ 0.530 ms/token/card, so the optimum is
`T* = sqrt(32768·α/(3β)) ≈ 5600` — and the engine actually runs **6 × 5504**. 8192 → 6144 is
+3.90%; 5120 is +3.25%; 4096 is +1.19%; 16384 is −18.6%; 2048 does not start at all
(`batch staging failed`, the smaller borrow lets the pool take the VRAM the staging needs).

A side effect worth knowing: the smaller chunk borrows 4499 MB instead of 5911 MB, so decode's
`vram_hit` goes 99.53 → 99.65% and `ram_fetch` 0.29 → 0.16/token. Prefill and decode are
sequential phases, so this is not a trade — both improve.

### 3. `--layer-split 12,23,34`: prefill +5.9% over `auto`

The automatic split is tuned for decode; this one balances the four cards' prefill chains.
`12,23,34` also sits exactly at the expert-pool ceiling (no card holds more than ~12 MoE layers,
card 3 holds 11 plus the draft), which turned out to matter for the next section.

## What was tried and did not work — and the one pattern behind it

Nine routes were measured to zero or negative. They share a property: **each one tries to move
waiting somewhere else rather than remove it.** The pipeline has no idle slot to move it into,
so the wait reappears in the next phase, sometimes larger.

| route | result |
|---|---|
| 262B expert expansion | format side 2.69×, engine 0: the 262B load pattern itself was wrong (engine path 20.3 GB/s, hand-written 114.3, pure read 340) |
| intra-layer parallelism | cross-card sync 70–100 µs × 42–84 per token, slower than the current 2-group relay |
| moving the draft block | −0.15%: the 316 MB already sits inside the hop window |
| 3-stage pipeline | hit 46.65 ms against a 33 ms target: a single-card stage cannot hold 15 layers (the pool caps it at ~12) |
| one round, two tokens (D2) | −6% |
| per-stage GEMV shape | GPU −1.5% (814 µs), engine −0.23% (120 µs): 15% realisation |
| MoE tuned kernels (gate_up / down) | both already at 96–98% of their isolated ceiling |
| dsa_attn manual ILP | 2/4/8-way give −43.5% / −48.9% / −69.2%; the kernel is delay-bound at 17% occupancy and any unrolling pushes live state into local memory |
| dequantising ahead of the GEMM (double buffer, second stream) | −2.26% ABBA: `res_deq` drops 2451 ms but the very next phase in the same stream (`res_x16`) rises 3111 ms |

**The last row is the clearest statement of the pattern.** A ggml convert kernel for one batch
of four experts is a ~16,000-block grid; on MUSA such a kernel does not run concurrently with
the small compute-stream kernels, it blocks them until it finishes. So the dequant moved from
one mark to the next, was never hidden, and cost 680 ms/card extra.

**Corollary for ranking work:** a stage's share of the stage table is not a measure of what it
costs. `hc` is 7.3% of the stream and the only stage that uses a spin barrier; it was the only
one worth changing. The question to ask is *does this block something else*, not *how big is it*.

## Where the rest of the time is (prefill, 42 s → 40.4 s)

| segment | share of a card's stream |
|---|---|
| pipeline fill and drain | 41% (32% at six chunks) |
| MoE: dequant 18%, cuBLAS GEMM 13%, activations 3%, host gaps 5–13% | 39% |
| dsa_attn (F32 `mla_attn`, 2% of F32 peak, 66 GB/s) | 28–29% |
| KDA | 14% |
| hc, dense, shared expert, route, plan | 6% |

`dsa_attn` is the largest unsaturated kernel left and the reason it is unsaturated is understood:
four blocks per CU (17% occupancy), a five-shuffle reduction chain over 16 cells, neither
compute (20% peak) nor bandwidth (7%) the limit. **The FP16 and WMMA attention kernels are
`__trap()` in this build** (`STRATA_ROCWMMA` and the gfx11/12 branches do not exist on MUSA), so
`MAYA_GLM_PREFILL_ATTN=f16q/wmma2/f32` all run the same F32 kernel — that is why three arms
measured identical. R22 already showed raising occupancy by shrinking shared memory is a loss
(1.35× slower). Changing it needs a new kernel that solves the reduction and the occupancy
together; it was not attempted.

## Reproduction and artefacts

The working log with every measurement stays on the machine that ran it
(`/root/autodl-tmp/RALPH_PERF_STATE.md`, `/root/autodl-tmp/FINAL-REPORT-R1R3.md`), and the
per-campaign directories are `/root/autodl-tmp/{tri,dd1,dn1,pfd,deq1,hc1,hc2}/`, with
`deq1/RESULT-DEQ-OVERLAP.md` and `hc2/HC_SPLIT_REPORT.md` the two fullest ones.

The binary that measured these numbers is the delivery build of commit `817706b`; the two
environment flags above are off by default, so a build without the launcher runs the old path
byte for byte.
