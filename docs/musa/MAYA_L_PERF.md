# Maya-L on MUSA: the decode and prefill campaign (2026-12-02)

Maya-L (147 GB, IQ3_S experts, 321B MoE) on **4× MTT S4000 48 GB**, MUSA 5.2.0. This is a
different model and a different question from [`../MUSA_MAYA.md`](../MUSA_MAYA.md), which covers
Maya-S-v2-IQ2_XXS (96.5 GB, every expert resident): Maya-L's expert bytes do not fit, so this
campaign is about the pipeline over them, not about the kernels alone.

**The engine default** is `--layer-split auto`; the delivered configuration below is what the
campaign settled on. Every number is a `DONE` line from a run with no `MAYA_GLM_PROF`.

**The decode number depends on what the draft is allowed to see, and the headline one is not the
delivery's.** Three measurements on the same 32K prompt and the same 256 output tokens:

| how | draft acceptance | decode |
|---|---:|---:|
| free generation | 93.7% | **19.35 tok/s** |
| `MAYA_GLM_SPEC_FOLLOW=r10/follow256.txt` (the draft is forced down the same continuation) | 98.8% | **20.23 tok/s** |
| free generation, natural text (`nat32k256`) | 91.7% | **18.96 tok/s** |

**20.27 is the `SPEC_FOLLOW` figure** — the campaign's ABBA arms all used it so that the two arms draft
identically (its md5 `c7c863e7` matches the ABBA runs). It is an internally consistent comparison
harness, **not what a delivery sees**: free generation on the same prompt is 19.35, and natural text is
18.96.

**So the decode gain should be read against the same harness it was measured in.** The starting point
(18.81) and every arm in between were free-generation or `SPEC_FOLLOW` depending on the round, so the
+7.8% figure is a campaign-internal comparison; a real workload should expect about **19.0–19.4 tok/s
free generation** on this prompt and **18.96** on natural text. **The prefill numbers are unaffected** —
prefill does not involve the draft.

**Two measurement lengths, and they agree.** Most of the ABBA work ran on a 32K prompt with 256
output tokens, because a full 32K output takes half an hour and eight ABBA arms would take four. The
final configuration was then run at 32K in and **32K out** to check that the short length had not
flattered it: **prefill 959.0 against 958.8, decode 20.27 against 20.31** — a 0.02% and 0.2%
difference, smaller than the smallest change in this campaign (+0.22%). The short length is a fair
stand-in for the delivered one here; it would not be if VRAM were tight, which is why the long run
also reports `vram hit 99.86%` and `ram fetches 0.00/tok`.

| | delivered configuration | engine default |
|---|---|---|
| **decode**, 32K context + 32K output, one stream | **20.27 tok/s** (49.3 ms/token) | 18.81 tok/s |
| **prefill**, 32K prompt | **964.7 tok/s** (33.96 s) | 780.6 tok/s |
| start to `READY` | ~40 s | |

```bash
--layer-split 12,23,34
--prefill 5120
MAYA_GLM_SPEC_BOUNDARY_N=8
MAYA_GLM_HC_SPLIT=1
MAYA_GLM_DEQ_FAST=1
MAYA_GLM_PREFILL_BAND_PACK=1
MAYA_GLM_Q6_MERGED=1
MAYA_GLM_KDA_PREP_FAST=1
MAYA_GLM_MV_SHAPE=2,1,4,-1
MAYA_GLM_PREFILL_ROW_CAP=2048
```

`tools/run_mayal_final.sh` is the launcher that was measured. Two independent runs of it agree
to 0.02% on prefill.

## The nine changes that paid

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

### 2. `--prefill 5120`: more chunks, a thinner fill (prefill +4.5%)

Prefill is a flow shop over four cards. With four chunks for four stations the fill and drain
is **42% of the makespan**; more chunks spread it out. Fitting `a(T) = α + βT` to the measured
chunk walls gives α ≈ 1.53 s/card/chunk and β ≈ 0.530 ms/token/card **when this section was
measured**, so the optimum was `T* ≈ 5600` and 8192 → 6144 was +3.90% (4096 +1.19%, 16384 −18.6%,
2048 does not start at all — the smaller borrow lets the pool take the VRAM the staging needs).

**That scan was repeated at the end**, after the dequantise and band-packing changes lowered α;
see the last paragraph of this section — the optimum moved to 5120.

A side effect worth knowing: the smaller chunk borrows 4499 MB instead of 5911 MB, so decode's
`vram_hit` goes 99.53 → 99.65% and `ram_fetch` 0.29 → 0.16/token. Prefill and decode are
sequential phases, so this is not a trade — both improve.

**The chunk size was re-scanned after the dequantise and band-packing changes, because both lower
the per-chunk fixed cost α and the optimum `T* = sqrt(32768·α/(3β))` therefore moves left.** At the
final configuration: 4096 → 950, 4704 → 960, **5120 → 960 (best)**, 5504 → 954, 6144 → 955,
7168 → 940, 8192 → 891 tok/s. ABBA over 6144 against 5120: **954.08 → 959.71 (+0.59%)**, spread
0.06% / 0.09%. The delivered script uses 5120.

### 3. `--layer-split 12,23,34`: prefill +5.9% over `auto`

The automatic split is tuned for decode; this one balances the four cards' prefill chains.
`12,23,34` also sits exactly at the expert-pool ceiling (no card holds more than ~12 MoE layers,
card 3 holds 11 plus the draft), which turned out to matter for the next section.

### 4. `MAYA_GLM_DEQ_FAST=1`: wider dequantise CTAs for IQ3_S, IQ4_XS and Q5_K (prefill +10.02%)

**Why this one is different from the eight routes below.** The MoE weights are expanded to FP16
before the cuBLAS GEMM (MMQ itself is slower on MUSA, so FP16 is the right path here — see
[MMQ_MUSA_FEASIBILITY.md](MMQ_MUSA_FEASIBILITY.md)). That expansion runs once per chunk over every
expert, and since a chunk of 2048 tokens already routes to all 288 experts, **its cost is per chunk,
not per token**: 803 ms of the 1490 ms per-chunk fixed cost, 54% of it.

The ggml kernel this replaces is one warp per CTA. On a 56-SM card that caps occupancy at **17%**,
and it writes **109 GB/s** where the same bytes written 16 at a time reach 680. Four warps per CTA
plus one 16-byte store per lane gives **222.9 GB/s (2.04× isolated)**; inside the engine the same
kernel measures 1.81× (batch shape and L2 differ) and `res_deq` falls 839.8 → 589.1 ms per chunk
with **no other phase moving** (`res_x16` −0.1 ms, every other phase ±0.2). That last point is the
one to keep: the companion experiment that put the *old* kernel on a second stream moved the same
32-time into `res_x16` and lost 2.26%. **Speeding the kernel up removes the time; moving it to
another stream only changes which phase pays it.**

| format | today | widened CTA | isolated | layers | engine `res_deq` |
|---|---:|---:|---:|---:|---|
| IQ3_S (gate/up) | 109.4 GB/s | **222.9** | 2.04× | all | 1.81× |
| IQ4_XS (down) | 95.6 | **326.6** | 3.42× | 34 | 1.72× |
| Q5_K (down) | 109.5 | 160.5 | 1.47× | 8 | — |

| | |
|---|---|
| ABBA, `MAYA_GLM_DEQ_FAST` off → on, no PROF | **810.85 → 892.08 tok/s (+10.02%)** (off 810.77/810.74/811.05, on 892.44/891.60/891.95/892.31) |
| step by step | baseline 810.76 → IQ3_S 865.10 (+6.72%) → +IQ4_XS 883.69 (+2.15% more) → +Q5_K 892.08 (+0.95% more) |
| engine `res_deq` per chunk | 839.8 → **493.9 ms (−41.2%)** after the first two formats |
| other phases | `res_x16` −0.1, every other phase within ±0.6 — **no phase takes the time back** |
| bit identity | `DEQ_CHECK` 0 bad on all three types; token md5 unchanged on 16K/32K |
| pre-existing path | `MAYA_GLM_DEQ_FAST` off runs the ggml kernels unchanged |

`--prefill 5120` stays. With the smaller fixed cost the optimum moves left: measured 5120 (885.85)
against 6144 (883.65) after the first two formats, +0.25% — near the ABBA spread, so the configuration
is unchanged.

**What is left in α, and why it is not waste.** After the dequantise work, α is about 1090 ms/chunk:

| | ms/chunk | what it is |
|---|---:|---|
| `res_deq` | 471 | **writes 152 GB of FP16 weights at 399 GB/s** — read+write mixed peaks near 366/465, so no headroom |
| `res_gemm_gu + dn` | 637 | **reads the same 152 GB back at 239 GB/s** (isolated same-shape is 292; the 18% gap is batch shape and L2, worth about 120 ms/chunk = +2% end to end) |
| everything else | ~200 | hc (already split), activations, copyout, kda |

**So the 1022 ms is the entrance fee for using the tensor cores at all, not a panel artefact.** Three
measurements closed the alternatives:

- **Panels cannot move.** `mublasGemmStridedBatchedEx` charges per `ceil(M/256)` row panel — M=256
  costs 1.840 ms, M=257 costs 3.535 ms, a doubling — and inside one panel **the row count is free**:
  isolated M=128 / 227 / 256 measure 14.535 / 14.707 / 14.693 ms, because that band is weight-read
  bound, not compute bound. Sweeping `MAYA_GLM_PREFILL_TILE` over 128/192/256/384/512 puts 256 at the
  top (711.7 / 727.5 / 744.1 / 737.6 / 738.6 tok/s).
- **Reading the quantised weights straight into the GEMM is slower.** Same chunk, layer, routing and
  activation, `MAYA_GLM_PREFILL_BLAS=0` (MMQ): the MoE block goes 1626 → 2097 ms/chunk and the end to
  end **873.01 → 782.89 tok/s (−10.3%)**. The 174 GB the dequantise writes and the GEMM reads back is
  cheaper than making the GEMM read IQ3_S.
- **The fused tensor-core path is not close.** `MAYA_PF_WMMA` had a real bug (a physical-warp-width
  assumption, now fixed in the working tree) and then measured **2166 ms per layer against 236 for the
  FP16 path (9.2× slower)**, 48.6 tok/s end to end: 128 threads over that tile shape need 256
  accumulators a thread and spill to 1.0 TFLOP/s. 512-thread blocks reach 1.6 TFLOP/s, still an order
  of magnitude off. `glm_prefill.cu:271` still calls this "round 2's open bug"; that comment is stale.

R30's 256-row panel is still a small win at the delivered chunk (TILE=256 vs TILE=0: 407.2 vs 417.5 ms
gu, +0.10–0.84% end to end) and **a small loss at 8192 tokens** (825.99 vs 832.55) — the panel saving is
outweighed by the smaller batches. The delivered 5504-token chunk keeps the default.

### 5. `MAYA_GLM_PREFILL_BAND_PACK=1`: seven panels a call instead of 2.4 (prefill +6.99%)

**One kernel's price is not one panel's price.** Measured over nb 1–32 and M 256–5372, a
`mublasGemmStridedBatchedEx` call costs about **0.366 × ceil(P/3.5) ms (gate/up) + 0.200 ×
ceil(P/3.5) ms (down)**, where P is the number of 256-row panels the call carries. **A wave holds
3.5 panels**; a call that carries 2.4 pays for a wave it does not fill. The per-panel price runs
0.368 ms at P=1, 0.107 at P=7, 0.104 at P=14, and 0.136 at P=8 — **P=4 and P=8 are cliffs** (one
wave too many).

Prefill issued 20,636 merged calls for a 32K prompt, **55% of them carrying a single expert**,
because the R30 tile-band rule flushes whenever the next expert's row count crosses a 256-row
boundary and the slot order has nothing to do with row counts. The fix is to order the row space
by band and flush at **14 panels** instead of at a band change:

- the resident-slot loop becomes two passes: claim + record each expert's rows, then assign
  `h_base`/`h_bounds` in band order (1-panel experts, then 2-panel, then the >512-row experts that
  run alone, then the empty slots that used to sit between them and flush every time);
- `run_set_q` takes a `perm` so the weight pointer follows the slot, not the traversal index;
- the flush test is `panels + p > 14`, **before** the 16-member cap — placing it after means the
  batched never reaches 14.

| | |
|---|---|
| ABBA, 4 pairs 8 arms, no PROF | **891.47 → 953.80 tok/s (+6.99%)**, spread 0.04% / 0.07% |
| panels per call | **2.38 → 14** (p=1 band: 14 members; p=2 band: 7 members) |
| bit identity | OFF and ON both give `448d3cf7` / `297f8d5a` / `00dd6a7b` |
| what did not change | panels total (Σceil(r/256) = 13,010/chunk), staging memory (bn_alloc × kRowCap), the >512-row path, the dequantise |

**Why the row-space reorder is bit-identical**: `moe_combine_add` reduces a token's experts in
**route order**, independent of where its rows sit; and the window `W = T × n_exp_used` spans the
whole row space, so each layer combines once. Neither `contiguous` nor `fits` can fail. A wrong
`perm` would corrupt the values, not change the last bit — and the md5s say it does not.

**What was measured and rejected on the way**: broadcasting the >512-row experts with
`strideA=0` (1.00× — the single call at M=nrows already exposes the same panels); packing by
row-count band *without* reordering (the bands are not contiguous — 55% single-member batches);
and the 8-panel target (a wave too many, 0.136 against 0.104).

### 6. `MAYA_GLM_Q6_MERGED=1`: one 32-bit load instead of two 16-bit halves (decode +2.53%)

The Q6_K decode GEMV read each pair of quantised bytes as two 16-bit loads and combined them. The
R3 change that gave IQ3_S's `dw<21>` a single 32-bit `__builtin_memcpy` load had never been carried
over to `q6_wload`. It is the same bytes in the same order on a little-endian machine, so it is bit
identical; it is also fewer instructions, and the Q6_K GEMV turned out to be instruction-bound
rather than bandwidth-bound.

| | |
|---|---|
| ABBA, 4 pairs 8 arms, no PROF | **19.7035 → 20.2024 tok/s (+2.53%)**, spread 0.043% / 0.195% |
| per token | 50.75 → 49.50 ms |
| stage ledger | kda_proj **208.2 → 227.0 GB/s (+9.0%)**, head **268.6 → 299.5 (+11.5%)**, dense_gu +8.1%, dense_down +6.3%, kda_out +5.3%, dsa_out +6.4%; **the four MoE stages do not move** |
| registers | 51 → 49 (the merged kernel is instantiated separately, so it keeps its own count) |
| bit identity | OFF and ON both give `448d3cf7` / `297f8d5a` / `00dd6a7b` |

**What was measured and rejected first**: raising `R` (the rows one warp serves) from 2 — `r2u1` wins
all eight batch shapes, `r4u1` is 0.67–0.88×, and the end-to-end R=4,U=2 arm is **−7.1%**, because
registers climb 37/51/75/116 across R=1/2/4/8 and occupancy falls 54% → 17% (the same trap as the
dsa_attn ILP attempt). The earlier claim that these GEMVs run at 46–61% of the pure-read ceiling was
also wrong: a flat 1–2 GB read on this card reaches **745–752 GB/s**, not 340 (340 was a 57.7 MB
working set); against the same-format probes these kernels run at 87–94%, the same place MoE sits.

### 7. `MAYA_GLM_KDA_PREP_FAST=1`: head_dim as a compile-time 128 (decode +0.235%)

`kda_prep` ran its two loops over `hd` as a runtime parameter, so neither could unroll and the four
loads a row became a serial dependency chain. Making `head_dim == 128` a compile-time constant and
unrolling both loops — same per-lane j sequence, same FMA order, hence bit identical — took it from
33.75 to **25.24 µs a call (1.34×)**, 124.3 → 166.2 GB/s, 0.304 → 0.227 ms/token.

| | |
|---|---|
| ABBA, 4 pairs 8 arms, no PROF | **20.200 → 20.2475 tok/s (+0.235%)**, the two arms fully separated |
| bit identity | OFF and ON both give `448d3cf7` / `297f8d5a` / `00dd6a7b` |

**What did not work here on the way**: widening the 2-byte loads through shared memory, which is the
trick that gave Q6_MERGED its 2.53% — it made this one **35.3 against 33.8 µs**, because 32 lanes
each reading 2 B already is one 64 B coalesced access with no redundant instruction. The trick was
specific to "two 16-bit loads assembling one word", not to "loads are narrow".

**Two sibling kernels were measured and rejected** (bit-exact implementations, both slower): `dsa_select`
with a 4-pass stable LSD radix (129.9 → 143.9 µs) and `kda_rec` with the state staged in shared memory
(52.7 → 78.3–98.3 µs). Both taught a hard number: a `__syncthreads()` in a 1024-thread block costs
**31 ns** here, so barriers are not the problem; `uint16` shared traffic is expensive (the same radix
with `uint32` histograms ran 201.7 → 143.8 µs); and `__match_any_sync` is unusable on MUSA
(**355 µs a call** — only ballot works). With 72 bit-identical test cases the radix was correct, just
slower: the sort's serial segments sit on one CTA and the bitonic reaches ~64.8 µs against ~78.7.

### 8. `MAYA_GLM_MV_SHAPE=2,1,4,-1`: four waves a block, not eight (decode +0.22%)

`wpb` (waves a block) takes 4 or 8 and the engine used 8. **That default came from a Radeon 8065S
APU sweep and had never been re-run on MUSA.** Re-sweeping the same knob on this card, with everything
else at the delivered settings, puts 4 ahead on five of six shapes (head +4.3%, dense_down +2.5%,
kda_out +2.3%, kda_proj +1.6%, dining_gu +1.5%, and `shexp_gu` −2.5%): PROF 28.57 → 28.33 ms/token.

| | |
|---|---|
| ABBA, 4 pairs 8 arms, no PROF | **20.265 → 20.310 tok/s (+0.22%)**, the two arms fully separated (B's lowest 20.29 > A's highest 20.27) |
| per token | 49.3475 → 49.245 ms |
| bit identity | token md5 unchanged on all three baselines |

**No code changed** — `MAYA_GLM_MV_SHAPE` already existed. The lesson is the same one this campaign kept
running into: a number measured on one platform is not a default on another.

**The decode GEMV is priced by the row, not by the byte.** IQ3_S costs **19.15 ns a row** (1760 B) and
dense Q6_K **15.38 ns a row** (3360 B): the bytes differ 1.91×, the cost only 1.245×. Against this
card's flat read (747–751 GB/s) MoE's 105 GB/s looks like 14%, but the R45 sweep (KU/NW/RB, every arm
negative) and the fact that dense Q6_K sits at the same 37–43% both say that gap **is the price of one
dequantise a row**, not headroom. `Q6_MERGED`'s 11.5% came from removing one instruction, which is the
only thing that moves this number.

**The two shape-const candidates that motivated this sweep were both already done**: the dense GEMV's
k loop is `#pragma unroll U` with U a template parameter (`r=2,u=1` is the optimum, which is the
default), and the MoE's k unroll is `KU`, scanned in R45 where every arm was negative.

### The decode wall is `(ΣBUSY + h) / 2`, and h is the price of depth 2

Measured on four lengths (8K, 16K, 32K prompt, and 32K plus 4096 output), the identity
**`wall = (ΣBUSY + h) / 2`** holds to 0.1 ms, with h = 5.81 / 5.36 / 5.90 / 5.20 — insensitive to
length, which is the signature of one round trip a token rather than of any one card waiting.

h is two halves. **3.13 ms of it is a draft step's device latency on CUDA3 that sits between the four
card spans** — neither `MAYA_GLM_PROF` nor `MAYA_GLM_SPEC_GAP` can see it. **2.97 ms is host enqueue
after the token** (draft 0.23, tail's last segment 1.41, head's next position 1.33). Injected 4 ms of
host busy-wait at three places to price them: before head's enqueue it costs the wall **1.98 ms
(0.50×, a clean 2:1 amortisation)**, at the round's start 3.11 ms, and **in the free region before
waiting for the token, 0.04 ms (0.01×)**. So the host's 2.97 ms is worth **1.49 ms a token (3.0%)**
and the draft's 3.13 ms **1.56 ms (3.2%)**.

**This is not waste to remove.** Both halves would have to vanish to be collected, and the round trip
is what depth 2 is. The same h at depth 3 gives `(ΣBUSY + h)/3` = 32.9 ms = **30.4 tok/s (+50%)** —
that is what h buys, and it needs six cards. Moving host enqueue work into the 43 ms idle region does
not work either: an arm that moved the tail's next-position enqueue after the head measured **−8.5%**
(the 1.33 ms shift is amplified 3.4× by the two-deep loop; ΣBUSY unchanged at 92.75, h 5.9 → 15.5).

**One more denominator correction, the most hidden of the day**: the four-card stage table cannot
serve as ΣBUSY. With profiling on it reads 102.41, so `/2 = 51.2` — **larger than the wall it is
supposed to explain**. The profiler's overhead lands inside the card spans (ΣBUSY 92.71 → 103.13),
not in h, and its stage total is off by about 2.4 ms a card; even the 0.5% stream slowdown does not
correct for it. Clean chain sums only come from `MAYA_GLM_SPEC_GAP`, and never by subtracting a
profiled wall.

**Also settled**: the tail group is 2.65 ms heavier than the head group but that does not move the
wall, because h (5.9) exceeds it — so **`--layer-split` cannot help decode**, only prefill. And the
account reconciles with HC_SPLIT: that round took ΣBUSY down 7.28 and the wall down 3.74 = 7.28/2,
with h barely moving (6.11 → 5.90) — a pure device-side win, as claimed.

### 9. `MAYA_GLM_PREFILL_ROW_CAP=2048`: the big experts join the merged path (prefill +0.63%)

The merged expert GEMM takes experts of 1 to 512 rows; anything over 512 fell out of the batch and ran
the single-expert product instead. With the Maya-L routing's heavy tail that is not rare: a 32K prompt
sends **491 / 591 / 1048** experts past 512 rows at 4096 / 4736 / 8192 tokens a chunk (61 / 84 / 262 a
chunk), and each costs a constant 1.45–1.53 ms. This was the unexplained tail in `moe_resident` — once
a mark was put on it the residual fell from 88–398 ms to 0.1 ms a chunk and the account closed exactly.

The cap was a compile-time 512; it is now `MAYA_GLM_PREFILL_ROW_CAP`. The sweep has a peak, not a
monotone curve:

| cap | staging | prefill | against 512 |
|---:|---:|---:|---:|
| 512 (default) | 1.15 GB | 958.4 tok/s | — |
| 1024 | 1.51 GB | −0.38% | |
| **2048** | **2.23 GB** | **964.6** | **+0.63%** |
| 4096 | 3.67 GB | **+39.8%** | |

At 4096 the 2049–4096 row band admits only 1–3 experts a call, so each call pays full padding, and
3.67 GB presses on the prefill borrow. **2048 is the peak.**

| | |
|---|---|
| ABBA, 4 pairs 8 arms, no PROF | **958.4 → 964.6 tok/s (+0.63% prefill)**, arms fully separated (A's fastest 34179.9 ms > B's slowest 33979.9) |
| what did not move | decode 51.74 → 51.66 ms/token; `vram hit` unchanged at 99.69–99.77% |
| bit identity | all eight arms give `297f8d5a` |

**Two limits on this number, and they matter.** First, it is a **prefill** result: as a fraction of a
full 32K-in / 32K-out run (about 1650 s) 215 ms is **+0.013%**, so it must not be quoted as an end-to-end
gain. Second, the benchmark prompt is highly repetitive — 32768 tokens with only **88 distinct token
ids** — which is what collapses the routing and creates the heavy tail. Every number in this campaign
was measured on that prompt, so the tail and this win are real *for that benchmark*; a prompt with
natural text would have a smaller tail and a smaller gain.

### The last gap in α was a denominator mistake twice over

`res_gemm_gu+dn` looked like it ran at **43 TFLOP/s against a probe's 66** — 140 ms a chunk, 4% of the
chunk wall, the last thing left in α. It is neither a gap nor 140 ms.

**The two shapes differ, and the denominator is a useful-FLOP rate.** The probe's 66.3 TFLOP/s is
288 experts at **227 rows** — 89% of a 256-row panel. The delivered chunk has 131.6 rows an expert,
**49% of a panel**. Rebuilt the same `mublasGemmStridedBatchedEx` call (the R29 source no longer exists,
only its numbers in `RALPH_STATE.md`): **a panel costs 115.24 µs at M=131 and 117.00 µs at M=227** — 1.5%
apart. **Rows inside a panel are free.** The engine pays **108.5–117.0 µs a panel**, the probe
115.2–117.0: **93–100%, the engine is the cheaper one.** Nothing is slow; each panel just holds 124.5
useful rows instead of 227. `66.3 × 124.5/227 = 36.4`, measured **36.0** — 99%.

**And the 43 was itself 28% too high**: its 17.15 TFLOP counted 37,888 rows while the interval it was
divided by (`res_gemm_gu+dn`, 397.6 ms) covers only 29,497 — the 8,391 rows of >512-row experts are in
`res_bigexp`. Corrected: **33.6** at cap 512, **36.0** at the delivered cap 2048.

The same correction kills a cross-check that had pointed the other way: "T=8192 reaches 71.3 TFLOP/s,
above the probe" counted every row into an interval covering part of them, and at T=8192 the useful
rows a panel holds are 159, not 227.

**So α has no 140 ms left.** α ≈ 1.00 s/card/chunk is the floor of a 256-row-panel design: 288 experts,
one panel each, 131 useful rows inside it. Filling it needs a bigger chunk (T=8192 reaches 227 rows but
the panels climb to 387 and the run is 888.9 against 964.6 tok/s) or packing other experts' rows into
the same panel (the MMQ fusion measured −10.3%).

**`res_deq`'s "105%" was the milder version of the same mistake** and is also resolved: the real byte
count is 130.4 GB a chunk (not 152), giving 223.6 GB/s; the format-matched ceiling — two thirds IQ3_S at
222.9, the rest IQ4_XS at 326.6 and Q5_K at 160.5, weighted by byte — is 223.2. **100.2%.** The
earlier 105% compared a mixed-format workload against a single-format probe, and IQ4_XS is the faster
format. **`res_deq` is at its ceiling, with no denominator problem.**

### The benchmark prompt flatters this model, and by how much

Every number above was measured on `pfd/in_real32k_256out.txt`, which packs **32768 tokens into only
88 distinct token ids**. That is not a detail — the routing collapses onto a few experts, and the
MoE's weight reads hit the cache instead of the memory system. Measured against the same run on a
prompt with **4337 distinct ids** (`r15/nat32k256.txt`), same configuration, same length:

| prompt | distinct ids | cap 512 | cap 2048 |
|---|---:|---:|---:|
| `in_real32k_256out` | **88** | 957.9 | **963.9** |
| `nat32k256` | **4337** | 880.4 | **885.1** |

**So the delivered 964.7 is the favourable case; natural text reads about 885, 8.2% lower.** The gap
is not uniform: on the first chunk the two agree to 0.7%, and from chunk 2 on CUDA0 grows 3–4% while
CUDA1/2/3 (11 layers each) grow **13–14%**. That is what a collapsed routing buys — the hot experts'
weights stay in L2.

**`ROW_CAP` survives the change of prompt**: +0.62% on the repetitive prompt, +0.54% on the natural
one. It is a real 0.5–0.6%, not an artefact of the benchmark.

**Decode is affected the same way.** Same configuration, 32K prompt, 256 out:

| prompt | distinct ids | prefill | decode |
|---|---:|---:|---:|
| `in_real32k_256out` | 88 | 964.2 | **20.41** |
| `nat32k256` | 4337 | 887.0 | **18.96** |

7.1% lower, the same cause — the collapsed routing keeps the hot experts' weights in L2 and the
natural prompt does not. **So the two headline numbers are the favourable-case pair.** A workload of
natural text should expect roughly **887 tok/s prefill and 19.0 tok/s decode** on these four cards,
and the campaign's gains are measured against the same benchmark throughout, so the *ratios* are
unaffected — only the absolute level is.

**Read the table at the top of this page accordingly**: those are the numbers at the benchmark, and
every ABBA in this campaign was run on it, so the comparisons are all like-for-like — but a workload
with natural text should expect the prefill side to sit near 880–900 rather than 964.

### Two settings that look like knobs and are not

**`--prefill N` does not run chunks of N.** The engine aligns the chunk to
`ceil(n / ceil(n/N))` and rounds up to 64, so for a 32768-token prompt only four distinct chunk sizes
exist: 4096 (8 chunks), **4736** (7), **5504** (6), 8192 (4). Asking for 5120 gives 4736; asking for
6144 gives 5504. So there are four chunk sizes to choose between, not five — and the delivered 5120 is
the 4736 arm.

**`--max-context` cannot be lowered for a speed win.** 131072 → 65536 → 40960 leaves prefill and decode
inside 0.1% while `expert_slots` *falls* (13492 → 13421 → 13381), and CUDA3's chunk walls stay
3384–3388 ms. The reason is what `--expert-cache auto` means: it sizes the pool to **fit every expert
plus a small lendable tail**, not to fill the card. At 131072 each card still had about 9 GB unused. The
0.29–0.39 GB of KV that a smaller context frees becomes no slots at all. 32768 does not fit a 32K prompt
plus 256 out (the base prompt emits one token, the natural one errors), so 40960 is the floor and it buys
nothing. **The delivered 131072 stays.**

**`--expert-cache`'s explicit values are all smaller than auto.** Its `N` counts experts per *card*, not
per layer: `350` shrank CUDA0's pool from 33.68 GB / 328 slots to **4.21 GB / 41 slots**, the engine cut
the chunk from 5120 to 2560 (13 chunks), and the watchdog stopped the run at the 55th token. There is no
value above auto to try.

## The decode number depends on the repeat period, and that is the whole story

A 32K prompt of this benchmark collapses the model's greedy output into a **3-token cycle** — 32768
tokens, 3 distinct ids, `t[i] == t[i-3]` throughout. The spec draft tracks two of the three positions
perfectly and misses the third, because the MTP head has a near-tie there (`131973` against `92716`)
that drifts with absolute position. The result is a sudden floor at **66.7% acceptance** (exactly 2 of
3) from about 7K tokens on, and decode falls from 20.55 to **15.9 tok/s**:

| output position | acceptance | decode |
|---|---:|---:|
| 0–4032 | **100.00%** | 20.55 tok/s |
| 4032–6144 | 99.4 → 91.4% | 20.42 → 19.03 |
| 6144–7168 | 78.3 → 67.8% | 17.25 → 15.93 |
| 7168–32768 | **66.6–67.4% floor** | 15.4–16.0 |
| whole 32K | 73.5% | 16.51 |

**It is not a cost of long context.** A prompt whose output collapses into a **103-token cycle** instead
(29 distinct ids, period 103) keeps acceptance at **99.7%** and decode at **20.51 through all 32K** —
flat, 20.62 / 20.57 / 20.46 / 20.42 by 8K window. Greedy output of this quantised model always
collapses into a cycle; the difference is only the period, and the draft can track a long period but not
the 3-cycle's near-tie.

**So 20.5 is the decode ceiling when the draft can track, and 16.5 was a property of the 3-cycle.**

### `MAYA_GLM_NGRAM_DRAFT=1`: a third draft source (decode +23.7% on the 3-cycle, zero elsewhere)

An n-gram draft book proposes from the output's own history and competes with the MTP draft; the engine
only takes an n-gram draft when it scores better. On the 3-cycle it supplies the position the MTP head
keeps missing:

| scenario | period | decode, ngram off | decode, ngram on |
|---|---:|---:|---:|
| 3-cycle, 32K out | 3 | 16.54 | **20.46 (+23.7%)** |
| 103-cycle, 32K out | 103 | **20.51** | 20.51 (neutral) |
| 3-cycle, 8K out | 3 | 19.00 | 20.54 (+8.1%) |
| 103-cycle, 8K out | 103 | 20.55 | 20.54 (neutral) |

On the 103-cycle it is pure overhead-without-cost: `declined 8144` of 8146 candidates, 8 drafts issued,
and prefill and VRAM unchanged. **It is not an acceptance-rate optimisation — it is a draft source for
repeated content.** On real text the selector declines it, so the cost is a hash lookup.

**Two traps in the numbers, both of which will mislead anyone reading a log:**

1. **There are two different "acceptance rates", 26 points apart, in the same log.**
   `STAT` lines report `draft_acc / draft_off` — the actual pipeline drafts, n-gram included (99.98% on
   the ngram arm). `glm spec acceptance (this load)` reports **MTP drafts only** (`glm_ngram_draft.hpp`
   says an n-gram draft is never counted), so the same run reads 73.6%. Taking the second as "the engine
   is stuck at 73.6%" is wrong; taking the first as "MTP is at 99.98%" is also wrong.
2. **Both scenarios are greedy loops, not human text.** A sampled request (`temperature > 0` with
   `MAYA_GLM_SPEC_SAMPLE=1`) has higher output entropy and its acceptance will sit below 99.4%.
   **The greedy numbers are what is measured here; the sampled case is not measured.**

**Two more measurement traps from this round**: the loop guard (`MAYA_GLM_LOOP_ANSWER`, default window
1024) sees a 3-cycle and ends the run at 2742 tokens with `finish=length` — long-output runs must set
`MAYA_GLM_LOOP_ANSWER=1000000 MAYA_GLM_LOOP_THINK=1000000`. And `--serve` stops on GLM's EOG ids
(154820/154827/154829), so a long run wants `--eos-ids 0`; the greedy spec path also ignores
`logit_bias`, so banning 154827 does not stop it being generated.

### The sampled case: decode by answer length, all directly measured

Every number above is greedy. Sampling was then measured directly — `temperature=0.7`, `top_k=20`,
`top_p=0.95`, `MAYA_GLM_SPEC_SAMPLE=1`, 32K prompt, fixed seed — and **the model collapses into a
repeat cycle under sampling too**, just with a longer period (160 or 171 tokens instead of 3 or 103).
Sampling was verified to be on: the output shares 1.37% of its tokens with the greedy run, and the
first two thousand tokens are coherent Markdown. **Sampling is deterministic under a fixed seed**:
two runs of the same arm are bit identical on 8192 of 8192 tokens and differ 0.1% in speed.

So the sampled decode is a function of **answer length**, because only the first 64–200 tokens are in
the high-entropy phase before the model locks into a cycle:

| answer length | decode | draft acceptance | n | what it is |
|---|---:|---:|---:|---|
| ≤128 tokens | **17.31** | 79.4% | 1 | almost the whole answer is in the entropy phase |
| 256 tokens | **18.3–19.4** | 98.4% | 3 | wide spread, see below |
| **512 tokens (T=0.7)** | **19.66 ± 0.31** | 93–96% | 5 | **the delivered reference for chat** |
| 512 tokens (T=1.0) | 17.79 ± 0.26 | — | 3 | higher temperature, lower acceptance |
| 8K tokens | **20.3 ± 0.1** | 99.2% | 6 | most tokens are inside the cycle |
| 8K, widest sampler | 18.79 | 90.9% | 1 | top_k=64, top_p=1.0 — see below |

The widest sampler is worth recording: at `top_k=64 top_p=1.0` the output really does come apart —
**580 distinct ids and 14.0% 4-gram diversity in the last 4K, with no strict period** — acceptance falls
to 90.9% and decode to **18.79**. So the entropy-versus-speed curve exists; the default sampler
(`top_k=20 top_p=0.95`) simply sits at its collapsed end. 8K answers therefore span **18.8 to 20.4**
depending on how wide the sampler is, and a workload closer to the wide end should expect the lower half.

Position-resolved acceptance makes the shape explicit: at seed 1 the first 64 tokens accept 76.6%, the
next 64 82.8%, then 92.2%, 95.3%, and **100% from token 256 on**; at seed 1001 it is 67.2% then 95.3%
then ~100%. **A 128-token answer is almost entirely in that first phase; a 512-token answer has only a
quarter of it there.** A real chat answer of 200–800 tokens therefore sits at **18.5–19.6 tok/s**, and
**19.3 is the single number to quote** — 17.3 is specific to answers of 128 tokens or less.

The cost model `ms/token ≈ 49.0 + 41.4 × (1 − acceptance)` holds across all of them, including the
128-token arm (measured 57.76 ms against a predicted 57.5), so the short runs are not distorted by a
fixed launch cost.

**Bit reproducibility under a fixed seed is conditional, and the condition matters.** It needs the
expert-residency state to match. Four reruns at the same seed and parameters show both cases:

| pair | token md5 | what differed |
|---|---|---|
| 256 tokens, twice | **identical**, all 256 | CPU lane 0.69/tok both |
| 8K tokens, twice | **identical**, all 8192 | CPU lane 0.84/tok both |
| 512 tokens, twice | different from the **first token** | CPU lane **0.47 vs 1.02/tok**, vram hit 99.86% vs 99.71% |

The mechanism: when experts are not resident, the engine fetches from RAM and computes them on the CPU
lane, and the host's accumulation order depends on thread scheduling — so a logit's last bits move and a
near-tie flips. **`max_new` is not the cause** (one same-length pair reproduced and another did not). The
practical rule: a fixed-seed run is bit-reproducible when the CPU-lane count matches; the `STAT` lines
report it, so check that rather than assuming. Long runs reproduced because both of their runs happened to
land on the same residency (0.84/tok, zero fetches); a short run starts decoding while the prompt's pool
borrow is still being refilled, so its residency is a coin toss.

**`MAYA_GLM_SPEC_SAMPLE=0` is not free speed.** On this workload it measures 20.54 against 20.28
(`SPEC_SAMPLE=1`) because the cycle's distribution is so peaked that sampling and argmax agree, and it
saves two sampler calls — but `distinct ids` falls from 81 to 52 and the cycle stretches from 160 to 228.
It buys the 1% with distribution correctness, and the delivered configuration keeps the sampler on.

**`MAYA_GLM_NGRAM_DRAFT` is neutral under sampling.** On the same text, with and without it, is
bit-identical (md5 `9e2bc7d1...`) and 0.05% apart in speed; it issues 8 drafts and is declined 8128 times.
It stays in the delivered configuration because it is worth +23.7% on the 3-token cycle and costs a hash
lookup elsewhere.

**A judgement that points the wrong way**: "acceptance is the same with and without `SPEC_SAMPLE`, so
sampling is not on" is false here. Acceptance matches because the output distribution is peaked, not
because the sampler is off — the token stream is 98.6% different from greedy, which is the real check.

### --layer-split: twelve MoE layers on one card is a cliff

Two claims in the first version of this page were wrong. The delivered 12,23,34 **is** the best split, but not because the split only affects prefill:

| split | prefill | decode (8K out) |
|---|---:|---:|
| **12,23,34** (9/11/11/11 MoE) | **897.1** | **20.54** |
| auto -> 12,24,36 (9/**12**/**12**/9) | 674.8 (-24.8%) | **14.50 (-29.4%)** |
| 12,23,35 (9/11/**12**/10) | 686.6 | 14.69 |

**The cost is not the split and not the imbalance: one card's per-layer cost doubles, 2.0 -> 3.7 ms.** CUDA0 and CUDA3 get lighter in the bad splits. It is **not the layer count either** - a later arm (`15,26,37`, twelve MoE layers on CUDA0 with a pool of 38.96 GiB) runs at 48.75 ms/token, identical to the delivered 48.77, and its sum BUSY is 91.67 against 91.62. **The difference is that the automatic sizer pushed that card's pool past ~40 GiB**: in the bad splits the twelve-layer card holds 41.73 GiB with 3 spare and 29 lendable slots a layer and only 1.91 GiB free; in `15,26,37` it holds 38.96 GiB with no spares and 4.03 GiB free. Same layer count, same card, normal in one and 1.85x a layer in the other.

It is not residency: those arms report vram_hit 100.00%, ram_fetch 0.00, cpu lane 0, promotions 0, and the twelve-layer card has *more* pool slots (3840 against 3542), the log saying `complete: every expert, 3 spares and 29 lendable slots a layer`. **Three candidates still move together and are not separated here - pool over ~40 GiB, free VRAM under ~2 GiB, or the presence of spare/lendable slots** - and it is not paging (vram_hit 100%) or a slot shortage (the twelve-layer card holds more slots, 3840 against 3542); a page-table or allocator effect at a large allocation is not excluded. The usable rule for re-arranging the split: **keep every card that owns an expert pool at eleven MoE layers or fewer**, which keeps the pool at the fully-resident size plus a little lendable, about 39.9 GiB at most (CUDA0 three dense layers do not count).

`wall = (sum BUSY + h)/2` survives: base 91.62/2 + 2.9 = 48.8 against 48.77 measured; auto 132.07/2 + 5.3 = 71.3 against 71.29. What the earlier text got wrong was calling sum BUSY invariant. **Re-arranging the same 45 layers does not change sum BUSY - unless it trips this cliff.**

**And auto is not tuned for decode here**: it resolves to 12,24,36 and costs 29% of decode and 25% of prefill against the delivered split.

**Prefill slows on the bad splits too, but by 20-44% rather than a clean doubling, and the mechanism differs.** In 12,23,35 CUDA3 loses a layer yet its per-chunk wall rises 24%, with its RAM tier shrinking 5.03 GB / 432 slots to 0.59 GB / 48 slots and the window 3.4 -> 2.4 MB at the same time. Recorded as also slower, mechanism not separated, not as the same rule.

### A long chat answer had two branches; the launcher was causing it

**This section records a bug that is now fixed, because it is the most expensive one found and the
lesson generalises.**

Three consecutive runs of the delivered configuration on the same chat prompt gave 19.57 / 19.55 /
**17.93** tok/s. The first two are bit-identical; the third diverges at **token 47** and drifts into a
self-referential degenerate tail, reading 79% acceptance against 90%. Sixteen runs measured it at
**50%**: about half of all process starts landed on the slow branch.

**The cause was mine.** `tools/run_mayal_final.sh` exported `MAYA_GLM_FIXED_MOVES=0` and
`MAYA_GLM_LANE_STEPS=0` with the comment "the same text must route the same way both runs" - and those
two settings are exactly the engine's repeatability protections, added in `a183ee9` and `d964fea` for
this reason. Setting them to zero let the CPU-lane calibration draw a new value on every start (0.166 ms
on the clean side, 0.092-0.100 on the degenerate side), the split table changed with it, and the float
bits moved enough to flip a near-tie at token 47.

**What was tried and did not work**: pinning the split table (`MAYA_GLM_CPU_PLAN`). A counterfactual
2x2 showed the table is the *secondary* cause - slow starts are clean with either table (19.55 and
19.64), fast starts degrade with either table (18.27 and 17.93). Restoring `MAYA_GLM_FIXED_MOVES=4` and
`MAYA_GLM_LANE_STEPS=1` together was what fixed it.

**After the fix, three runs at 4096 output:**

| | calibration | decode | tokens produced |
|---|---:|---:|---:|
| restored | 0.125 ms | **18.94 / 18.95 / 18.94** | **2252 / 2252 / 2252** |
| `FIXED_MOVES=0`, `LANE_STEPS=0` | 0.125 ms | 18.93 / 18.87 / 18.83 | 2252 / 2242 / 2246 |

**The token stream is now identical across starts, and the measurement is 0.3% faster.** The 2252 tokens
are where the model ends its answer (the last token is `<|user|>`, a turn boundary), not a truncation.

The launcher also carries an optional start-up gate (`MAYA_L_GATE_MS`, `MAYA_L_NO_GATE=1`) that reads the
calibration line about 20 s into a load and restarts if it lands below the threshold. It is **off by
default** now that the cause is fixed; it is there for a machine where the calibration still bimodal.

**The generalisable rule, now in `AGENTS.md`: two switches in this engine exist purely for
reproducibility, and turning either off makes half of all runs produce different text. Never override
`MAYA_GLM_FIXED_MOVES` or `MAYA_GLM_LANE_STEPS` "for speed" without measuring both branches.**



Running the delivered configuration repeatedly on the same chat prompt does not give one answer. Three
consecutive runs of a 4096-token answer:

| run | decode | acceptance | distinct ids | branch |
|---|---:|---:|---:|---|
| 10:22 | 19.57 | 90.08% | 831 | **A**, clean Markdown |
| 10:30 | 19.55 | 90.08% | 831 | **A**, bit-identical to the first |
| 10:39 | **17.93** | **79.24%** | 1017 | **B**, with a degenerate tail |

**The two branches diverge at token 47.** The cause is the one recorded above: while the expert pool is
still being refilled, non-resident experts go through the CPU lane, the host's accumulation order
depends on thread scheduling, and a near-tie at token 49 flips. Branch B then drifts into a self-
referential degenerate tail, which is why it is slower - 79% acceptance against 90%.

**This is a 9% difference in decode, larger than HC_SPLIT's 3.88% and Q6_MERGED's 2.53%, so an ABBA that
straddles the branches measures the branch, not the change.** Any decode comparison on this model must
first fingerprint the branch: **distinct ids 831 and acceptance 90.08% identify branch A**, and two A
runs are bit-identical and 0.01% apart in speed, so one pair on the same branch is enough. The
17.84 / 79.2% / 1017 figure quoted earlier was branch B.

### MAYA_GLM_HC_SPLIT cannot be turned off with =0

Its switch is `getenv(...) != nullptr` - **the variable's presence turns it on, and `=0` still turns it
on.** Every earlier arm labelled `HC_SPLIT=0` was in fact running with the split enabled, so those
controls measured nothing. To disable it, leave the variable unset. The other booleans (`DEQ_FAST`,
`BAND_PACK`, `Q6_MERGED`, `KDA_PREP_FAST`) parse with `atoi` and do accept `=0`; `ROW_CAP=512` and an
empty `MV_SHAPE` behave as expected.

### The nine changes re-measured on a real chat answer

The ABBA numbers earlier in this page were taken on the repeating output of a bare-token prompt. Every
one of the nine was re-measured on the chat prompt, 4096-token answer, with each arm paired **inside one
branch** (the A/B token md5 matches on every pair) - so these are the numbers to quote.

**Decode (4096 output, chat prompt, paired within a branch):**

| change | delivered | baseline | gain | earlier figure |
|---|---:|---:|---:|---:|
| `MAYA_GLM_HC_SPLIT=1` vs unset | 17.94 | 17.16 | **+4.58%** | +3.88% |
| `MAYA_GLM_Q6_MERGED=1` vs `0` | 19.55 | 19.02 | **+2.80%** | +2.53% |
| `MAYA_GLM_KDA_PREP_FAST=1` vs `0` | 17.93 | 17.89 | +0.21% | +0.235% |
| `MAYA_GLM_MV_SHAPE=2,1,4,-1` vs unset | 17.91 | 17.89 | +0.14% | +0.22% |

**The earlier `HC_SPLIT` figure of +3.88% was a two-binary comparison, not an environment control** - the
page says so itself ("two different binaries"). The +4.58% here is the first environment-level
measurement, and it is larger because the old control arms were not actually off.

**Prefill (51-token prompt, 256 output, `prompt_tokens / prefill_ms`):**

| change | delivered | baseline | gain |
|---|---:|---:|---:|
| `MAYA_GLM_DEQ_FAST=1` vs `0` | 13.58 | 10.56 | +28.55% |
| `MAYA_GLM_PREFILL_BAND_PACK=1` vs `0` | 13.62 | 10.64 | +27.93% |
| `--layer-split 12,23,34` vs `auto` | 13.63 | 9.83 | +38.67% |
| `--prefill 5120` vs 4096 | 13.61 | 13.61 | blind (chunk is always 64) |
| `MAYA_GLM_PREFILL_ROW_CAP=2048` vs 512 | 13.61 | 13.64 | blind (no expert over 512 rows) |

**Those first three look far larger than the +10.0 / +7.0 / +5.9% they are worth on 32K, because a
51-token prompt runs a single 64-token chunk and the prefill is almost entirely per-chunk fixed cost
(dequantising whole experts, filling one panel wave). The direction and the ordering carry over; the
percentages do not.** So the two that a short prompt cannot measure were taken on 32K:

| change | delivered | baseline | gain | earlier figure |
|---|---:|---:|---:|---:|
| `--prefill 5120` (4736 x 7) vs 4096 (4096 x 8) | 913.21 | 899.10 | **+1.57%** | +1.05% |
| `MAYA_GLM_PREFILL_ROW_CAP=2048` vs 512 (natural 32K) | 898.41 | 895.12 | +0.37% | +0.54% |

Both are prefill-phase percentages; against a full 4096-output run they are about 0.2% and 0.05%.

**Health of this batch**: no arm repeated (worst 4K period 4.3%, distinct/token 0.203-0.248), and the
repeat run-to-run error was 0.10-0.17%. Note that "acceptance 79-86%" is not a valid health check - the
two branches run at 90.08% and 79.24% and **both are non-repeating text**, so acceptance follows the
branch, not the quality. Distinct ids and the repeat period are the reliable checks.

## The delivered numbers, after the launcher fix

Measured on a chat-formatted prompt with the launcher's reproducibility switches restored:

| run | prompt | output | prefill | decode | acceptance |
|---|---|---:|---:|---:|---:|
| 24K-token chat context, 32K asked | 24039 | 1729 (ended at `<|user|>`) | **812.9** | **18.15** | 84.3% |
| 51-token chat question, 1024 asked | 51 | 1024 | — | **19.24-19.36** | 84.9-85.4% |
| 51-token chat question, 4096 asked | 51 | 2252 (ended at `<|user|>`) | — | **18.94-18.95** | 84.3% |
| 32K natural text, 8K asked | 32767 | 8192 | **898.4** | 19.2-19.4 | 84-85% |

**Prefill is 15% above where this campaign started (780.6 on the old benchmark) and the decode is
18.2-19.4 depending on answer length, against 18.81 at the start measured on a benchmark that turned
out to be degenerate.** The model ends its own answers at a `<|user|>` turn boundary, so "output
length" is whatever it decides rather than what was asked for.

## Where a decode token actually goes, and the one kernel that is not waiting

`MAYA_GLM_PROF=1` on a 512-token chat answer, per card, ms of GPU stream time a token:

| stage | CUDA0 | CUDA1 | CUDA2 | CUDA3 | share |
|---|---:|---:|---:|---:|---|
| `moe_gate_up` | 5.494 | **7.412** | **7.336** | **7.430** | **25-32%** |
| `moe_down` | 3.009 | 3.951 | 3.872 | 4.039 | 14-17% |
| `kda_proj_mv` | 2.801 | 2.983 | 2.624 | 2.670 | 10-13% |
| `kda_out_mv` | 1.246 | 1.330 | 1.162 | 1.174 | 4-6% |
| `moe_route` | 0.895 | 1.216 | 1.196 | 1.353 | 4-5% |
| `router_shexp_mv` | 0.817 | 1.086 | 1.087 | — | 4-5% |
| `hc_attn` / `hc_ffn` | 1.020 / 0.985 | | | | 4-5% each |
| `head_mv` | — | — | — | 1.601 | 6% |

**`moe_gate_up` is 8.085 ms a token on the moE cards and moves 789.7 MB — 97.7 GB/s.** For comparison
`head_mv` reads 518.4 MB a token at **314.7 GB/s**, the same Q6_K GEMV format on the same card. **So the
largest stage in decode runs at one third of what an identical kernel already reaches, and a flat read
on this card reaches 745-752 GB/s.**

Why the block shape does not fix it: `moe_gate_up` runs NW=32, so a block is 1024 threads and occupies
8 of the 11 waves an SM can hold by registers (83 VGPR a lane) — **one block an SM, 25% occupancy**, and
the grid usually has thousands of blocks queued, so there is nothing to gain from more blocks. Trying
NW=16 (512 threads, two blocks an SM) measured **17.46 / 17.48 against 19.68 / 19.63 tok/s, −11%**,
because each warp then serves 4 gate and 4 up rows and the per-row chain gets longer.

The same experiment on the dense GEMV says the same thing from the other side: `MAYA_GLM_MV_SHAPE` with
`wpb=2` and `wpb=1` lifts the dense GEMV from 23% to 31% occupancy and measures **19.28 / 19.30 and
19.28 / 19.24 against 19.29 / 19.29 — nothing**. That kernel is not the wall either.

**The wall is the round trip, not any kernel.** Per step: `wait tail token 40.16 ms | draft 3.05 |
enqueue head 5.92 | enqueue tail 1.68 | redo 0.31`, and per card `DEVICE token 19.08 ms` inside a
`gap before 23.59 ms`. **Each card computes 19 ms a token and waits 23.6 ms.** That is `h` in
`wall = (ΣBUSY + h)/2`: the price of a two-deep pipeline, paid once a token, not a property of a kernel.

### The eight decode arms that measured negative after the round-trip was identified

Once the per-step ledger showed 19 ms of device work inside a 23.6 ms gap, the remaining candidates
were the things that could shorten the gap or make the compute denser. **Every one of them lost.** All
are bit identical to the delivered answer (the token md5 matches), which means none of them changed what
is computed - only how long it took.

| arm | what it changes | decode | against 19.65-19.67 |
|---|---|---:|---:|
| `MAYA_GLM_MV_SHAPE=2,1,2,-1` | dense GEMV 4 → 2 waves a block, 23% → 31% occupancy | 19.28 / 19.30 | −1.9% |
| `MAYA_GLM_MV_SHAPE=2,1,1,-1` | one wave a block, same occupancy jump | 19.28 / 19.24 | −2.0% |
| `MAYA_GLM_MV_SHAPE=1,1,2,-1` | R=2 → R=1 a warp (87 → 67 VGPR, 23% → 31%) | 19.28 / 19.26 | −2.0% |
| `MAYA_GLM_GU_NW=16` | gate/up 1024 → 512 threads a block, two blocks an SM | 17.46 / 17.48 | **−11.2%** |
| `MAYA_GLM_KDA_GRAPH=1` | capture and replay the KDA launches as a graph | 18.57 / 18.56 | **−5.5%** |
| `MAYA_GLM_AHEAD=1` | prefetch the next layer's routing into the gap | 19.15 / 19.08 | −2.7% |
| `MAYA_GLM_PREFETCH_N=1` | prefetch experts for the next token | 18.40 / 18.45 | **−6.4%** |
| `MAYA_GLM_PREFETCH_N=2` | the same, two ahead | 18.39 / 18.40 | **−6.5%** |

**The occupancy arms are the informative ones: raising a GEMV from 23% to 31% occupancy does nothing,
and cutting the gate/up block in half costs 11%.** That is the opposite of a kernel starved of warps -
more warps in flight cannot fill a gap that is waiting on the other card. **The money is in the round
trip, and the round trip is depth 2.** Depth 3 would divide it by three (30.4 tok/s modelled) and needs
six cards; on four there is nothing left to buy.

**`moe_gate_up` at 97.7 GB/s is not the anomaly it looks like.** Against `head_mv`'s 314.7 GB/s on the
same card it looks like a third of the throughput, but the two do different work: IQ3_S costs one
codebook lookup and a `dp4a` chain per 256-weight super-block, Q6_K costs integer shifts. The page
already recorded the shape of this - **IQ3_S 19.15 ns a row against Q6_K's 15.38**, the bytes differing
1.91x and the cost only 1.245x - and the R45 sweep (KU/NW/RB) measured every arm negative. **The gap is
the price of a dequantise a row, not headroom.**

## `--parallel`: the one thing that does fill the round trip

The gap was the finding; this is what uses it. `--serve --parallel N` decodes N conversations through
the same weight reads, and **the extra conversations arrive almost free because the card was idle 55% of
every token anyway.**

Two 512-token chat answers a conversation, the delivered settings, wall from the last `DONE`:

| N | wall | tokens | aggregate | against one conversation | efficiency |
|---:|---:|---:|---:|---:|---:|
| 1 | 26.1 s | 512 | 19.65 tok/s | 1.00x | — |
| 2 | 48.9 s | 1024 | 20.95 | 1.07x | 53% |
| 3 | 52.3 s | 1536 | 29.38 | 1.50x | 50% |
| 4 | 65.1 s | 2048 | **31.44** | **1.60x** | 39% |

**The output is the per-conversation answer, bit for bit.** At N=4 every row's token stream is
`2, 61939, 100694, 107281, ...` — the same sequence a lone conversation gets, four times over.

**Why efficiency falls to 39% at N=4**: the MoE tiers serve the rows' routes one after another, so the
expert reads scale with the number of rows. `MAYA_GLM_GROUP_EXPERTS=1` routes every row of a step first
and runs each distinct expert once for all the rows that chose it — measured **31.44 against 30.93
(+1.6%)**, because at four conversations the routes overlap too little to matter. It is bit identical.

**Where this belongs in the delivered launcher**: `--parallel 4` is what a serving workload should run.
The single-conversation decode number (19.6-19.7 tok/s) is the right number for one request's latency;
**31.4 tok/s is the right number for throughput on these four cards.**

## The expanded (262 B) path: the probe says 6x, the engine says 6x slower

`docs/experiments/expand8-probe-formats.md` measured a lossless IQ3_S expansion into a 262 byte block and
got **487.9 GB/s against the packed form's 81.1** on this same card - a 6.0x. The engine already carries
that format end to end: `iq3_expand_kernel`, the `MAYA_GLM_IQ3_EXPAND=<MB>` pool plus
`MAYA_GLM_IQ3_EXPAND_LIST=<file>` of `device layer expert` triples, `exp_ptr` in `MoeDev`, and
`rows_dot_exp21` in `moe_gate_up_kernel`. So it was measured on a real decode, and **it is 6.2x slower,
not faster**:

| experts expanded | decode | `moe_gate_up` |
|---:|---:|---:|
| 0 (delivered) | **19.64 tok/s** | 7.98 ms |
| 4 | 19.70 | — |
| 412 (101-105 a card) | **6.19** | **49.53 ms** |

The token md5 is unchanged with four experts and changes with 412, so the format itself is exact; what
collapses is the kernel. **The author's own comment on the branch says why**:

> R75b: one row a warp, like the probe that measured 1.77x (**rows_dot_tab's 2 rows a warp share the
> activation load but put two dp4a chains in one warp - measured 3.4x *slower* than packed**, so the
> shape matters more than the saved loads).

**So the 6x belongs to the probe's kernel shape, not to the format.** `rows_dot_exp21` gives a warp one
row and calls it twice (gate, then up), which re-reads the activation and re-runs the k loop for the same
super-block; it also reads `exp_blob` through a run-time pointer, so every weight load loses its address
space — the same trap R6 recorded at 15% and this page records at 5x under "the code-generation trap".

**A run-time branch is enough to lose it**: expanding 4 experts already leaves the token stream
bit-identical but the branch is taken for those 4 experts only, which is why it costs nothing; expanding
412 puts ~3.4% of the routes on the slow path and takes decode from 19.6 to 6.2.

**What would make it real**: a `rows_dot_exp21` shaped like the probe — N rows a warp with one
activation load shared by them, and the row base precomputed from a compile-time-selected pointer. That
is kernel work, not a switch, and it has to be measured against the packed path before anything is
claimed. **Nothing of it is in the delivery; the format stays packed.**

**The 4-bit (136 B) variant is also unbuilt**, and it is the only one that would fit: 20.6 GB for the
whole model against 22.8 GB free across four cards, where the 262 B form needs 120.5 GB. Its probe
figure is 235.7 GB/s (2.9x the packed path), so if anyone does the kernel work, that is the format to
do it for.

## `MAYA_GLM_SPEC_HEAD=3`: how the split is grouped, not just where it is cut

Every arm that tried to make the compute denser lost, and the reason is in the round trip. This one
changes the round trip's shape instead, and it is the only post-campaign change that paid.

The split's four cards are divided into a head group and a tail group, and `spec_head_parts` chooses
how many cards are in the head — **the default is `n/2`, so four cards become two head parts and two
tail parts.** `MAYA_GLM_SPEC_HEAD` overrides it.

| `SPEC_HEAD` | head / tail cards | decode, 512 output | decode, 1024 output |
|---:|---|---:|---:|
| 1 | 1 / 3 | 14.74 | — |
| **2 (default)** | 2 / 2 | **19.65 / 19.67** | **19.30 / 19.37** |
| **3** | **3 / 1** | **19.87 / 19.92** | **19.61 / 19.65** |

**+1.2% at 512 output and +1.6% at 1024, with the two arms fully separated and repeatable.** The token
md5 is unchanged, so the answer is identical — only the schedule moves.

**It only works with the delivered `--layer-split 12,23,34`.** Pairing three head parts with any other
cut loses badly: `11,22,33` measures **17.97** and `12,24,36` measures **16.97** at the same
`SPEC_HEAD=3`. So the grouping and the cut have to be chosen together, which is why the split sweep
alone never found this — the two were being scanned one at a time.

Nothing else in that family moves it: `MAYA_GLM_SPEC_HOP` at 3 or 4 is 19.64 / 19.69, `SPEC_TAIL_PIPE=1`
19.86, `SPEC_HEAD_RING` at 2 or 4 gives 19.89 / 19.91 (inside the noise of the 19.88 baseline). It is
`SPEC_HEAD` itself.

## The configuration layer is exhausted too

Four more knobs were swept and none of them is worth 2%. Recorded so that nobody re-runs them:

| knob | result | verdict |
|---|---|---|
| `--kv-streaming on` vs `off` | decode **20.38 against 20.51** (−0.63%), prefill −0.2%; 31 more slots bought nothing | keep `off` |
| `--prefill` 5504 arm against the delivered 4736 arm | **+0.51%** prefill, stable (ABBA over 8 arms, groups fully separated) but under the 2% bar | keep 4736; the arm is **903.4** on natural text if the bar ever moves |
| `--layer-split` re-sweep | delivered `12,23,34` still best; `auto` and every variant are 20–29% worse | unchanged |
| prompt length (2K–32K) | short prompts are **not** faster; fill/drain is **77.2 / 76.6 / 62.5 / 45.2 / 33.5%** against a `(n+3)/n` prediction of 75 / 75 / 60 / 42.9 / 30 | expected flow-shop behaviour, not a knob |

**Three facts from the sweep worth keeping:**

1. **Prefill does not depend on output length.** The same configuration measures 898.4 / 897.8 / 896.6 at 256 / 8K / 32K output — within 0.1%. Any prefill number can be measured with a short run.
2. **Natural-text run-to-run scatter is 0.1–0.4%**, against 0.04–0.1% on the repetitive synthetic prompt. **A 0.5% claim needs multiple arms on natural text**, which is why the 5504 arm above is reported with eight.
3. **Steady per-chunk walls** for the four real chunk sizes: 4096 → 3257 ms, 4736 → 3503, 5504 → 3882, 8192 → 5245. Together with `α = 1.00 s/chunk` and `β = 0.520 ms/token` these give T* = 4577, consistent with the measured optimum landing in the 5504 arm.

## The repeat cycles were an artefact of the test prompt

**Every decode number earlier in this page was measured on a prompt that was a bare run of token
ids - `GEN 256 temperature=0 100,8019,15938,...` - with no `[gMASK]<sop>`, no `<|user|>`, no
`<|assistant|>`. The model was never told what it was answering, and it degenerated into repeating.
The periods the page records (3 and 103 for greedy, 160 and 171 for sampled) are properties of that
degeneracy, not of the engine or the context length.**

`pack/tokenizer/chat_template.jinja` is in the pack and starts with `[gMASK]<sop>`. Tokens:
`[gMASK]` = 154822, `<sop>` = 154824, `<|system|>` = 154826, `<|user|>` = 154827, `<|assistant|>` =
154828, `<|observation|>` = 154829. Note that **154827 is one of the ids that `--serve` treats as an
end-of-turn**, which is why a bare-prompt run that drifts into emitting `<|user|>` gets cut short.

With a real chat prompt (system + a question about attention mechanisms + `<|assistant|>`) the output
is ordinary Markdown and does not cycle at all:

| output length | decode | draft acceptance | distinct ids |
|---|---:|---:|---:|
| 256 | 19.18 | 84.3% | 169 / 256 |
| 512 | **18.90** | 82.7% | **512 / 512** |
| 1024 | 19.17 | 84.6% | **1024 / 1024** |
| 4096 | **17.84** | 79.2% | 1017 / 4096 (no period above 30%) |

Acceptance falls slowly with length (85% at 1K, 79% at 4K) because the text gets harder to predict -
which is the normal behaviour, and the opposite of the artefact's floor. **So the real decode is
17.8-19.2, not the 16.5-20.5 the repeat-cycle tests produced.**

**What this invalidates, and what it does not:**

- **Prefill is unaffected.** It only encodes the prompt; every prefill number in this page stands.
- **Decode numbers must come from chat-formatted prompts.** The table in the sampled section is a
  measurement of the artefact and is kept only as a record of the mistake.
- **`MAYA_GLM_NGRAM_DRAFT=1` is out of the delivery configuration.** On the real chat prompt it costs
  **0.73%** (19.225 without against 19.085 with, two runs each, groups fully separated: 19.19-19.26
  against 19.06-19.11). It is worth +23.7% only on the degenerate cycle, and a properly formatted
  prompt does not produce one. It now defaults to 0 in `tools/run_mayal_final.sh`.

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
