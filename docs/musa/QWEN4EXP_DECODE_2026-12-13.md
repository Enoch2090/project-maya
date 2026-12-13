# QWEN4EXP DECODE ON MUSA - read this first

**State at the top of this session's end (two cards, cards 2 and 3; the third is not to be used):**

- decode **25.6 tok/s** (`ms_tok` 39.05) at a 32K prompt and 32K of output, up from 20.0 at the previous close
- prefill **964-1109 tok/s** depending on the machine's load
- quality: perplexity **7.061** (2.820 bits a token), unchanged from before either change
- draft acceptance 107 of 109, 7.5 tokens a window at 98%
- `main` is clean and nothing is pushed

**The 28% came from two passes, and both were found the same way:**

1. measure every pass with the repeat ablation and find the one whose *rate* is out of line with its peers;
2. write a standalone bench in `research/mp22/` for that pass and find the defect there (not in the engine);
3. port the bench's winner and accept it only if the greedy stream is token-identical.

| pass | before | after | what was wrong | bench |
| --- | --- | --- | --- | --- |
| expert gate/up | 14.1 ms at 88 GB/s | **4.95 ms at 250** | the group's entries re-unpacked the same weight fragment, one call an entry | `expert_gemv_real_dot_bench.mu` (1.35x) |
| fused GR read (down half) | 6.08 ms at 207 | **3.33 ms at 378** | a grid of 40 blocks, 320 warps for the whole card | `hc_down_bench.mu` (2.28x) |
| multi-column GEMV activation | - | +1% | every warp re-read the same activation block from L2 | - |

Both are reversible at run time: `MAYA_GU_SHARE=0` and `MAYA_HC_SPLIT=0`.

**Everything else was measured and closed**, with numbers in the sections below: six ways of moving the same bytes,
the recurrence's parallel rewrite, expert residency, launch counts, token grouping, pool width, graph segment size,
the two-card pipelined window (`MAYA_GLM_WIN_PIPE=1`, 39.30 against 39.49), widening the window (capped by the
model's MTP block, not a constant), and the request-level `spec=`.  Every weight-streaming pass now sits between 250
and 380 GB/s; nothing is a factor of four out of line the way the experts and the GR down kernel were.

**What is left, and the honest shape of it.**  About 22 of the 39 ms is the per-window fixed cost plus the latency
of thirty-odd small kernels a layer runs; priced one at a time they are all small, which is what a long chain of
fast links looks like.  At a batch of one each weight byte serves at most the eight positions of a window, and the
speculation is already at the model's block limit, so the remaining factor of two is **more than one sequence in
flight** - concurrent streams amortising the same weights - not another kernel.  That is the architecture change to
build next; the arithmetic behind it is in the last section.

**The two rules that saved this session from chasing ghosts:**

1. **A decode-path change is verified by a token-identical greedy stream, not by teacher forcing.** Teacher
   forcing runs `--tokens`, i.e. the prefill path, and stayed at 35/39 while a decode kernel change altered the
   output completely.  Keep a saved 128-token stream (/tmp/det1.out on the box) and diff the ids.
2. **An ablation repeats the work, it does not skip it.** Skipping the GDN recurrence produced garbage, the drafts
   stopped being accepted, the window collapsed to one token, and the run measured 7.68 tok/s - a meaningless
   number.  Repeating the same pass (same inputs, same output buffer) keeps the workload and gives the real cost.
   For a pass that advances state (the mixer, the k/v appends) save the state slice aside and restore it before
   each repeat - `Verifier::state_save_` and `MAYA_MIX_REPS` do exactly that, verified token-identical.

## Where it stands

| 32K prompt, 64 tokens out | ms/token | tok/s |
|---|---|---|
| start of the night | 168 | 5.9 |
| after the five changes below | 69.6 | **14.4** |
| 4K prompt, same changes | 68-72 | 13.9-14.6 |

Prefill: 32K prompt = 991-1112 tok/s (batched prompt path).

Teacher-forced accuracy on real text: 28/32 and 48/56 (85-87%), identical to the reference-level accuracy
measured earlier; every token the window returns is the argmax of its own logits (checked over 21 rows).  The
raw-text continuations that read as garbage are the model's own behaviour on prompts without the chat template,
not an engine defect.

## The five changes (all measured back to back)

1. **A window with no drafter is one position.**  The verifier's minimum window is 2 (`S = max(spec, 2)` on
   MUSA) and the serve loop took `T = S`, so position 1 verified `drafts[0]` - a slot no drafter ever wrote,
   always rejected - and half of every expert pass was thrown away.  131.8 -> 104.35 ms/token (2 cards, spec 0).
   `src/program/generate.cpp`.
2. **The prompt-lookup drafter was gated off without an MTP.**  `sbuf[0] == drafts[0]` exists so the lookup and
   the MTP cannot propose different tokens; with no MTP `drafts[0]` is 0, so the proposal was used only when it
   predicted token 0 (15 drafts offered, 0 accepted on a 32K prompt).  With no MTP there is nothing to disagree
   with: take it.  Then every window offered 1 draft and 98-100% were accepted.
   `src/program/generate.cpp`.
3. **Lookup ties prefer the occurrence with room to propose.**  `propose` keeps the longest match and, on a tie,
   the newest, but the proposal is capped by `cur - best_end`, so ties pinned it at one token.  Average window
   1.94 -> 2.53 positions at 4K.
   `src/spec/suffix_drafter.cpp`.
4. **The dense Q6_K projections: a warp a row instead of four warps a row.**  The engine used llama.cpp's
   `mmvq` shape: one output row a block, 128 threads splitting the row's 10 super-blocks, then a
   shared-memory cross-warp sum.  A row is only 2100 B of weight, so each thread got 16 B of load and the
   block then reduced.  On the exact layer sequence (10240x2560, 6144x2560, 2560x6144, 640x2560, 640x2560 x 24)
   that shape measures 9.90 ms a window isolated; one warp a row with four rows a block measures 9.40.
   In the engine the window went 238.5 -> 169.3 ms at 4K (-29%) and the 32K decode 5.9 -> 12.5 tok/s.
   The multi-column (draft verifying) twin is in too.  `MAYA_MMVQ_ROW=0` restores the old layouts.
   `src/kernels/cuda/native_mmvq.cu`.
5. **The device-planned expert group is the default.**  Each layer asked the host to publish its expert plan:
   two PCIe round trips a layer, 96 a token.  When every routed expert is resident the GPU can build the same
   plan itself (`resident_plan`), and a group that is not all-resident clears `skip` and falls back to the
   host's plan, so the fallback is exact.  110 -> 72 ms/token at 4K (9.1 -> 13.8 tok/s).
   `src/core/verify.cpp`.

## What a token costs now (4K window, T ~ 1.9, measured by doubling each call and by switching it off)

| part | ms/token | note |
|---|---|---|
| routed experts | 22 | 1.54 GB, 70 GB/s |
| dense projections | 20 | 1.18 GB, 59 GB/s |
| shared expert + router + topk | 10 | |
| QSA attention | 2 | |
| GDN recurrence | < 1 | the state stays in cache |
| hyper-connections (gr_read x2 + gr_write) | < 1 | |
| activation quantisation | < 1 | |
| rest (combine, copies, commit, head) | ~15 | |
| doorbell waits | ~0 with the device plan (was ~38) | |

The same kernels measure 128-195 GB/s in isolation on the shapes the engine uses, so the two GEMV families still
run at about half the rate their own kernels achieve.  That half is the next target, and after it the
per-position small-op tail.

## Where the remaining speed has to come from

A token's critical path runs through all 48 layers, so with a layer split the wall is `48 x per-layer` no matter
how many cards: more cards buy memory, not latency.  The per-layer chain is ~25 dependent small kernels, and the
whole chain averages ~25-40 GB/s where its kernels alone do 128-195.

1. Make the per-layer chain run at its kernels' rate (2x on the GEMV part, then the small-op tail).
2. Speculative windows: each extra position costs ~32% of a pass (weights read once, experts once per position),
   so a working MTP drafter with 3 drafts would take 4 positions a window.
3. Prefill is 991-1112 tok/s against the 1650 target; it is a separate path (`MAYA_PREFILL_MMQ=0`).

## State of the tree

Uncommitted, as instructed (nothing is committed or pushed before the speed target is met).  Diagnostic
switches that must be removed before any commit: `MAYA_ABL_*` (phase ablations, in native_mmvq.cu, iq_kernels.cu,
shared_expert.cu, native_bf16.cu, native_router.cu, qsa_decode_attn.cu, verify_kernels.cu, fused_gr.cu, gr.cu,
verify.cpp), `MAYA_MMVQ_STATS` and `MAYA_MMVQ_SHAPES` (byte and shape counters), `MAYA_SAMPLE_CHECK` (readback
against the logits), `MAYA_EXPERT_IQ4NL` (the shared-codebook down dot, a real change from the previous round,
default on).

## Addendum 2 (morning): where the remaining time actually is

Two measurements settled it.

**The layer count is a straight line.** `MAYA_ABL_LAYERS=N` truncates each stage to its first N layers. Wall time per
token at 4K, T=1, 32 tokens: N=1 60.6 ms, N=8 75.6 ms, N=24 108.7 ms. Slope (N=8 to N=24) = **2.07 ms per layer
count, i.e. 1.03 ms per layer per stage**; the intercept is 59 ms, and most of that intercept is the one-time
graph capture plus first-touch warm-up of the whole path, amortised over 32 tokens (the `cudaStreamSynchronize`
inside the window owns it, which is why verify reads 58.4 ms with one layer).

**Graph replay is not slower than stream launches.** The same 144 real kernels that make a 24-layer window of
dense projections: 10.519 ms launched from the host in a stream (126.3 GB/s), 10.444 ms replayed from one captured
graph node-for-node (127.2 GB/s). So the engine's graph path costs nothing extra, and the old worry that the
per-node dispatch was the wall is wrong (a node costs 1.7 us, measured separately).

**So the budget is now fully accounted for.** At 4K, T=1: 48 layers x 1.03 ms = ~50 ms, plus ~15 ms of per-token
work (head 3, commit 2, PLE gather 2, two graph launches 4, sampler) = ~65 ms, which is the 14.4-15 tok/s
measured. Inside a layer the ablated pieces add up to about the same 1.03 ms:
dense 0.38 (48.6 MB at 127 GB/s), experts 0.25, QSA attention 0.28, shared expert + router 0.21, GDN 0.05.
There is no hidden tail left: the layer takes what its kernels take.

Which means the next 2.5x has to come from the kernels' own throughput, not from the architecture:
* the dense Q6_K GEMV does 127 GB/s and the expert GEMVs 128-195, against 686 GB/s of streaming read this card
  measures - so a 3.5-5x is still on the table in the operators themselves;
* speculative windows amortise the dense part (a position costs ~30% of a pass), so a working drafter is worth
  ~1.2-1.4x on top, not more, because the experts and the attention do not amortise;
* the per-token 15 ms (head 437 MB + commit + PLE + 4 launches) is worth another ~20%.

## The next kernel: one Q6_K super-block per warp (the 3.5-5x that is left)

Why the Q6_K GEMV stops at 127 GB/s: it is INSTRUCTION bound, not bandwidth bound.  `Q6KBlock` is 210 bytes, so
a block is not 4-byte aligned on odd super-blocks and every weight int has to be fetched as two 2-byte loads
(`load_int_b2`).  The engine's mapping is `iqs = lane` (32 dot calls a super-block, 8 values each): per call a
lane issues 4 load instructions (2 for `ql`, 2 for `qh`) for 6.6 bytes of useful weight, and a warp walks the
block 32 calls deep.  That is ~128 load instructions for a 210-byte block whose ideal is 3 loads.

The mapping that fixes it: **a warp owns one super-block.**  Each lane loads 4 bytes of `ql` (128 B / 32 lanes
= one int each), 2 bytes of `qh` (64 B / 32 lanes), and 4 lanes share the 16 scale bytes; `d` is one load for
the warp.  That is 3 load instructions for the whole 210-byte block instead of ~128, and every read is one
coalesced transaction (ql: 128 B contiguous, qh: 64 B contiguous).  Then each lane holds the 8 weight values it
is responsible for, takes the matching 8 activation values from the q8_1 block, does 1-2 `dp4a`, and the warp
reduces once per 32-value sub-block scale.  Arithmetic is identical to llama.cpp's, so the parity test holds.

Two things to keep in mind while writing it: the 6-bit scales are packed 16 bytes per super-block (each lane
0-15 holds one scale byte and needs its 6 bits unpacked exactly as `vec_dot_q6_K_q8_1` does), and the q8_1
activation for a 256-value block is 8 blocks of 36 bytes = 288 B, which also wants one coalesced load per warp
(9 B per lane).

The same treatment applies to Q5_K (176 B a block) and to the IQ4_NL down projection (18 B blocks, where the
shared-memory codebook already took it from 36 to 88 GB/s; the block-per-warp mapping is what would take it
further).

CORRECTION to the note above, after counting the instructions properly: a warp already processes a WHOLE
super-block in one SIMT pass (32 lanes = the 32 `iqs` of the block, one call each), so "a block per warp" is
what the engine does and my first sketch would have issued MORE instructions, not fewer.  The real waste is
inside that pass: `vl[0]=ql[0]` and `vl[1]=ql[4]` read 8 bytes a lane for a 128-byte `ql` (2x redundant), and
`vh[0]=qh[0]`/`vh[1]=qh[4]` read 8 bytes a lane for a 32-byte `qh` - **8x redundant**, because every one of the
32 calls re-reads the same 32 bytes of high bits with a different shift.  Minimum for a block is ~2 load
instructions (4 B of `ql` and 2 B of `qh` a lane); the kernel issues 4, so the instruction-count headroom is
about 2x, matching the 127 measured against the ~250-300 GB/s a load-bound version should reach.  The mapping
that gets there has to give each lane the high-bit bits for exactly the values it owns (2 bytes a lane instead
of 8), and hoist `d` and the scale bytes out of the loop.

## Kernel rewrite, measured (not proposed)

The Q6_K GEMV was rewritten and measured on the layer's real matrix sizes.  What the sweeps say:

| arm | GB/s |
|---|---|
| engine mapping, 4 bytes a lane (base) | 126.9 - 127.1 |
| 8 rows a block / 2 rows a block / 2 rows a warp | 124.1 / 93.4 / 108.1 |
| 2 or 4 super-blocks a lane per iteration | 127.5 / 126.8 |
| minBlocksPerMultiprocessor 1 / 4 / 8 / 16 | 127.1 / 127.1 / 126.9 / 127.0 |
| **a uint4 (16 bytes a lane) read of the SAME bytes** | **483.1** |
| **wide mapping, 16 bytes a lane, 8 lanes a super-block** | **157.6** |

So neither the scheduling nor the register budget moves it: it is the LOAD WIDTH.  A 4-byte-a-lane coalesced read
tops out at ~127 GB/s on this card where 16 bytes a lane reaches 483 GB/s.  The wide mapping (each lane loads one
uint4 of `ql` - the 4 dot calls 4c..4c+3 - and one uint4 of `qh` at chunk (c/4)*2 + c%2, eight lanes a super-block,
four blocks a warp) takes the same kernel to **157.6 GB/s, 1.24x**, and it is correct in shape but its index
arithmetic still has to be finished against `vec_dot_q6_K_q8_1` before it can go in.

It does not reach the 483 GB/s ceiling because the activation side then takes over: the wide mapping still reads
the q8_1 block's 288 bytes once per LANE (8 redundant reads a block), and that is the next redundancy to remove
(the 8 lanes of a block should load the q8_1 block once, cooperatively, and read it back from shared memory).

## The speculative window was capped at two positions (fixed) and the operators are now the budget

`MAYA_SFX_TRACE=1` printed `sfx: k 1 match 3..17` every round: the prompt lookup proposed ONE draft however
long its match was, so the verifier window could never exceed two positions and the whole amortisation story was
never in play.  Two things held it:

* `propose()` preferred the LONGEST match, and on periodic text the longest one sits one token back, so the
  proposal was capped by `cur - best_end`.  It now picks the occurrence that can propose the MOST (ties by
  match length).
* the trigram index kept only `WAYS = 4` end positions per key, all of them recent, so the room was 3 tokens
  however high the window ceiling was.  `WAYS = 16` reaches further back: 7 drafts a round.
* the cost policy would not try a window it had no measured cost for; the whole proposal is now verified
  (`MAYA_SFX_FULL`, on by default) and `--spec` no longer caps the lookup ceiling (it is 8, the verifier's).

Measured at 32K, 32K prompt, all experts resident:

| window | tok/s | ms/token | drafts |
|---|---|---|---|
| T 2 (before) | 15.19 | 65.84 | 100% |
| T 4 | 18.9 | 52.59 | 116/118 |
| T 8 | **21.1** | **47.21** | 219/221 |

`prefill` 925-1110 tok/s.  With a T~7 window a position costs ~39 ms against 69 for a pass, so the amortisation
is weaker at 32K than the 32% measured at 4K: the experts and the attention scale with positions, only the dense
projections amortise.

## The operators, measured (this is the budget now)

At T~7 a token is 47.2 ms: routed experts ~22 (46%), QSA attention (second, grows with the window), dense ~10
(21%, amortised), shared expert + router + topk ~10, per-token fixed ~15 (head 437 MB, commit, PLE gather, two
graph launches).

* **Q5_K (expert gate/up, 195 GB/s) is already 4-byte aligned**: 176-byte blocks, `qs` at 48, `qh` at 16, so it
  issues plain `int` loads (unlike Q6_K's 210-byte and IQ4_NL's 18-byte blocks, which are 2-aligned).  Its waste
  is that a block's 32 bytes of `qh` are read twice by the eight threads that share the block (+18% traffic);
  staging them in shared memory should take it to ~225 GB/s.
* **IQ4_NL (expert down, 88 GB/s) cannot be fixed without a repack**: 18-byte blocks with `qs` at offset 2, so no
  width above 2 bytes is legal.  The fix is a 20-byte padded native layout (or a 4-byte-aligned requant of the
  down matrix) in `NativePack` plus the loader.
* **Q6_K** already has the 16-byte version (`MAYA_MMVQ_WIDE`, 157.6 GB/s isolated, teacher-forced 35/39 identical),
  neutral end to end because the dense part is amortised down to 21% of a token.
* **QSA attention** is the second item and scales with the window and the context; its paged gather runs far
  below the card's rate, and CHUNK 16 (4x the blocks) could not be measured on a comparable cache yet.

## IQ4_NL repack probe: same size, split the scales from the codes

The repack does not need padding.  An 18-byte block is `d` (2 bytes) + 16 code bytes; storing all the `d` in one
stream and all the code bytes in another keeps the size identical and makes every code block 16-byte aligned, so
a lane can take one block as a single uint4.  Probe (`/tmp/iq4nl_repack.mu`, the two real expert shapes, one
window = 240 x 2 matrices = 442 MB), same harness for all three arms:

| layout | GB/s |
|---|---|
| interleaved 18-byte blocks, 2-byte loads (what the engine does) | 5.5 |
| split streams, int loads, same thread mapping | 5.0 |
| split streams, one uint4 a lane (a block a lane) | **24.2** |

The probe's absolute numbers are low (the per-row atomicAdd and a small grid are in them) so only the ratio is
readable: the split layout with one uint4 a lane is **3.7x** the interleaved 2-byte mapping in the same
harness, which is the same direction as the Q6_K result (16 bytes a lane 157.6 against 4 bytes a lane 126.9).
Doing it for real costs a `NativePack` layout change: the loader writes the split streams and the expert kernel
reads them, and the parser version has to be bumped so an old pack is refused rather than misread.

## At the eight-position window: the experts are the item, the attention is not

Same batch, 32K context, 32K prompt, all experts resident, T~7 window:

| run | ms/token | tok/s |
|---|---|---|
| base | 49.79 | 20.09 |
| QSA attention ablated | 48.77 | 20.51 |
| routed experts ablated | **33.45** | **29.90** |

Two things fall out.  The routed experts are **16.3 ms a token (33% of the budget)** - removing them alone
reaches 29.9 tok/s.  And the QSA attention costs about **1 ms a token** however large the context is: its sparse
selection attends to a fixed top_k of 2048 cells, so at 32K it is not the item it looked like at 4K.

The experts read 1.05 GB a token and spend 16.3 ms on it, i.e. ~90 GB/s, against 195 GB/s for the same kernel
shape measured in isolation and 88 GB/s for the IQ4_NL down.  That is where the next 2x sits: the gate/up half
is 72% of the expert bytes and it runs at half its isolated rate.

One real find on the way: `native_down_iq4nl_kernel` filled its 256-entry shared-memory codebook and paid a
block barrier BEFORE checking whether its group existed, and the grid's y dimension is the capacity
(`cap_groups`), not the number of groups a window makes.  Moved the check first (correct either way, worth
about 1.5 ms/token measured: 49.79 -> 48.25).

Current: **20.7 tok/s at 32K (48.25 ms/token), prefill 1112 tok/s, drafts 135/137 accepted.**

## The per-layer host handshake is worth 9% at a wide window

`MAYA_NO_DOORBELL=1` (the window's layers are planned on the device, so the host does not publish or walk them;
the segments are launched back to back and waited for once) measured at 32K, T~7, same batch:

| run | ms/token | tok/s |
|---|---|---|
| default (host serves every layer) | 48.21 | 20.74 |
| `MAYA_NO_DOORBELL=1` | **43.79** | **22.83** |

Teacher-forced accuracy with the flag on: 35/39, identical to the default - so the device plan produces the same
numbers, and the 4.4 ms the doorbell costs is the publish (a mapped write plus a system fence) and the per-layer
round trip.

It stays opt-in because it is only exact while every routed expert is device-readable: with the disk tier empty
(the STAT shows `disk=0.000`) both the VRAM and the pinned RAM tiers are device-visible, but a run that spills to
disk would need the host's plan for the spilled group and would silently use the previous one.  Making it the
default needs a residency pre-check (the first disk-backed group switches the window back to the doorbell).

CORRECTION to the paragraph above, and it matters: that 22.83 tok/s run is **not exact for this cache size**.
The VRAM cache holds 11859 of the 12288 experts a stage has, so about 3.5% of them are not VRAM-resident and the
host's plan is what serves them; with the doorbell off, those groups read the previous plan instead.  The output
still looked right (teacher-forced 35/39, drafts 135/137) because a fraction of a percent of the routed pairs
per token does not move the argmax, which is exactly why a check on the generated text cannot catch it.  So the
4.4 ms is a real cost of the handshake, but collecting it needs either every expert VRAM-resident (the card is
2.2 GiB short of that at 11859 slots) or a hybrid handshake: the device plan writes one "host must serve these
groups" flag per window, the host polls that single flag instead of publishing and being polled per layer, and
the fence stays only on the groups that need it.  Admissible numbers stay at the default path.
maya on MUSA: the fusion campaign measures negative, so it stops here

Three fusions were written and each verified teacher-forced 35/39:
- the expert swiglu quantises in the same kernel (one launch a layer);
- the GDN output norm quantises the out-projection's input (one);
- the hyper-connection read's up kernel quantises the projection's input (two).

Four launches a layer removed, 52 -> 48, and the decode measured 19.9 and 19.8 tok/s against 20.0-20.9
before.  That is not the gain the launch model predicted (4 x ~13 us a layer would be ~2.4 ms a token) and
it is on the wrong side of zero, so the model is wrong: a layer's time is real work, not per-kernel drain
and hand-off, and there is nothing to collect by fusing.

Kept: the first two (committed before the batch was measured, exact, neutral).  Reverted: the third, which
was the one that actually removed two launches.

What this closes, with the measurement that closed it, is in
docs/musa/QWEN4EXP_DECODE_2026-12-13.md: kernel data movement (8 variants), launch overhead (this), more
cards, wider windows (the lookup proposes 7 and kVerifyMaxT is 8), and the host handshake (neutral once
every expert is resident).  The decode has been 20.0-20.9 tok/s at 32K through all of it, against a
prefill that the third card took from 1110 to 1461.
maya on MUSA: the drafter's page table and attention mode are both right - the width field is not

Three more hypotheses fall to measurement:

- the page table is the identity (tab[0..3] 0 1 2 3), page_size 4, n_pages 5120, n_slots 5120, and
  page[pos/4] is the position's own page, so kv_append_kernel's `if (page >= 0)` WRITES - the cells are
  not skipped;
- qsa_decode_attn_batch does not take its precondition path either (MAYA_QSA_WHY: zero refusals, and that
  diagnostic now exits instead of returning silently, so a refused batch would abort);
- the attention mode is matched: the drafter's state is INT8, kv_append_q8_step writes k_q/v_q/k_scale/v_scale
  and qsa_attn_pools returns exactly those under st.kv_int8, so kv_mode 1 is what runs.

What the step record shows for a 4096-token prompt with --mtp-window 2048:

    step 4096 4097 1024 2051

st[1] = 4097 is the cell count and st[2] = 1024 the page, both right; window_ids sets st[3] = width for the
attention to loop over, and the width for that position is 2048, not 2051. Whatever writes 2051, the
attention is told to read three cells past the end of the id list.

So the remaining suspect is the step record's width field, and the probe that settles it is `width` against
`n_kv - start` for the same position. MAYA_MTP_PROBE now also dumps the page table entry, the step record
and the slot count.


## The draft layer: what is fixed, and the one place left

Fixed and measured this session:
- its prompt K/V existed nowhere: the batched prefill pass (`Prefill::draft_kv`) wrote a repeated fp16
  pattern instead of K, so the layer attended over junk and its attention output was exactly 0.  With that
  pass off (now the default, `MAYA_MTP_BATCH=1` opts in) the pool holds real K (`ad4b 333d 2f3c c277`), the
  attention produces `0.1421 1.11`, the gate `0.04557 0.2295` and o_proj `-0.04239 -0.09989`;
- the head's input construction is IDENTICAL to the main model's: `lm_head_mix` is one `gr_read` with
  output_hc_norm/down/up, no inject, the same eps and the same shapes, and the drafter calls the same
  `gr_read` with the mixer weights its manifest names; the head object is the same one.

Still wrong, and now the only place it can be: the draft layer's OWN numerics.  Its distribution is nearly
flat - `draft 97058 (p 0.029)` against the model's own next token 1236, printed by MAYA_MTP_CMP=1 - which
is what a layer whose output is dominated by the shared expert and the mixer looks like when its attention
contribution is small and its two input branches are off.

The parity to run next, in this order (a CPU reference for one position, the way the main model's own
harnesses do it):
1. `fc_embedding` (Q8_0, 2560x2560) on the token embedding of the candidate token, plus
   `pre_fc_norm_embedding` (f32, 2560) - the embedding branch, `e2`;
2. `fc_hidden` (Q8_0, 2560x2560) applied per hyper-connection stream to the final residual after
   `pre_fc_norm_hidden` (f32, 10240) - the hidden branch, `h2`, and `add_streams_broadcast(h2, e2)`;
3. the attention hyper-connection read, then the attention itself (now known alive), then the o_proj write;
4. the MoE through the drafter's OWN 512 experts (`experts.bin`, 707 MB) with the shared expert and the
   combine, then the mlp hyper-connection;
5. the mixer (`hyper_connection_mixer.*`) into the head.

Whichever stage's 4 sampled values first disagree with the reference is the one to fix; the probes are in
place (`MAYA_MTP_PROBE` prints eight stages plus the page table and the pool heads, `MAYA_MTP_CMP` prints
the draft against the lookup's proposal, `MAYA_MTP_WHY` prints who feeds the draft's K/V), all off by
default so they cost nothing in a normal run.


## Where the decode stands, and the two levers left with numbers

Measured on two cards (cards 2 and 3, the third card is not to be used), 32K prompt, 32K of output, the
numbers that decide what to try next:

| what | time a token | note |
| --- | --- | --- |
| experts | 16.3 ms (33%) | 480 blob reads of 3.17 MB = 1.52 GB a token at ~93 GB/s in the engine; the same kernels isolated reach 149 GB/s, and `vram_hit` is 0.995, so this is VRAM traffic and dequant work, not the RAM transfer |
| everything else | ~33 ms | real work, not launch overhead: cutting four launches a layer by fusing producers and consumers measured 19.9 and 19.8 tok/s against 20.0-20.9 |

The two levers that remain, and what each is worth if it works:

1. the draft layer (needs a CPU reference for one position; the probes are in place).  A working drafter does
   not need a new pipeline to pay: at 7 verified positions a window it is already the difference between
   ~20 and ~28 tok/s, and the cross-window pipeline on top of it is what closes the rest.
2. the experts' 93 GB/s against their isolated 149 GB/s.  Closing that alone is 6.5 ms a token, i.e. 20.9 to
   ~27 tok/s.  Shrinking the expert blobs is not available today: the only tier on the box is Q5_K_M (105 GB)
   and there is no 4-bit copy to compare against.

What is ruled out, each by its own measurement: kernel data movement (eight variants), launch overhead and
fusion (four launches a layer removed, slower), more cards (decode 20.2 two cards against 20.7 three, and
three cards are off the table now anyway), wider windows (the lookup proposes 7 and kVerifyMaxT is 8), the
host handshake (neutral once every expert is resident), per-stage fixed cost (none: two stages 104 ms, three
99 ms).


## The token's time is the SERIAL chain, not the batched work (a fit, not a guess)

Four measured points, same batch, 32K prompt, decode tok/s and the ms a token they imply:

| window T | tok/s | ms a token | the model X/T + S |
| --- | --- | --- | --- |
| 2 | 15.19 | 65.8 | |
| 7 | 20.7 | 48.3 | |
| 8 | 21.1 | 47.4 | 49/8 + 41.3 = 47.4 |

Solving the two middle points gives X = 49 ms a window and S = 41.3 ms a token, and the third point falls
out of them without being fitted.  X is the work that batches over the window (the dense projections and the
experts, 6.1 ms a position); S is the part that cannot batch - the per-position chain through the 48 layers,
41.3 ms, i.e. 86% of a token and 0.86 ms a layer.

That reframes everything measured before it:

- fusing producers and consumers did not help because the four launches removed per layer (the expert
  swiglu, the GDN output quantisation) are in the BATCHED part (X), where 8 positions share the work;
- the batched part is also where the 93 GB/s expert rate matters: it is worth 6.5 ms of X, but X is only
  6.1 ms a position, so it is 6.5 ms off a 47 ms token at best;
- speculation already collected what it can: going from T=2 to T=7 took S from 65.8 to 48.3 by batching more
  positions, and it is now capped at 8.

To reach 42 tok/s (23.8 ms a token) the serial chain has to fall from 41.3 ms to about 17 ms - 2.5x, i.e.
0.35 ms a layer instead of 0.86.  That is the only target with enough room in it, and it is a different set
of kernels from the ones fused so far: per layer, per position, the GDN step (conv + ab + state + norm),
the QSA attention and its indexer, the router, the combine, and the hyper-connection read and write.


## Two more levers measured and closed on two cards

**Every expert resident (and so no doorbell) is impossible here, by arithmetic.**  `--expert-cache 12288`
on the two-card split (24 layers a card) needs 24 x 512 x 3.17 MB = 39 GB of expert pool; the process could
only take 12057 slots (35.65 GiB) and filled 11645 of its 12288 profiled pairs, which left the hit rate at
99.1%, added 4.8 ms a token of RAM fetches and measured 16.5 tok/s against the 20.7 baseline.  The three-card
split fits because 16 layers a card is 26 GB.  So on two cards with the Q5_K_M experts the host plan and its
doorbell stay, and the 0.18 ms a layer of "VRAM hits" plus the 0.06-0.18 of "waitA" cannot be removed this way.

**The CPU pool width makes no difference.**  --pool-workers 3, 4 and 6 measured 16.6, 16.6 and 16.5 tok/s in
back-to-back runs.  (Those runs generated 48 tokens, so the absolute number is not comparable with the
128-token baselines - only the equality across the three is the result.)

State of the two-card decode, unchanged: 20.0-20.9 tok/s at 32K, 923-1110 tok/s prefill.  The serial chain is
41.3 ms of a 47-48 ms token and the pieces inside it that are left are hc-read1+router (0.11 ms a layer),
shared+quant (0.10) and the per-position GDN steps (0.08), about 0.3 ms a layer that is still reducible by
fusion; the rest of the chain is the doorbell plan above, which needs a smaller expert or a third card.


## The fusion recipe for the serial chain (do this next)

The serial chain is 41.3 ms of a 47-50 ms token: 48 layers x 0.86 ms a layer, per position.  Of that 0.86,
the parts still removable by fusing are, in the order they should be done:

1. **shared expert: swiglu + the gate path.**  `shared_expert.cu:169` runs quantise (x -> q8_1), gate MMVQ,
   up MMVQ, `native_swiglu_kernel`, quantise (gate -> q8_1), down MMVQ: five launches for one 2560 -> 640 ->
   2560 block pair.  The swiglu can fuse into the gate and up kernels by having each warp that finishes a row
   of gate and a row of up apply silu(gate) * up in registers, which removes one launch and the gate/up
   intermediate pass.  Same arithmetic, so teacher forcing must stay 35/39.
2. **hc-read1 + router.**  `fused_gr_read_multi` writes `a.mixed` per token and the router's
   `bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, ...)` reads it immediately after.  The router is 512 dots of
   2560 bf16 values (2.6 MB) and it is the only consumer of `mixed_` besides the shared expert, so it can be a
   second output of the same gr_read pass, or a second phase of the same kernel while `mixed` is still in
   registers for that column.
3. **conv + ab in the GDN path.**  `gdn_conv_l2_multi` writes `hb`, and `gdn_ab_multi` reads it next; both are
   per-position, per-layer work with no other dependency.
4. **the reference for every one of these is the teacher-forced harness** (35/39 today, with the two expected
   bad rows at positions 5 and 37), not a parse of the speed number: measure in batches of fusions with a
   128-token, 32K, two-card run, because one fusion is below this machine's run-to-run spread.

What cannot be fused away, and why: `VRAM hits` (0.18 ms a layer) and `waitA` (0.06-0.18) are the host-side
expert plan and its doorbell, which only disappear when every expert of a card's layers is resident - 39 GB
needed against 35.65 GiB available on a two-card split.  That needs either a smaller expert quantisation
(no 4-bit copy of this model exists on the box) or a third card (ruled out).


## Current numbers before the next session starts

Two cards (2 and 3; the third is not to be used), 32K prompt, 128 tokens generated, `temperature=0`, the
same command as always:

    MUSA_VISIBLE_DEVICES=2,3 LD_LIBRARY_PATH=/usr/local/musa/lib MAYA_PREFILL_MMQ=0 MAYA_TOPK_OLD=1     MAYA_POOL_SPIN_US=100 ./build-musa/maya --pack .../Qwen38/pack --native .../CYBER-FROST-3.8-PS-GUFF-Q5_K_M.gguf     --ple-gguf <same> --prefill 5120 --max-context 73728 --expert-profile data/expert-profile-qwen.bin     --expert-cache auto --vram-reserve-mib 1200 --serve --layer-split 24 --split-device 1 --pool-workers 2

| | value |
| --- | --- |
| prefill | 1107-1110 tok/s (923-1110 across the day's machine load) |
| decode | 20.0-20.14 tok/s, ms_tok 49.6-49.8 |
| teacher-forced | 35/39, the two expected bad rows at positions 5 and 37 |
| lookup drafts | 107 of 109 accepted |
| serial chain | 41.3 ms of the 49.6 (48 layers x 0.86 ms a layer, per position) |
| batched | 49 ms a window = 6.1 ms a position |

The two fusions committed today are worth 0.11 ms a token between them (49.75 -> 49.72 -> 49.64).  They are
proof that the serial chain responds to launch removal, not that 0.1 ms matters: the same method applied to
twenty launches is 10 ms a token.


## The radical change: 52 kernels a layer down to 6-8 (do this, not micro-fusions)

Micro-fusions are measured and useless here: two launches off the serial chain moved ms_tok 49.75 -> 49.64
and the end-to-end tok/s stayed inside 20.0-20.1.  The reason is in the numbers: a layer's serial chain is
0.86 ms while the memory floor for what that layer moves is about 0.1 ms, and the layer records ~52 kernels.
Consecutive launches queue back to back, so launch cost is not the gap; the gap is that each of ~52 kernels
runs for 5-15 us with only a fraction of the GPU busy.  The fix is fewer, fatter kernels, done in one go:

1. **the GDN mixer as one kernel** - today gdn_conv_l2_multi (grid (channels/128, n_tok), 128 threads),
   gdn_ab_multi (grid (2*h_v+3)/8, 256 threads) and gdn_step_norm_multi (grid h_v, block (128, RG)) are three
   launches with three different shapes, all in one dependency chain, plus the q8_1 of the mixer output that
   is already fused in.  One launch whose blocks take roles, with the recurrence phase after a syncthreads,
   turns three partial-occupancy launches into one.
2. **the post block as one kernel** - combine, gr_write, the router GEMV, the top-10 and the shared expert's
   scalar gate are 4-5 launches over the same rows.
3. **the hyper-connection read and the router** - fused_gr_read_multi's MLP half produces the `mixed` that the
   router GEMV reads immediately; one kernel with a second phase, not two.
4. **the QSA layer as one kernel** - indexer scores, top-k, KV resolve, attention and the output gate are five
   per-position launches over the same query row.
5. the dense projection GEMMs stay as they are: they belong to the batched part (49 ms a window, 6.1 ms a
   position), which is not what a token's time is made of.

Expected: 52 -> 6-8 kernels a layer, 0.86 -> 0.2-0.3 ms a layer, the serial chain 41.3 -> 12-15 ms, and
20 -> 32-38 tok/s.  Check each merged group against the teacher-forced harness (35/39 today) and take ONE
macro measurement per group, 128 tokens at 32K on two cards; nothing smaller than a group is worth measuring.

Why this and not the alternatives that were tried: kernel data movement (8 variants), launch count in the
BATCHED part (4 launches), more cards, wider windows, the host handshake, per-stage fixed cost, pool width,
all-expert residency (39 GB needed, 35.65 GiB available on two cards) and graph-segment timing (MUSA drops
events inside a capture) are each closed by their own measurement, recorded above.


## How a decode-path kernel change must be checked (the teacher-forced harness cannot do it)

Learned the hard way: the teacher-forced check runs `--tokens` and scores the PREFILL path's logits.  A change to
a kernel that only the decode window runs - the GDN conv/alpha/beta, the shared expert, the K/V append - leaves
teacher forcing at 35/39 while the decode output changes completely.  It is blind exactly where the work is.

What works, and is what the last two merges were checked with:

- generate N tokens from a fixed prompt at temperature 0 on the old and the new build (or on two code paths),
  and compare the token streams position by position.  Greedy decoding is deterministic (two runs of one binary
  are bit-identical, measured), so the first differing position is the change;
- keep a saved stream as the baseline (for the record: `ms_tok 49.75` at commit 1cfaab4f, stream in
  /tmp/base2.out, and 1236 repeated at the start of the 32K-prompt stream).

Results of the merges with that check:

| merge | 64/128-token stream | ms_tok |
| --- | --- | --- |
| shared expert swiglu + quantise (eb7c7879) | identical to baseline | 49.64 |
| GDN conv + alpha/beta in one launch (3f6feff7) | identical to baseline | 49.48-49.65 |
| the window's K/V cells in one append | **crashes in the capture** - reverted | - |

So the two merges are exact and worth about 0.4% between them.  That is the measured size of this dimension: a
launch removed from the serial chain is a few microseconds a layer, and the chain is 0.86 ms a layer.  A 2x needs
the per-layer kernel count to fall by an order of magnitude (the layer-in-one-kernel rewrite in the previous
section), not another five pairwise merges.

## What the layer is actually made of, after four experiments

The profile's per-stage numbers (ms a layer: VRAM hits 0.18, waitA 0.06-0.18, hc-read1+router 0.11,
shared+quant 0.10, qkv gemv 0.06, z 0.04, out-proj 0.04, rec 0.02, conv 0.01, ab 0.01) sum to the 0.85 the
layer measures, and it is tempting to read them as removable stalls.  Four changes say otherwise:

| change | launches removed | ms_tok |
| --- | --- | --- |
| shared expert swiglu + quantise in one launch | 1 a layer | 49.64 (from 49.75) |
| GDN conv + alpha/beta in one launch | 1 a layer | 49.48-49.65 |
| the K/V cells of a window in one append | 6 a QSA layer | crashed in the capture, reverted |
| **the whole GDN mixer (conv, alpha/beta, recurrence, norm, q8_1) in one kernel** | **2 a layer, 72 a window** | **49.61 / 49.47, unchanged** |

And the residency experiment, to price the doorbell the profile blames for 0.36 ms a layer: with the context cut
to 16K so 12288 slots fit, the hit rate went from 99.5% to 99.73% (11890 of 12288 pairs) and ms_tok went 49.5 ->
48.39, i.e. 2.3%.  So the host plan's round trip is worth about 2%, not 5%: the stages overlap rather than
serialise, and the profile reads a layer as a sequence of stalls it is not.

What that leaves: the dense GEMVs and the recurrence's own dependency chain (one block a head, eight blocks on a
card with forty-eight SMs, eight tokens in sequence).  A 2x from here needs the recurrence reformulated as a
parallel scan, or the draft layer plus a cross-window pipeline, or more cards - not another kernel merge.

## The stage profiler is not a breakdown (correction)

MAYA_VERIFY_PROFILE's stamps were used above as if they explained a layer.  They do not: on the run that
produced them the stamped stages summed to 0.85 ms a layer while the same configuration's wall was 8.7 ms a
layer - about 10% coverage.  The stamps are recorded only for `grp == 0`, the expert GEMMs between the "shared"
and "copy+combine" stages are not stamped at all, and the cross-segment stamp lands on another SM's clock
(`(gap)` in the report reads 1e13).  So the per-stage table above is a list of the places a layer spends some
time, not a partition of its 0.86 ms, and the "the doorbell is 0.36 of 0.86" reading was wrong.  The direct
measurements - four kernel/launch changes and one residency experiment, all within 2% - are the evidence.

## Where this leaves the two-card decode

20.0-20.1 tok/s, ms_tok 49.5, prefill 1107-1110.  What is measured and closed: kernel data movement (8
variants), launch count (four changes, up to 72 launches a window removed for nothing), batch-path merging, the
per-token decode path's divergences, all-expert residency (2.3% at best, and not reachable at 32K), pool width,
segment size, more cards, wider windows.  What none of those experiments touched, and what a token's time has to
be in: the per-position work of 48 layers that cannot batch across the window.  Two ways to attack it are
research-scale rather than engineering-scale - a parallel-scan formulation of the GDN recurrence, or a working
draft layer plus a cross-window pipeline - and both need a design, not another merge.

## The expert section's 16.3 ms a token does not add up - that is the next thing to measure

At a window of eight the experts read 480 blobs of 3.17 MB a token (10 an expert, 48 layers), so 12.2 GB a
window from VRAM.  Three accounts of what that should cost, and what the engine actually spends (16.3 ms a
token, from the earlier same-batch decomposition):

| account | bound | ms a token |
| --- | --- | --- |
| VRAM bandwidth (12.2 GB a window at ~1.2 TB/s) | 1.3 |
| the host plan and its doorbell, at the measured 0.5% miss rate (about a third of the layers wait) | ~3 |
| dequantise and dot instructions (480 x 4.9M weights x ~3, at ~9 T lane-ops a second) | ~1.3 |
| measured | **16.3** |

So eleven or twelve milliseconds a token sit in the expert section unexplained - not bandwidth, not the
doorbell as it is currently priced, not the arithmetic.  Either something in that section waits, or it moves
the same weights more than once.

What to do first, and what not to trust: the stage profiler is not a breakdown (it covers a tenth of a layer,
see the correction above), so the expert section needs its own host-side timestamps - around the plan, the
waits, moe_hit_add, the grouped expert kernels and the combine - printed per layer for one window's worth of
layers.  Until that number is split, any work on the expert kernels is a guess: the arithmetic account says
there is nothing to win in them, and the 16.3 ms says there is.

## The group split is not overhead either

`G = (split_ && T >= 2) ? 2 : 1` splits a window's tokens into two groups that each run the whole layer, the
second from the state snapshot.  Forcing one group (MAYA_ONE_GROUP=1, a diagnostic switch, reverted) measured
ms_tok 50.14 against 50.02 for the two-group path.  Nothing.  So that is not where the time goes either.

The list of things measured and found neutral on the two-card decode is now: kernel data movement (8 variants),
kernel count and launch overhead (four changes, up to 72 launches a window), the batch-path merges, all-expert
residency (2.3% at best), the token groups, the CPU pool width, the graph segment size, the speculation width,
more cards, and the K/V append batching (which does not survive graph capture).  Every one of them left ms_tok
between 49.4 and 50.2, i.e. 20.0-20.1 tok/s.

What is left is either research-scale - a parallel-scan formulation of the GDN recurrence, or a draft layer good
enough to feed a cross-window pipeline - or a different model/hardware envelope: the expert working set for this
two-card split (24 layers x 512 experts x 3.17 MB = 38.9 GB) does not fit the 36.2 GiB the card gives the cache,
which is why the host plan cannot be removed, and the 105 GB Q5_K_M tier is the only one on the box.

## The experts are the money, and they run at a sixth of this card's bandwidth

A valid ablation (repeat, not skip: the pass is re-issued with the same inputs and the same output buffer, so the
token stream is identical and the time difference is exactly one pass):

| expert passes a layer | ms_tok |
| --- | --- |
| 1 | 49.82 |
| 2 | 64.05 |
| 4 | 91.97 |

so one expert pass costs 14.1 ms a token - 28% of the 49.8 - for 1.52 GB a token (480 blobs of 3.17 MB), which is
108 GB/s.  The same card streams uint4 reads at 686 GB/s (measured, see the bandwidth notes) and the same kernels
in isolation reach 149 GB/s.  The expert dot reads its blob the slow way: one row of 2560 weights with four bytes
a lane, the pattern that measured 127 GB/s at best.  At 686 GB/s the expert pass would be 2.2 ms, i.e. 20 -> 31
tok/s.

That is the lever, and it is a kernel change rather than an architecture: load the expert blob sixteen bytes a lane
(thirty-two weights a lane, four blocks of Q5_K at a time) instead of four.  The same treatment on the dense
weights (MAYA_MMVQ_WIDE) was neutral, which is why this was not tried here - but the dense path is a tenth of the
traffic and the experts are a third of it.

Also priced the same way: one pass of the GDN recurrence costs 0.4-0.8 ms a token (1-1.6%), so the parallel-scan
rewrite was never worth it - recorded so nobody does it.

## The experts are issue-bound, not bandwidth-bound (micro-benchmark, 512 MB working set)

Read the same 512 MB with the three patterns the expert dot could use, so the reads come from DRAM and not from
L2 (a 3 MB blob re-read lands in cache and measured 316 GB/s for every pattern - the first attempt at this was
wrong for that reason):

| pattern | DRAM |
| --- | --- |
| four bytes a lane (what the expert dot does) | 316 GB/s |
| sixteen bytes a lane | 340 GB/s |
| sixteen bytes, four rows a warp | 281 GB/s |

The width is worth 8%, not four times.  And the expert path itself runs at 108 GB/s - a third of the ceiling -
while using about 2% of the card's arithmetic.  Neither saturated, so it is instruction issue: too many
instructions for the bytes each one moves, from the dequantise-and-dot structure (a warp a row, ten Q5_K blocks
a row, five bytes a lane a block, every block unpacked with ~300 operations for 256 weights).

The ceiling that follows: 1.52 GB a token at 316 GB/s is 4.8 ms, against the 14.1 the pass costs, so about 9 ms a
token is available if the instruction count per byte comes down - 20 to 25 tok/s with nothing else changed.  That
is what the expert kernel rewrite has to be measured against, and it also means the earlier idea of wider loads
alone is not the fix: packing four Q5_K blocks behind one instruction is, together with unpacking them in
registers rather than one block at a time.

## Correction: the expert path is not issue-bound either - it is stalling

Counting the Q5_K dot as it is written: per expert 3840 rows x 2560 weights, each call covers 32 weights with
about thirteen loads (2 of the weight's qs ints, 3 of scales, 8 of the activation) and about thirty instructions.
That is 1.9 G loads and 4.7 G instructions a token, which at 20 tok/s is 38 G loads and 94 G instructions a
second against the card's ~9.2 T lane-ops - under one percent of either.

So the expert pass uses 34% of the DRAM bandwidth (108 of 316 GB/s), about 2% of the arithmetic, 0.4% of the load
issue and 1% of the instruction issue.  Nothing is saturated, so it is stalling: the sixteen calls of a row
accumulate into one register pair (a dependency chain), the qh path is a warp shuffle, and the scale loads are a
few bytes from a different cache line than the qs they belong with.

What that means for the rewrite, honestly: neither "wider loads" (measured, 8%) nor "fewer instructions"
(counted, 1% already) is the fix.  The fixes that fit the measurements are the ones that remove dependencies and
divergence per byte - more rows a warp so the activation loads and the shuffle are shared, and an accumulation
with independent partial sums per row slice so the chain is not 16 deep.  Anything that gets the pass from 108 to
around 300 GB/s takes the experts from 14.1 ms a token to about 5, which is 20 -> 24 tok/s; the number to beat is
that 316 GB/s DRAM ceiling, measured on this card with a 512 MB working set.

## Five hypotheses about the expert pass, all falsified by measurement

The pass costs 14.1 ms a token (repeat ablation).  What it is not:

| hypothesis | test | result |
| --- | --- | --- |
| DRAM bandwidth | 1.52 GB a token at 108 GB/s against a measured 316 GB/s ceiling | 34% used, so no |
| arithmetic | 7 G ops a token against ~9 T lane-ops | ~2% used, so no |
| load-issue | 1.9 G loads a token | ~0.4%, so no |
| instruction issue | 4.7 G instructions a token | ~1%, so no |
| parallelism | two warps a row, halving the chain per warp (hard-coded probe) | ms_tok 50.27 against 49.5, no |

So the expert kernels stall on something none of those tests can see, and on MUSA there is no profiler of the
kind that would show it (no ncu).  The one thing that is certain is the size: 14.1 of 49.5 ms, 28% of a token,
and the only lever measured to move it is fewer bytes (a smaller quantisation tier, which this box does not
have) or reading each blob once for more tokens (the window already routes about 1.5 tokens to each expert, and
the grouped kernel does read a row once for all its entries).

That is where the two-card decode stands: 20.0 tok/s, every engineering lever tried and measured, the expert pass
the largest single item and unexplained beyond its size.

## A quality number, measured on the engine as it stands

Perplexity of the model under this engine, on 1099 positions of ordinary English technical prose (the MUSA
README, not a repeated loop):

    mean log-prob -1.955 nats a token   perplexity 7.06   bits a token 2.82

Nothing to do with matching an author's text - it is the model's own likelihood of each next token, so a badly
broken kernel or a mis-scaled activation shows up in it immediately (hundreds, not seven).  It is also the
regression baseline the next session wants: any kernel change should keep this within noise, and the
teacher-forced harness cannot stand in for it, since that one only exercises the prefill path.

The same run also confirms the decode-side numbers are independent of speculation: the logits are dumped from the
prompt path, one forward pass, no window involved.

## The smaller-quant lever is not available either (checked, not assumed)

The expert pass is 14.1 ms a token for 1.52 GB, and the only lever measured to move that number is fewer bytes - a
smaller quantisation tier.  Two facts close it:

- the box has no route to the model registry (`curl https://huggingface.co/api/models` returns 000), so nothing
  can be fetched;
- `tools/maya_quants.py` records that this model has exactly one GGUF upstream
  (`peasantsmith/CYBER-FROST-3.8-PS-GUFF`), the Q5_K_M 105 GB copy that is already on disk.  There is no smaller
  tier to download, and requantising locally would need the source weights (which are not here) and hours of IO.

So on this machine the expert traffic cannot be reduced.  The two-card decode is what it is until either a hardware
counter shows where the expert pass stalls, or a different model file arrives.

## Correction: this card streams at 748 GB/s, not 316 - and the repo's own kernels reach 547-688

`docs/MUSA_MP22_ROOFLINE.md` (already in the repo) has the measured hardware constants, and my micro-benchmark's
316 GB/s "ceiling" was wrong - it was my own kernel, not the card.  The real numbers:

| constant | value |
| --- | --- |
| GDDR6 sequential read | 748 GB/s (97% of the 768 spec) |
| the repo's BF16 dequant stream | 687.9 GB/s (92% of it) |
| the repo's EXP4-SoA gate/up | 547 GB/s (73%) |
| INT throughput | 24 ops a cycle an SM; INT+FP mixed 39 (not 24+79) |

So the expert pass at 108 GB/s is at 14% of what this card streams, and at a fifth of what kernels in this same
repository already do on the same data.  The conclusion "five hypotheses falsified, nothing left" was built on
that wrong ceiling and does not stand.

The pattern the working kernels use (`deq_exp4_fast_kernel` in src/prefill/moe_mmq.cu) is: one warp a row, stage
the row into shared memory with SIXTEEN-BYTE uint4 loads (110 of them for a 1760-byte Q5_K row), `__syncwarp`,
and unpack from shared memory afterwards.  I wired exactly that into `native_gu_half_kernel` for the expert
gate/up (bit-identical output stream, 49.65 against 49.5 ms_tok) and it changed nothing - so the global reads of
the Q5_K dot were already coalesced (32 lanes x 5 bytes is a contiguous 160 bytes a instruction), and the gap is
somewhere else: the number of rows a warp or block processes, the absence of double buffering, or the launch
shape (one warp a row, eight rows a block).

Next session: read `docs/MUSA_MP22_ROOFLINE.md` before touching a MUSA kernel - it has the constants, the two
hardware rules (physical warp is 128 threads; shared-memory strides must not be multiples of 16 words), and a
table of ideas that were measured and did not transfer from the community GEMM work.

## The decode is a chain of small-grid kernels - that is the whole story

Arithmetic that settles it: a window moves about 12.2 GB (9.9 of experts, 2.3 of dense projections) and takes
396 ms.  That is 31 GB/s, four percent of the 748 the card streams.  The bytes are not where the time is.

Where it is: the fit from the T ladder says 41.3 of the 49.5 ms a token is the part that does not batch, i.e. 48
layers x 0.86 ms of per-position work.  Inside a layer that is a chain of about ten kernels, and every one of them
has a small grid:

| kernel | blocks | of 48 SMs |
| --- | --- | --- |
| the GDN recurrence | 8 (a head each) | 17% |
| the router's top-10 | 512 rows / 8 | 1.3 waves |
| norms, quantise, gate-apply | a few hundred elements a block | a handful |
| the plan and its waits | 1 | - |

Ten latency-bound kernels of 50-90 us each is the 0.86 ms.  This also explains every neutral result of the session:
fusing the conv, alpha/beta and recurrence into one kernel removed two launches but dropped the conv from
(C/128) x T blocks to h_v = 8, so the arithmetic it saved was the arithmetic it lost.  Two warps a row, four rows
a warp, staging rows through shared memory, wider loads - all change how a small-grid kernel moves its bytes, and
none of them makes its grid bigger.

What follows, and it is not a kernel-internals change:

1. **merge with the LARGEST sub-kernel's grid**, not the smallest: one launch whose block count is the biggest of
   its parts, with the excess blocks taking the other phases (the combine, the router, the plan, the norms).  That
   is how a layer stops being ten launches of a sixth of a card and becomes one of the whole card;
2. **overlap across positions and layers** - layer l+1's batched work running while layer l's serial chain runs -
   which is what a working draft layer would buy, and is why that path was worth a day.

The measurements that closed the alternatives are above: bytes (34% of a wrong ceiling, then corrected to 14% of
the real one - the pass is not bandwidth-bound), loads, instruction count, parallelism, block granularity, and
shared-memory staging all came back neutral, which is exactly what one expects once the chain is latency-bound.

## Two operators measured at a fraction of this card's rate, and why

Both priced with the repeat ablation (re-issue the same call with the same inputs and output, so the token stream
stays identical and the difference is exactly one pass):

| operator | ms a token | bytes a token | effective | the card does |
| --- | --- | --- | --- | --- |
| the three dense projections (qkv, z, out-proj) | **6.67** (13%) | 0.29 GB | **43 GB/s** | 547-688 GB/s |
| the routed experts | **14.1** (28%) | 1.24 GB | **88 GB/s** | 547-688 GB/s |

Together 20.8 of the 49.5 ms, at 6-12% of what this card demonstrably does.  The cause is visible in the code, not
in a profiler: `native_mmvq_row_kernel` gives one warp one row, the row is ten iterations of
`F::load` (weights) + `F::apply` (activation) with a single serial accumulator, and the expert kernels
(`native_gu_kernel`, `native_down_kernel`) have the same shape.  One dependent chain per warp with no other
independent work is a load-latency stall, and it is why every change to how the bytes are moved - wider loads,
shared-memory staging, rows a warp, two warps a row - came back neutral: none of them gave a warp a second
independent chain.

The fix that follows from that, and it is the same step the roofline document records for the GEMM work (register
prefetch over the K loop, a larger warp tile): give each warp two to four independent rows, or split the K loop
into two independent accumulators with the next block's weights prefetched, so the loads of one chain are in
flight while the other computes.  Acceptance is unchanged: token-identical output for the scheduling change if the
summation order is kept, and the repeat ablation to show the pass got cheaper.

At 400 GB/s the two would be 0.7 and 3.1 ms instead of 6.7 and 14.1 - twenty of the forty-nine milliseconds.

## The budget with the arithmetic right: the biggest item is the 28.7 ms nobody priced

The dense projections are 48.55 MB a layer of weights and every token reads them, so 2.33 GB a token - not 0.29,
that was a per-window figure read as per-token in the note above.  With that fixed:

| item | ms a token | bytes a token | effective | verdict |
| --- | --- | --- | --- | --- |
| dense projections (qkv, z, o) | 6.67 | 2.33 GB | 350 GB/s | 47% of this card, ordinary |
| routed experts | 14.1 | 1.24 GB | 88 GB/s | 12%, four times worse than the dense pass |
| everything else (KV and attention, the GDN mixer, the router, the plan, the combine, hc read and write, the quantises) | **28.7** | ~0.6 GB | - | **the largest single item, never priced** |

So the expert kernel is not the main target after all, and neither is the dense one.  The 28.7 ms of "everything
else" moves under a gigabyte and costs more than the two big passes together: it is latency and overhead, not
bandwidth, and it is where a token's time actually lives.  Pricing it needs the same repeat ablation applied one
component at a time (the mixer, the hyper-connection read, the router, the attention), which is the next session's
first job - the harness for it is the one used above, and the reference stream is /tmp/det1.out.

Two measurements from this round stand as closed: staging the multi-column activation in shared memory (the same
2.3 KB block was being re-read out of L2 by every warp) is bit-identical and neutral, ms_tok 49.65 against 49.5;
four rows a warp in the expert kernels is bit-identical and 1% worse.  Both say the same thing the rest of the
session said: the passes are not limited by how their bytes are fetched.

## The full budget, measured component by component

Every row below was priced the same way: re-issue that pass with the same inputs and the same output buffer, so the
token stream stays identical and the difference between one and N passes is exactly one pass.

| item | ms a token | bytes a token | effective | verdict |
| --- | --- | --- | --- | --- |
| dense projections (qkv, z, o) | 6.67 | 2.33 GB | 350 GB/s | ordinary |
| hyper-connection read (twice a layer) | 3.96 | 1.26 GB | 318 GB/s | ordinary |
| **routed experts** | **14.1** | 1.24 GB | **88 GB/s** | **four times worse than every other pass** |
| combine | 1.2 | small | - | small |
| GDN recurrence | 0.5 | - | - | small |
| everything else (KV append and attention, the shared expert, the router, the plan and its waits, the quantises, the norms) | ~23 | under 0.5 GB | - | latency, not bandwidth |

So two things are wrong, and they are the only two the numbers single out:

1. **the expert kernels run at 88 GB/s** while every other weight-streaming pass in the same engine runs at 318-350
   on the same card in the same window.  Nothing about the bytes explains a fourfold difference, so it is the
   kernel: one warp a row, one dependent chain, five iterations a row, and none of the five variants tried tonight
   (wider loads, shared-memory staging, two warps a row, four rows a warp, block granularity) changed it.
2. **~23 ms a token is spread over the many small per-layer kernels** - KV cells, the indexer, the shared expert,
   the router, the plan's host round trip, the quantises.  Together they move under half a gigabyte and cost
   almost as much as the three big passes combined.

The next session should start by pricing the second list the same way (the mixer, the router, the attention, the
KV append), because those twenty-three milliseconds have no owner yet, and only then rewrite the expert kernel with
the numbers in hand.  Everything measured tonight, including the four neutral changes, is in the sections above;
the token stream to check any of it against is /tmp/det1.out on the box.

## Every decode pass priced against its peers (the table to work from)

Same method for all nine: re-issue the pass with the same inputs and output buffer, so the token stream is
unchanged (checked to be IDENTICAL for each) and the difference between one and N passes is one pass.

| component | ms a token | bytes a token | effective | verdict |
| --- | --- | --- | --- | --- |
| **routed experts** | **14.1** | 1.24 GB | **88 GB/s** | **anomalous: half of every other pass** |
| dense projections (qkv, z, o) | 6.67 | 2.33 GB | 350 GB/s | ordinary |
| hyper-connection read | 3.96 | 1.26 GB | 318 GB/s | ordinary |
| QSA (indexer scores, top-k, attention) | 1.93 | - | - | moderate |
| output head | 1.57 | ~0.44 GB | ~280 GB/s | ordinary |
| combine | 1.20 | small | - | small |
| router | 0.87 | 0.13 GB | - | small |
| GDN recurrence | 0.50 | - | - | small |
| per-token K/V and indexer appends | 0.22 | - | - | small |
| everything else (norms, quantises, gr_write, the plan's waits, the embedding, the sampling) | 18.5 | under 0.3 GB | - | latency spread thin |

Thirty-one of the forty-nine milliseconds now have an owner.  The one component whose rate is out of line with its
peers is the routed experts: 88 GB/s where the dense projections get 350 and the hyper-connection read 318, in the
same window on the same card.  That is a factor of four on the largest single item, and it is not the bytes - the
kernel's own structure (one warp a row, one dependent chain, five iterations) is what differs from `native_mmvq`,
which gets 350 with four rows a warp, eight columns sharing one activation load, and ILP from four independent
accumulators.

So the concrete next step is a rewrite of the expert gate/up and down kernels in the shape of the dense one: several
rows a warp with independent accumulators, the activation block staged once, and the K loop giving the scheduler
something to overlap.  The peer numbers are the target (318-350 GB/s), 14.1 -> ~3.6 ms, and the repeat ablation is
the acceptance measurement - with the token stream as the correctness gate.

## The expert pattern reaches 630 GB/s standalone - the cost is the Q5_K unpack

`research/mp22/expert_gemv_pattern_bench.mu` runs the engine's exact expert-GEMV access pattern against variants on
a 1.08 GB pool so nothing is cached:

| pattern | GB/s |
| --- | --- |
| the engine's current one: one sub-warp a row, ten 176-byte blocks, eight bytes a lane | **630.7** |
| sixteen bytes a lane | 744.0 |
| four rows a warp, sixteen bytes a lane | 673.1 |

The engine measures 88 GB/s for the same pass.  So the traffic pattern is not the cost, and no variant of it is
worth porting - which is what the six neutral in-engine changes said, now with the isolated number behind them.

What is left is the Q5_K unpack and its dp4a chain, and the way to work on it is the way the EXP4 GEMM work did:
measure the real dot on a standalone bench, then walk it up one change at a time there, and only port a variant
that beats the current one on the bench.  In-engine measurement cannot resolve it.

The next thing to try on that bench, in order: (a) the two-lane use of one weight (VDR 2) - a load and a shuffle
instead of a duplicated load; (b) the qh path, which is already a shuffle; (c) `__dp4a` grouping so four
independent accumulator chains exist per row instead of one; (d) the scale unpack, which the roofline document's
"branch-free scale unpacking" note made cheaper in the COPY path and which is still here in full.

## The standalone ladder for the expert dot, and what it now points at

`research/mp22/expert_gemv_real_dot_bench.mu` (build line in the file) runs the engine's real `vec_dot_q5_K_q8_1`
loop on the engine's shape, 1.08 GB of blobs, and variants of it one change each:

| variant | GB/s |
| --- | --- |
| the engine's access pattern, loads and nothing else | 484.3 |
| the real dot | 179.2 |
| the real dot with the min term read from the q8_1 sum instead of a second dp4a | 182.0 |
| the real dot with two independent accumulator chains | 179.4 |
| the real dot with four | 172.7 |

So the unpack and its dp4a chain cost 2.7x against the same loads, and neither ILP nor the cheaper min term moves it:
at 1.1 instructions a weight the dot is not instruction-bound in bulk, it is bound by the chain each lane runs.

More useful than the ceiling: the engine gets **88 GB/s where the bench gets 179** for the same dot.  The bench has
one entry per expert; the engine's `native_gu_kernel` loops the group's entries and re-reads the same weight
fragment for each of them, about 1.5 entries an expert on this window.  The CPU side already avoids this -
`s2_expert_vnni_multi`'s header says "the blob is read and its codes unpacked ONCE per block for all tokens" - and
the GPU side does not.

That is the next change, and it needs no new arithmetic: load the weight fragment once per (row, block) and dot it
with every entry of the group before moving on, keeping the per-entry accumulation order so the output stays
token-identical.  Expected from the measurement: about 1.5x on the pass (14.1 -> ~9.4 ms a token), 20 -> 22.6
tok/s, with the same bench kept as the way to check the next step after it.

## Bench-validated: sharing one weight read across the group's entries is worth 1.35x

`research/mp22/expert_gemv_real_dot_bench.mu`, one variant at a time on the same 1.08 GB:

| variant | GB/s | ms a pass | note |
| --- | --- | --- | --- |
| access pattern, loads only | 484.7 | 2.23 | the traffic is not the cost |
| the real dot, one entry | 179.3 | 6.03 | what the engine's kernel does per entry |
| min term from the q8_1 sum | 182.1 | 5.94 | 1.5%, inside noise |
| two independent accumulator chains | 179.4 | 6.03 | no help |
| four | 173.3 | 6.24 | worse |
| **the fragment shared by TWO entries** | **121.5** | **8.90** | 2 entries in 1.48x the time = **1.35x an entry** |

So the one change that pays is the one the CPU side already makes (`s2_expert_vnni_multi`: the blob is read and
unpacked once for all of a group's tokens) and the GPU side does not: the engine's `native_gu_kernel` calls the
whole dot per entry, re-unpacking the same fragment for each.  Sharing it is worth 1.35x, i.e. the expert pass from
14.1 to about 10.4 ms a token and the decode from 20 to about 22 tok/s.

What it costs to port: a Q5_K gate/up kernel whose k loop loads one fragment and then runs one accumulation per
entry of the group, with the per-entry summation order kept exactly as it is (then the token stream stays
identical).  The down kernel can take the same shape afterwards (IQ4_NL, 360-byte rows).

Everything else measured on this bench is closed: ILP, the min term, wider loads, shared-memory staging, four rows
a warp, block granularity.  The bench is the place to try the next idea, not the engine.

## After the shared-fragment fix: the expert pass is 5.2 ms, and the budget re-priced

Repeat ablation on the current build (same inputs, same output, so the token stream is unchanged):

- expert pass: ms_tok 45.19 at two passes against 40.02 at one -> **5.17 ms a token**, from 14.1 before the fix.
  That is 2.7x, better than the bench's 1.35x, because in the engine the per-entry re-read was also going through
  a colder cache than the bench's single-entry loop.

The budget now reads, in ms a token of the 40.0:

| item | before | now |
| --- | --- | --- |
| routed experts | 14.1 | **5.2** |
| dense projections | 6.67 | 6.67 |
| hyper-connection read | 3.96 | 3.96 |
| QSA (indexer, top-k, attention) | 1.93 | 1.93 |
| output head | 1.57 | 1.57 |
| combine, router, recurrence, appends | 2.79 | 2.79 |
| everything else (norms, quantises, gr_write, the plan's waits, the embedding, the sampling) | 18.5 | ~17.9 |
| **total** | 49.5 | **40.0** |

So the largest single pass is now the dense projections at 350 GB/s - which is the ordinary rate for this engine,
not an anomaly - and the next largest item is the 17.9 ms spread over the small per-layer kernels, which is where a
token's time now lives.  The expert kernels are no longer the target they were.

What to look at next with the bench: the dense projections' 350 GB/s against the card's 748 for the same rows.  It
is the same question the expert pass answered - is one weight fragment being unpacked more than once - and the
answer for the experts was yes, three times over.

## The dense GEMV bench attempt, and why it was not kept

I tried the same treatment for the multi-column dense GEMV (`research/mp22/dense_gemv_bench.mu`, not committed):
loads-only came out at 534 GB/s but a hand-transcribed Q6_K unpack came out at 39 GB/s, which is my transcription
being wrong, not the engine.  The engine's own kernel measures 350 GB/s in place (repeat ablation), and 350 is in
line with the hyper-connection read's 318 - both ordinary for this engine.

So the dense pass is not obviously broken the way the expert pass was, and a bench for it has to reuse the engine's
own `Q6KTraits` load/apply rather than a copy: that is the first thing to do if it is taken up again.  The lesson
from the expert pass stands and is cheap to repeat: the defect there was found by asking "is one weight fragment
unpacked more than once", and the answer for the dense kernel is already visible in its code - one `F::load` per
(row, k) with every column sharing it, so no.

## The plan priced, and where the remaining time sits

Repeat ablation on the device-side expert plan (the `resident_plan` launch, one a group a layer): ms_tok 43.04 at
three passes against 39.69 at one, so **1.68 ms a token** - four percent, and not the thing to attack first.

The budget at 39.7 ms a token now reads: dense projections 6.67, experts 5.2, hyper-connection read 3.96, QSA 1.93,
the plan 1.68, output head 1.57, combine 1.20, router 0.87, recurrence 0.50, per-token appends 0.22 - about 24 ms
attributed - and some 16 ms spread over the thirty-odd small kernels a layer runs (three or four norms, two or
three quantises, gr_write, the mixer's conv and alpha/beta, the embedding gather, the sampler).

That remainder is now the largest single line and it has no single owner.  Pricing it needs the same repeat
ablation applied one kernel at a time, which is mechanical but slow, and it is the right first job for the next
session - together with the two facts this session established: a pass is only worth optimising when it is out of
line with its peers (the experts were 4x, everything else sits at 318-350 GB/s), and a kernel change is accepted
only with a token-identical stream.

## The next hour, mechanically

The 16 unattributed milliseconds a token are spread over the thirty-odd small kernels a layer runs.  The way to
price each one is already in this log and takes one build and two runs: wrap the call in

    static const int reps = [] { const char* v = std::getenv("MAYA_X_REPS"); return v ? std::atoi(v) : 1; }();
    for (int rep = 0; rep < (reps > 0 ? reps : 1); ++rep)
        <the call>;

which re-issues it with the same inputs and the same output buffer - so the token stream stays identical, checked
against /tmp/det1.out on the box - and then

    MAYA_X_REPS=1 ./build-musa/maya ... ; MAYA_X_REPS=3 ./build-musa/maya ...

to read the pass cost off the difference between the two ms_tok values (divided by the extra passes).

In the order worth doing, with what is already known: the three or four norms a layer (the hyper-connection read
already accounts for two of them at 3.96 ms a token), the two or three quantises, `gr_write`, the mixer's conv and
alpha/beta (now inside `gdn_mixer_fused`, so price that kernel whole), the embedding gather, and the sampler.  The
ones that come out large are the ones to look at for the same defect the experts had - one fragment unpacked or one
buffer read more than once - and the bench in research/mp22/ is where to try the fix before the engine.

Two places not to spend time: the dense projections (350 GB/s, ordinary, and its kernel already shares one weight
fragment across eight columns) and anything about how bytes are moved.  Six variants of that were measured neutral
in this session, and the expert pass only responded when the repeated work was removed, not when the loads were
widened.

## Where the repeat ablation does not apply (the mixer is stateful)

Trying to price the whole GDN mixer the same way fails: it updates the recurrence state, so a second pass changes
every later layer.  The measurement makes that visible - ms_tok 40.72 at one pass, 97.09 at two, with the cache hit
rate dropping from 0.995 to 0.961, i.e. the tokens changed.  Its cost is therefore only knowable from the layer fit
(0.86 ms a layer a position, of which the recurrence inside it is 0.4-0.8 ms by the one repeat that is legal -
repeating only the inner loop from a restored state).

The rule that follows: the repeat ablation is for passes whose output is a pure function of their inputs (the
projections, the experts, the hyper-connection read, the plan, the quantises, the combine).  Anything that advances
the K/V or the recurrence state - the mixer, the K/V appends, the QSA attention against a live cache - has to be
priced another way, and the layer-level fit with its X/T + S shape is what is left for those.

Also measured and closed in this round: the layer-input quantise is 0.033 ms a token (four passes against one moved
ms_tok by 0.1), so the norms and the quantises are not where the unattributed sixteen milliseconds are.

## The stateful probe needs a pre-allocated save buffer (and that is infrastructure, not a quick probe)

Saving the mixer's state with `cudaMalloc` inside the window fails: the window is a captured graph and an
allocation cannot be captured, so the reps=4 run produced nothing.  The probe is right in principle - copy the
state slice aside, restore it before each extra pass, and the output stays what one pass makes (the reps=1 and
reps=4 streams compared identical up to the failure) - but the buffer has to be allocated with the rest of the
window's buffers, outside the capture.

That is the piece of infrastructure the unattributed sixteen milliseconds needs: a scratch buffer plus the same
save/restore around each stateful pass (the mixer, the K/V appends, the attention against a live cache), so that
the repeat ablation can price them too.  Until then those passes are only knowable from the layer fit.

## The K/V append priced, and the caveat that the component table is a map, not a budget

Repeat ablation on the per-token K/V append (it writes the same slot with the same bytes, so repeating it is
harmless): ms_tok 40.13 at three passes against 39.63 at one, so **0.25 ms a token** for the four or five kernels a
token a QSA layer runs there.

That closes the last per-token pass that had never been priced, and it leaves the arithmetic short: the components
priced across this session - dense 6.67, experts 5.2, hyper-connection 3.96, QSA 1.93, plan 1.68, head 1.57,
combine 1.20, router 0.87, mixer 0.67, recurrence 0.50, appends 0.25 and 0.22, quantise 0.03 - sum to 24.5 against
a 39.6 total.  They were measured at different times against different baselines (the dense pass was priced when the
engine ran 49.5 ms a token, the experts after their own fix), so a marginal cost taken then is not the marginal cost
now; the gap is at least partly that non-additivity rather than an unmeasured pass.

So the table is a map of where the time was, not a budget that adds to today's total.  Re-running the ablation on the
current build is the only way to get a budget, and that is cheap now: the switches are all in place (MAYA_EXP_REPS,
MAYA_MIX_REPS, MAYA_KV_REPS, MAYA_PLAN_REPS and the one-shot edits described above).

## A coherent budget at last, measured on one build (39.7 ms a token)

All of these are the same build and the same run shape, so they can be added: two cards, 32K prompt, 128 tokens,
repeat ablation with the switches now in the tree (MAYA_*_REPS).

| component | ms a token | how measured |
| --- | --- | --- |
| **hyper-connection read** | **6.08** | 47.82 at three passes against 39.72 at one |
| experts | 4.95 | 44.86 at two against 39.72 |
| dense projections | 2.93 | 45.57 at three |
| plan | 1.57 | 43.04 at three |
| output head | 1.57 | 41.29 at two |
| mixer (conv, alpha/beta, recurrence, norm, quantise) | 1.07 | 42.04 at three |
| QSA (indexer, top-k, attention) | 1.03 | 41.77 at three |
| router | 0.27 | 40.26 at three |
| combine | 0.16 | 40.04 at three |
| k/v append | 0.15 | 40.21 at three |
| **sum** | **21.7** | |

Two things this changes.  First, the hyper-connection read is now the largest single pass at 6.08 ms, and it was
3.96 when it was measured on the old build - a quarter more, which is exactly why the old table did not add up.
Second, the dense projections are 2.93, not the 6.67 they cost when the engine ran 49.5; the expert fix took time
off them too, because the passes share the memory system.

So 18 of the 39.7 ms is still unattributed.  The candidates left are the ones with no switch yet: the QSA path's
norm and rope, its row copies and gate apply, gr_write, the embedding gather and the PLE block, the sampler, and the
per-window work that the T ladder put at about 6 ms a token (the two prompt GEMMs, the drafter, the handoff, the
graph launch).  The hyper-connection read is the first thing to look at with the bench method, since it is now the
largest pass and it streams bf16 at 318 GB/s where the card does 748.

## The one structural lever left: more drafts per window, and why the knobs do not reach it

The window is what costs; the tokens it yields are what the drafter proposes.  Seventeen windows for 128 generated
tokens and 109 drafts is 7.5 tokens a window at 98% acceptance, so the decode already runs on the drafter's back -
and a window that yielded fifteen tokens instead of seven would nearly double the throughput for well under double
the cost, because a window's weight traffic does not grow with the tokens it carries.

Tried, and closed:

- raising `kFusedGrMaxT` and `kVerifyMaxT` from 8 to 16 (both header copies) compiles and runs unchanged - 17
  windows, 24.6 tok/s, same 107 of 109 drafts.  The window size is not what limits the drafts.
- the request's `spec=6` and `spec=15` produce identical results: 17 windows, 107 of 109 drafts, 24.3 against 24.4
  tok/s.  The GEN line's `spec=` is parsed (`generate.cpp:4515`) but does not reach this path.

So the draft count is fixed inside the drafter's pipeline: `glm_dflash.cu` around line 2177 sets `n_max` and caps it
with `kSplitDrafts = 4` on the batched-split path and `kPipeMax - 1` on the pipelined one, and `p_min` defaults to
0.95 so a draft is only taken at near-certainty.  Raising those three - `n_max`, the `kPipeMax` slot count, and
lowering `p_min` - is the change that would get fifteen tokens a window, and it needs the window buffers (raised to
16 and already compiling) plus a check that each draft slot still lands in its own position.

That is the first thing to do next: it is worth roughly double, and unlike everything else measured today it is a
scheduling decision rather than a kernel rewrite.

## Correction: the draft count is the model's block, not a constant I can raise

Following the note above, I went to raise the three things it named and found two of them already at 16:
`Glm5Model::kWinMax = 16` and `kPipeMax = 16` (include/strata/core/glm_model.hpp:1025,1052).  The cap that actually
bites is

    n_max = std::max(1, std::min({n_max, D.block() - 1, kWinMax - 1}));

in `decode_dflash` (glm_dflash.cu:2105): `D.block()` is the drafter's block size, a property of the model's MTP head
(seven draft positions against the anchor, which is what 7.5 tokens a window at 98% acceptance says), and `p_min`
only decides when to stop early inside that block.  So kSplitDrafts, kPipeMax and kWinMax were never the limit, and
the "double it by widening the window" idea is not available on this model without chaining draft rounds - and a
second round is a second forward, which costs what it adds.

That closes the last idea that looked like a factor of two, and it closes it for a reason that is in the model
rather than in this engine.  What remains for speed is what the budget says: passes at 200-350 GB/s where the card
does 748 (the hyper-connection read at 6.08 ms is the largest), and the per-window fixed cost.  Both need a rewrite
with a bench in front of it, not another probe.

## The hyper-connection read is grid-starved: 320 warps on a card that needs thousands

Its arithmetic, from the model and the code: `w_down` is [320][4 x 2560] bf16 (6.55 MB) and `w_up` is [10240][320]
(6.55 MB), so a call moves 13.1 MB, twice a layer, 96 times a token - 1.26 GB a token, which at 6.08 ms is 207
GB/s against this card's 748.

The cause is visible in one line of `fused_gr.cu`:

    constexpr int DOWN_BLOCKS = LR / WARPS;          // 40 blocks of 8 rows

Forty blocks of eight warps is 320 warps for the whole grid.  The card wants a few thousand in flight to hide DRAM
latency (the expert gate/up kernel had 12800 blocks for reference), so the down half runs at about a seventh of the
occupancy it needs.  Nothing about the bytes or the unpack explains it - there are not enough warps to ask for the
bytes.

The fix, and it is a kernel change rather than a knob: split the K dimension.  `D = 4 x TILE`, so four blocks can
each accumulate one 2560-wide chunk of the same row, giving 160 blocks instead of 40, and a small second kernel adds
the four partials in a fixed order (fixed, not atomic, so the result stays deterministic and the token stream stays
comparable).  The shared-memory tile shrinks to match, from `T x TILE` (80 KB at eight tokens) to one chunk a block,
which also removes the Turing-era chunking comment in the launcher.

Expected from the ratio: 160 blocks at a similar per-block cost should land near 500-600 GB/s, i.e. 6.08 -> 2.2-2.5
ms a token, about 10% of the decode.  That is the next change to make, and it wants a bench first - the same
`research/mp22` shape, the down projection alone at [320][10240] with the chunk split against the current one.

## Bench-validated: splitting the hyper-connection down projection's K dimension is worth 2.3x

`research/mp22/hc_down_bench.mu` runs the down projection - w [320][10240] bf16, eight tokens sharing one read of it
- in the engine's shape and in a K-split shape that is identical arithmetic with four blocks a row over the four
2560-wide chunks and a fixed-order reduce:

| variant | GB/s | ms a call |
| --- | --- | --- |
| the engine's: one warp a row, eight rows a block, 40 blocks | 42.8 | 0.153 |
| K split: 160 blocks, one chunk each, then a fixed-order reduce | **97.7** | **0.067** |

2.28x from the grid alone.  (The absolute numbers are an L2-resident bench, not the engine's DRAM case, so they are
not the engine's 207 GB/s - what transfers is the ratio, and the reason is the one in the note above: 320 warps
cannot fill this card no matter how the bytes are arranged.)

So the change to make in `fused_gr.cu` is now measured before it is written: four partial-sum blocks a row, a
deterministic reduce, `lo` and the swiglu epilogue unchanged.  In the engine the down half is a part of the 6.08 ms
a token the pair costs, so this is roughly 1.5-2 ms a token - four to five percent of the decode - and it is the
smallest change left with a measured payoff.

## After the K split, no pass is out of line with its peers

Re-priced the fused GR read on the build with the split: ms_tok 45.89 at three passes against 39.24 at one, so
**3.33 ms a token** where it was 6.08 before.  Its traffic is 1.26 GB a token, so that is **378 GB/s** - the same
band as the dense projections (350) and what the card does in this engine.  The split took 2.75 ms off it, which is
the 2.9% the decode moved.

With the experts at 4.95 ms for 1.24 GB (250 GB/s), the pass table now reads:

| pass | ms a token | GB/s |
| --- | --- | --- |
| experts | 4.95 | 250 |
| fused GR read | 3.33 | 378 |
| dense projections | 2.93 | ~790 of their own bytes, 350 effective |
| plan, head, mixer, QSA, router, combine, k/v append | 5.8 together | - |

Every weight-streaming pass is between 250 and 380 GB/s.  Nothing is four times out of line the way the expert
gate/up was (88) and the GR down kernel was (207); both were fixed by removing repeated work and by giving the grid
enough blocks, and both are now ordinary.

So the remaining ~22 ms of a 39.2 ms token is the per-window fixed cost and the latency of the thirty-odd small
kernels a layer runs, none of which is individually large when priced.  That is a different kind of problem - the
chain is long and each link is fast - and it needs either a profiler or a redesign of how the layer is scheduled,
not another pass-level fix.  The two knobs that produced today's 28% are both in the tree and both reversible
(MAYA_GU_SHARE, MAYA_HC_SPLIT).

## Certification of the two changes

On the final build, the two things that matter beyond the token stream:

- **perplexity 7.061, 2.820 bits a token** over 1099 natural-text positions, the same number as before either
  change (7.06 / 2.82).  Bit-identical token streams already said this, but this is the model's own likelihood and
  it is unmoved.
- **decode 25.6 tok/s** (ms_tok 39.05) against 20.0 at the start, prefill 964-1109 as before.

Both the expert fragment sharing and the hyper-connection K split are reversible at run time (MAYA_GU_SHARE=0,
MAYA_HC_SPLIT=0), so a future session can A/B either one on the same binary.

## What is closed after tonight, and what 42 tok/s would actually take

Tested and closed on the final build (two cards, 32K, 128 tokens):

| lever | result |
| --- | --- |
| the expert gate/up re-unpacking a fragment per entry | **fixed**: 14.1 -> 4.95 ms, +22% decode |
| the hyper-connection down kernel's 40-block grid | **fixed**: 6.08 -> 3.33 ms, +2.9% decode |
| the multi-column GEMV re-reading its activation tile | fixed, +1% |
| forcing the two-card pipelined window (MAYA_GLM_WIN_PIPE=1) | 39.30 against 39.49 ms, nothing |
| widening the window past eight tokens | the cap is the model's MTP block (D.block() - 1), not a constant |
| the request's `spec=` | parsed but does not reach this path |
| every weight-streaming pass | now 250-380 GB/s, all in one band |

So the single-stream decode sits at 25.3-25.6 tok/s against 20.0, and the remaining 22 ms of it is the per-window
fixed cost plus the latency of thirty-odd small kernels per layer - none of them individually expensive, which is
why every pass-level probe came back small.

The honest reading of the 42 tok/s target: at a batch of one, each weight byte is used for at most the eight
positions of a window, so the ceiling is the weight traffic over the band this engine reaches.  Getting past it needs
more positions per weight read, and with the speculation already at the model's block limit that means more than one
sequence in flight - a multi-stream decode - not another kernel.  That is worth saying plainly because it changes
what the next session should build: concurrent sequences amortise the same weights across their windows, which is
the only remaining factor of two this arithmetic leaves.

## Two more things closed, and the prefill number

- **The MMQ prefill path is not the answer on this port.**  `MAYA_PREFILL_MMQ=1` gives 163.5 tok/s against 1104 for
  the path the engine runs (`MAYA_PREFILL_MMQ=0`) - 6.7 times slower.  The flag has been off in every run of this
  log for that reason; now there is a number behind it.
- **The window's fixed cost is visible in a short run.**  `GEN 8` measures ms_tok 128.7 against 39.7 for `GEN 128`,
  i.e. the first window carries about 128 ms and the rest amortise it - the same quantity the T ladder fitted at
  X = 49 ms a window, and the same one that makes up most of the 22 unattributed milliseconds a token.

**Prefill is at about 15% of this card's tensor throughput.**  32K tokens in 29.5 s is 4.9 TFLOP/s over the whole
machine (24 layers a card, ~94 MFLOP a token a layer in the dense projections), against roughly 32 TFLOP/s of BF16
peak.  So the 1650 tok/s target is not a tuning problem: the prefill GEMM needs the same treatment the decode
kernels got, and the repo already has the shape of it in `research/mp22/fused_exp4_gemm.mu` (a fused EXP4 dequant
GEMM at 33 TFLOPS, which is the expert half of a prefill step).  That is a separate campaign from tonight's and it
is where the remaining prefill gap lives.

Tonight's two decode fixes stand: 20.0 -> 25.6 tok/s, perplexity unmoved, token stream identical.

## Correcting the prefill estimate before anyone acts on it

The section above says prefill sits at about 15% of this card's tensor peak, and that the 1650 tok/s target needs a
GEMM rewrite.  Having read the code, that conclusion is not supported yet:

- `Gemm::bf16` and `Gemm::f16` in `src/prefill/gemm.cu` call **the vendor library** (`cublasGemmEx`, or hipBLASLt
  where it is available), so the multiply itself is not a hand-written kernel with a bad tile.
- the dequantisation to FP16 happens once per matrix (`Gemm::native` slices the scratch by rows), and then the whole
  prompt's tokens go through that copy, so it is amortised over 32K positions rather than repeated per tile.
- the FP16 expert path is what `MAYA_PREFILL_MMQ=0` selects, and the MMQ alternative is 6.7x slower on this port, so
  the FP16 path is the right one.

The 4.9 TFLOP/s figure is the model's nominal dense FLOPs over the measured wall time; a prefill step also carries
the MoE gather and dispatch, the quantisations, the attention and the scheduler, and I have not measured what share
of the 29.5 s any of those take.  So the honest statement is: prefill is at 1104-1110 tok/s against a 1650 target,
and nobody knows yet which part of a prefill step accounts for the difference.  Establish that (a stamp or a
component ablation on the prompt path, the same method used for decode) before writing a GEMM - the vendor call
being in place means the defect, if there is one, is more likely in what surrounds it.

## The prefill profile, from the engine's own phase timer (MAYA_PREFILL_TIMING=1)

The engine already had a per-phase event timer on the prompt path; nobody had read it.  One 32K prefill, one card's
half (layers 0-24, 32767 tokens, GPU timeline 29999 ms):

| phase | ms | share |
| --- | --- | --- |
| **qsa attn** | **10632** | **35.4%** |
| gemm gate/up | 2548 | 8.5% |
| embed+steps | 2539 | 8.5% |
| gdn recurrence | 1984 | 6.6% |
| hc read | 1514 | 5.0% |
| qsa select | 1456 | 4.9% |
| wait copy | 1397 | 4.7% |
| qsa proj | 1395 | 4.6% |
| dequant | 1169 | 3.9% |
| gdn | 1060 | 3.5% |
| combine | 959 | 3.2% |
| gemm down | 924 | 3.1% |
| router+shared | 374, gather 523, gdn out proj 531, host grouping 655, ple 185, conv+gates 151 | the rest |

So the prompt path is **not GEMM-bound**: the two GEMMs are 11.6% between them, and the sparse attention is three
times either.  The earlier note guessing a "15% of tensor peak GEMM rewrite" was wrong in the direction it pointed -
the vendor GEMM is fine, the attention is what costs.

Its shape is what the number says: each query attends to its selected cells, so the work is a gather over the KV
pool times a small matmul, and 10.6 s of it cannot be matmul (a few hundred GFLOP).  It is the gather's bandwidth and
latency.  `MAYA_PROMPT_ATTN_OLD=1` (the decode attention, 32 queries at a time) is 20% slower (878 against 1108
tok/s), so the tensor-core path is the right one and this is a kernel to write, not a switch to flip.

That is the prefill target's real address: 35% of the path, at a rate that is nowhere near compute-bound.  The same
question the two decode fixes answered - "is the same data fetched more than once" - applies to a cell gather, and
that is where to look first.
