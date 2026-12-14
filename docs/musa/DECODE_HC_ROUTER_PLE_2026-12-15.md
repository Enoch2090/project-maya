# Decode HC/router/plan/PLE round, 2026-12-15 (wt-d1, on 4c273267)

Follow-up on the 2026-12-15 speedup doc: the decoder's per-window (`T>1`) overhead outside the MoE/shared
experts was profiled again as **HC read (up 11.2, down 6.7, norm 6.4-7.5) + router (gemv 3.8, top-10 4.4) +
plan 4.9 + doorbell 2.2 + PLE 1.6-2.5 ms/window**. Two of these were cut; the rest were measured against
candidate rewrites and kept as they were because the rewrites measured slower (data below).  Final numbers:
clean decode **35.9-36.2 tok/s** (two runs of the same tree) vs 35.09 baseline, T>1 verify **-2.6 to -3.7
ms/window**, HC+router+plan+PLE profiled total **42.56 -> 38.96 ms/window**.

## Landed

### 1. `resident_plan`: parallel build (`MAYA_PLAN_OLD=1` restores the old kernel)

`resident_plan_kernel` (verify_kernels.cu) spent **0.103 ms/layer** (4.9 ms/window) in its single-thread
build loop. Graph timing of variants (`bench_hc7`): current 79 us, same-serial 32/128/256 threads 78-81 us,
thread0-writes-everything 221 us. The barriers were cheap (~0.18 us each, `bench_shfl`); the cost was one
thread's serial loops over shared ints, and a single thread's shared access costs ~130-200 ns on MUSA.

The new kernel has every entry find its expert's first occurrence and its rank among earlier equal entries
itself (parallel, `n <= 128`), and both prefixes (first-occurrence flags, group sizes) are Hillis-Steele
scans over shared ints. Group order (first occurrence) and entry order inside a group are unchanged, so the
plan's contents are identical to the old kernel's.

Measured (profiled 32K, ms/layer): **0.1028 -> 0.0616** with the thread0-prefix version, then **0.0564** with
the parallel-scan version (2.71 ms/window).  The second change only bought ~5 us/layer: after the parallel
build the remaining time is spread over the per-entry scans, shared atomics, the writes and the kernel's
fixed cost, not a serial prefix.

### 2. Decode PLE: one batched block per window (`MAYA_DEC_PLE_BATCH=0` restores per-token)

At layer 1 the window's tokens ran `ple_block` one by one. Key and value projections read their weights once
per token: the pack's PLE key is BF16 52.4 MB ([2560, 10240]) and the value BF16 13.1 MB ([2560, 2560]); for
T=8 that is ~524 MB per window just for the two projections, plus ~6 kernels per token for the pointwise part.

The new decode path runs, for the window's tokens (tb..te):
- `bf16_gemv_fp32_mmvf_multi` for key (or `native_quantize_q8_1` + `native_mmvq` for a GGUF-native key),
- `bf16_gemv_fp32_mmvf_multi` for value,
- `native_ple_postops_batch` (already existed for the prompt path; documented as element-for-element T single
  calls of `native_ple_postops`, history advanced past T tokens),
and `gr_write` for the tokens before it.

Per-token history snapshots are no longer copied every window (T x 368 KB). The window-start history
(`ple_hist0_`, 368 KB) is copied once and the window's normalized rows are kept (`ple_qn_`, T x 10240 floats);
at commit `native_ple_hist_restore` rebuilds the history of the state after `commit` tokens from the two
(element for element what T history advances would have left). Non-batch paths (T=1, `MAYA_DEC_PLE_BATCH=0`,
non-native postops) also fill `ple_qn_` so the commit path is the same for every T.

Measured (profiled 32K): hc0 norm layer (contains the layer-1 PLE) **0.1351 -> 0.0959 ms/layer**; the PLE
share of that bucket drops from ~1.72 to ~0.78 ms/window. Token stream identical (md5 below).

### Final profiled total (p3, parallel-scan plan + PLE batch, ms/window)

hc0 norm 4.27, hc0 down 3.34, hc0 up 5.76, hc1 norm 3.20, hc1 down 3.35, hc1 reduce 0.40, hc1 up 5.44,
router gemv 3.83, router top-10 4.37, resident_plan 2.71, doorbell 2.17, tail 0.12 = **38.96 ms/window**
(baseline 42.56).  Profiled runs carry ~8 us per stamp node and vary by +-4 ms/window between runs; the clean
runs are the acceptance numbers.

## Measured and rejected (kept as-is)

All are graph-timed on the card (`bench_hc5`, `bench_u2`, `bench_up3`, `bench_shfl`, `bench_route2`), warm:

| candidate | current | rewrite | note |
| --- | --- | --- | --- |
| up: transposed shared lo + dot8t (bank-conflict theory) | 0.120 / 0.114 ms/layer | 0.142 / 0.134 (engine) | slower; reverted |
| down: same transposed tile (per token, 16 barriers) | 0.070 ms/layer | 0.078 (engine) | slower; reverted |
| up: one warp per column (1 barrier, no g) | 85 us | 91 us | slower; mixed also differed (order kept, so not kept) |
| up: weights in registers across tokens (`bench_up3`) | 85 us | 232 us | 32-128 roving regs spilled |
| down: explicit `float4` x loads (`dot8f`) | 102 us | 139 us | slower |
| norm: 1 barrier (rs recomputed per thread) | 34 us | 37 us | slower |
| norm: one block, warp per token, no barrier | 34 us | n/a | graph instantiate failed (too many registers) |

Microbenchmark prices used to rule out hypotheses (`bench_shfl`, graph timing, 1 block 256 threads):
noop 4.4 us; 20 dependent `__shfl_xor_sync` (4 warp sums) **1.0 us** (~50 ns each, not the 0.5 us that the
top-10's 66 us would suggest); `__expf` 16 3.7 us; 32 dependent shared loads 4.2 us (~130 ns each);
8 `__syncthreads` 1.4 us (~0.18 us each).

Top-10 kernel (`route`, 66.9 us/layer = 4.4 ms/window) was taken apart (`bench_route2`, 8 tokens):
noop 3.8; full 66.9; no `__isnanf` 66.3; no `expf` 59.4; no rank loop (loads+max+expf+sum) 21.8;
that without expf/isnan 13.7; rank loop without shuffles 45.5; without the int tie-break shuffle 48.4;
without local rescans 52.1; all four removed 14.1 us.
So: **not local memory** (16 scalars 65.4 vs array 66.9 vs shared 78.4 us; all three gave identical
ids/weights); not `isnan`; `expf` 7.5 us; rank loop ~45 us = shuffles ~21 + per-rank local rescan ~15 +
rest ~9 us. MUSA's scalar/compare latency is what makes the per-rank dependent chain expensive (~10 ranks x
(15 compares + 10 dependent shuffles)); a shared-memory, one-barrier-per-rank selection with a local sort
(or a ballot-based expert pick instead of the int tie-break shuffle) is the next candidate, not a small tweak.

Router gemv (512x2560 bf16, T=8): 50 us warm graph / 0.080 ms/layer in the profiled run. The bf16 multi-row
kernel with ROWS>1 was already measured slower for the router shape earlier (0.080 -> 0.118 ms/layer).

## Acceptance (clean 32K, standard command, warm page cache)

`--experts-from-gguf on`, `--prefill 5120 --max-context 73728 --serve --layer-split 24 --split-device 1
--pool-workers 2 --expert-cache auto --vram-reserve-mib 1200`, env `MAYA_PREFILL_MMQ=0 MAYA_TOPK_OLD=1
MAYA_POOL_SPIN_US=100 MAYA_DECODE_TIMING=1 MAYA_SPLIT_TIMING=1`.

| run | decode (128 tok) | tok/s | ms/token | T>1 window mean (ms) | prefill tok/s | token md5 |
| --- | --- | --- | --- | --- | --- | --- |
| 4c273267 baseline (lead) | ~3647 ms | 35.09 | 28.49 | ~176 (clean) | 1703.2 | 4eb9440... |
| + plan (thread0 prefix) + PLE batch (c2) | 3538.1 ms | 36.2 | 27.64 | 172.14 | 1702.4 | same |
| + plan parallel scan (final, p3) | 3564.0 ms | 35.9 | 27.84 | 173.21 | 1703.5 | same |

The two clean runs agree within ~1 ms/window (profiled T>1 verify: 191.50 baseline -> 188.25 with plan v1 +
PLE -> 192.19 final; the profiled runs vary by +-4 ms/window from host noise, so the clean runs are the
acceptance numbers).  Final commit: `fe9faabd`.

128 tokens all `T 1236`, md5 of the token ids `4eb944084f67f8a9280dd7fe91239286` (same as `/tmp/det1.out`).
