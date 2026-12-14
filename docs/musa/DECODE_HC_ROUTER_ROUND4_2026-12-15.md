# Decode HC/router round 4, 2026-12-15 (wt-d1 on integrated main 352091f4)

Baseline: integrated main (`352091f4`: round-3 parallel plan + batched PLE + decode-ops Q6K/attention), clean
32K 38.61 tok/s (25.90 ms/token), prefill 1923.0 tok/s.  Goal: 40 tok/s.  Per-op profiled baseline on this
tree (ms/window, T>1): up 11.2, down 6.7, norm 7.5 (hc0 4.25 incl. PLE + hc1 3.20), top-10 4.37,
gemv 3.82, plan 2.70, doorbell 2.18.

## Landed

### 1. down split kernel: k-outer loop order (`MAYA_HC_DOWN_OLD=1` keeps the old order)

`gr_down_split_kouter_kernel` in `src/kernels/cuda/fused_gr.cu` swaps the two loops: token k outer, chunk q
inner, so token k's 10 KB x tile is read back to back (hot in L1 across the block's 8 warps, which all read the
same x for their rows).  Per (k, q) the dot8 and its place in token k's accumulation order are unchanged, so
partials/lo/inject are **bitwise identical** to the old kernel (`bench_up4`: diff 0/2560, 0/32).

`bench_up4` (graph, T=8, warm): down_cur + reduce **102.3 us -> 73.8 us** (-28%).  Rejected: no weight cache
104.5 us; split8 (TILE=1280) 69.5 us but not bitwise (lo diff 2240/2560, max 2.3e-9).

### 2. top-10: cached local best (`MAYA_ROUTER_OLD=1` keeps the old kernel)

`route` in `src/kernels/cuda/native_router.cu` now caches each lane's (value, expert) across ranks; only the
winning lane rescans after clearing its value, every other lane's best is unchanged.  Rank best/expert,
tie-break, winning-lane accumulation of `selected_sum` and the weights are exactly the old kernel's; bitwise
equal on random and tied logits (`bench_top10_4`: 60.1 vs 66.9 us, -10%).

## Measured and rejected

`bench_top10_2/3/4` (graph, 8 tokens):

| variant | us |
| --- | --- |
| current kernel (A) | 64.8-66.9 |
| cached local best (V3, landed) | 60.1 |
| float-only tie-break shuffles (V2) | 70.4 |
| fmax tree local max + value scan (V1) | 93.0 |
| ballot expert pick | 124.9 |
| local bitonic sort + shared merge | 299 |
| local sort + shuffle merge | 156 |
| sort + ballot merge | 228 |
| local sort only (separate kernel) | 120 (vs base 21) |

Floors: noop 3.8 us; base (load + softmax normalize + 3 warp sums) 21.0 us, of which 16 expf ~= 8 us.  The
"66 -> ~20 us" target is unreachable: base alone is 21 us.  Local 16-pair sort costs 100 us in a kernel on its
own (register pressure/spills), shared merge scans cost ~3.6 us/rank (worse than the 10 shuffles), and ballots
cost ~0.4 us each.

`bench_up4/up5/up6` (up, graph T=8): row-per-warp (10240 rows, 1280 blocks, shared lo) 182 us; block width
COLS=4 85.6, COLS=8 91.8, COLS=16 85.1 (current), COLS=32 127.8 us; row grouping R=2 174 us, R=4 287 us
(weights of several rows in registers spill); all bitwise equal.  Current up stays.

`bench_doorbell`: 80 KB mapped-host x publish, scalar 18.4 us vs float4 13.3 us (-28%), fence+seq without x
8.0 us.  The float4 form was tried in `doorbell_publish_kernel` and **reverted**: the engine crashed mid-decode
(rc=139 after 58 tokens, different token stream), so float4 stores to the mapped host span are not safe here;
doorbell stays scalar (2.17 ms/window).  Skipping the copy needs a host-pool protocol that does not read x.

## Acceptance (p4: 352091f4 + the two landed changes)

Profiled 32K (T>1, ms/window) baseline -> p4: down hc0 3.34 -> 2.25, down hc1 3.36 -> 2.27 (total 6.70 ->
4.52, -2.18); top-10 4.37 -> 4.43 (profiled noise; bench -0.33); everything else unchanged.  Total
HC+router+plan+PLE 38.93 -> 36.84; profiled T>1 verify 178.46 -> 176.58 ms, window 183.38 -> 181.45 ms.

Clean 32K (standard command, warm): decode **3309.0 ms = 38.7 tok/s (25.85 ms/token)** (lead's merged-main
baseline 38.61 tok/s / 25.90 ms/token); prefill 1936.2 tok/s; T>1 verify **154.62 ms**, window **159.43 ms**;
128 tokens md5 `4eb944084f67f8a9280dd7fe91239286` identical to baseline.  Down in-engine 0.0697 -> 0.0469
ms/layer (-33%), matching the bench.  Clean totals of the two runs differ by only -6 ms (clean runs vary by
tens of ms); the profiled per-op numbers are the reliable measure.
