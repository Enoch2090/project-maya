# Decode HC/router round 5, 2026-12-15 (wt-d1 on integrated main f490d818)

Base: `f490d818` (merged main: round-4 down k-outer + top-10 cached best + decode-ops), lead's clean 32K
**39.48 tok/s (25.33 ms/token), prefill 1995.0 tok/s**.  Goal: 40 tok/s (~-3.5 ms/window).

## up: eight designs measured, current kernel stays (11.2 ms/window)

All graph-timed T=8 warm, vs current 85 us:

| design | us |
| --- | --- |
| current `gr_up_multi_kernel` (160 blocks x 256, 64 rows/block, 8 rows/warp) | 85.1 |
| block width COLS=4 / 8 / 32 | 85.6 / 91.8 / 127.8 |
| transposed shared lo + dot8t (engine) | 0.142 vs 0.120 ms/layer |
| one warp per column, 1 barrier | 91 |
| weights of 8 rows in registers | 232 (spills) |
| row-per-warp (1280 blocks, shared lo) | 182 |
| row grouping R=2 / R=4 | 174 / 287 (spills) |
| lane-per-row (BLOCK=32/64/128/256) | 166.9 / 173.8 / 191.0 / 191.3 |
| two rows/warp, 16-lane groups (bitwise identical) | 106.6 |

The two-row design (lanes 0..15 row A, 16..31 row B; a_l = p_l + p_{l+16} = the old 32-lane tree's mask-16
step, then xor 8,4,2,1; mixed/R_out diff 0 for T=1,3,6,8) cuts shuffles 320 -> 128/warp and weight loads to
3 uint4/pair, but the duplicated shared-lo reads across the lane halves and 24 FMA/pair-token make it 25%
slower.  up is already the best of the eight shapes tried; reaching 40 needs a different engine (WMMA/matrix
path) or fusing up into the mixer/expert GEMM, not another lane mapping.

## norm: 640-thread kernel for T>1 (`MAYA_HC_NORM_NT=256` restores 256; T=1 keeps 256)

`gr_norm_multi_t<NT>` in `src/kernels/cuda/fused_gr.cu`: same arithmetic, NT threads per token (NT=640: QN=4
float4 per thread, 16-register vn, 20-warp reduction).  `bench_norm` (graph, T=8): 8x256 **33.8 us** ->
8x512 24.5 (-28%) -> **8x640 22.3 us (-34%)**; two-kernel bitwise 54.5 us and split-64 49.6 us were slower.
The reduction order changes with NT: `rs` is bitwise equal, `xn` differs by <=1 ulp (max 3.6e-7); the token
stream is identical (md5 below).  T=1 keeps the original 256-thread kernel (single block; bitwise for
single-token windows; run-to-run T=1 window times varied by +-8 ms across runs regardless of this choice).

Profiled 32K (T>1, ms/window), p4 (f490d818) -> p6 (norm 640 for all T):

| item | p4 | p6 |
| --- | --- | --- |
| hc0 norm (GDN, inc. PLE) | 4.26 | **3.65** |
| hc1 norm | 3.20 | **2.58** |
| hc0/hc1 down | 2.25 / 2.27 | 2.26 / 2.28 |
| hc0/hc1 up | 5.76 / 5.43 | 5.77 / 5.43 |
| router gemv / top-10 | 3.83 / 4.43 | 3.80 / 4.41 |
| plan / doorbell | 2.72 / 2.17 | 2.71 / 2.16 |
| **total HC+router+plan+PLE** | **36.84** | **35.57** (-1.27) |

Clean 32K (standard command, `MAYA_TOPK_OLD=1`, warm), same environment:

| run | decode 128 tok | tok/s | ms/token | T>1 verify / window | prefill | md5 |
| --- | --- | --- | --- | --- | --- | --- |
| p4 (f490d818) | 3309.0 ms | 38.7 | 25.85 | 154.62 / 159.43 | 1936.2 | 4eb9440... |
| p6 (norm 640 all T) | 3291.7 ms | 38.9 | 25.72 | 151.65 / 156.38 | 1977.8 | 4eb9440... |
| p7 (final: T=1 uses 256) | **3245.0 ms** | **39.4** | **25.35** | **148.78 / 153.67** | **1989.3** | 4eb9440... |

128 tokens all `T 1236`, md5 `4eb944084f67f8a9280dd7fe91239286` identical to baseline / `/tmp/det1.out`.
Clean T>1 verify varies by ~+-3 ms/window between runs (p4/p6/p7 T>1: 154.62 / 151.65 / 148.78; the lead's
own f490d818 clean measured 3242 ms vs our p4 3309 ms), so the profiled per-op norm change (-1.27 ms/window)
and the clean p7 vs p4 delta (-64 ms total, -5.8 ms/window on T>1) bracket the real gain; in the lead's
environment 39.48 + this change should land at about 39.8-40.0 tok/s.
