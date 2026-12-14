# Decode HC/router round 6, 2026-12-15 (wt-d1 on integrated main a35ffe03)

Base: `a35ffe03` (main with round-5 norm 640 kernel; lead's clean 32K **40.0-40.3 tok/s (24.81-25.01
ms/token), prefill 2091-2093, ppl 7.066**).  Goal: 42 tok/s (about -7 ms/window).

## Q8 HC weights: benchmarked, not landed (does not reach the target)

Prototype (`bench_q8`, `bench_q8b`, T=8, graph): quantize w_up/w_down/w_inject bf16 -> per-32-block signed
int8: 8 uint32 words + f32 scale + int32 bias correction.  Signed dots use the native
`__musa_dot8_u32` (38.1 lane-dots/cycle/SM) with the exact bias identity
sum_i a_i b_i = dot8(a+128, b+128, 0) - 128*(sum a + sum b) - 4*128*128 collected per 32-value block
(block sums stored at quantization time as wcorr = 524288 + 128*sum_w and xcorr = 128*sum_x).

- **down_q8** (split-4 chunks, warp a row, lane -> blocks l, l+32, l+64; 3 dp4a/lane/row-token):
  down_cur + reduce **73.9 us** -> down_q8 + reduce **56.4 us** (no x quant), **64.4 us** incl the warp-per-block
  quantize kernel (8 us).  Numeric error on lo: rms 1.6e-3, relative 2.2e-4, max 4.3e-3.
- **up_q8** two mappings: 2 rows/warp 16-lane groups **106.6 us**; full-lane (words l, l+32, l<16: l+64)
  **127.5 us**; both slower than the current bf16 up **84.8 us** (the 2-row prototype's mixed comparison was
  buggy; timing is the point).  Up q8 does not pay off: per row-token it needs 3+ byte-word loads, block
  scales/sums and the same warp reduction, while the bf16 kernel already runs 16 FMA + 4 shared loads + 10
  shuffle/adds for the same row-token.
- Why the lead's 4x expectation does not materialise: bf16 -> int8 is only **2x** fewer weight bytes (minus
  40 B/32-value scale+bias overhead -> 1.6x); and HC up/down are **not bandwidth-bound** (up reads 6.55 MB in
  85 us = 77 GB/s; down 6.55 MB in 74 us = 89 GB/s on a ~450 GB/s card) - they are instruction/latency-bound.
  int8 removes FMA work only where K per warp is large (down's 4x fewer dot-ish instructions -> -24%); up's
  K=320/row is already small and the byte/scale bookkeeping costs more than it saves.
- Engine estimate if down_q8 were landed: ~-0.4..-0.6 ms/window for +0.4 GB VRAM and ~1.5 s startup
  quantization; not worth it for this round, so **Q8 is not in the engine** (`bench_q8b` is the reference).

## Landed: compile-time T specialization of the up kernel

`gr_up_multi_t<TT>` in `src/kernels/cuda/fused_gr.cu`: the same kernel with the token count as a template
parameter, so the token loop unrolls without the runtime `if (k >= T) break` guards; dispatched for T=1..8
(`MAYA_HC_UP_OLD=1` keeps the runtime-T kernel).  `bench_tspec`: up T=8 **79.1 vs 85.1 us (-7%), bitwise
equal** (mixed/R_out diff 0).  (The same experiment on down was slower - 97.3 vs 73.9 us - so down stays
runtime-T.)

Profiled 32K (T>1, ms/window), p6 (a35ffe03) -> p8:

| item | p6 | p8 |
| --- | --- | --- |
| hc0 norm / hc1 norm | 3.65 / 2.58 | 3.66 / 2.59 |
| hc0/hc1 down | 2.26 / 2.28 | 2.27 / 2.28 |
| hc0/hc1 up | 5.77 / 5.43 | **5.48 / 5.16** |
| router gemv / top-10 | 3.80 / 4.41 | 3.84 / 4.40 |
| plan / doorbell | 2.71 / 2.16 | 2.71 / 2.16 |
| **total HC+router+plan+PLE** | **35.57** | **35.07** (-0.50) |

Clean 32K (standard command, `MAYA_TOPK_OLD=1`, warm):

| run | decode 128 tok | tok/s | ms/token | T>1 verify/window | prefill | md5 |
| --- | --- | --- | --- | --- | --- | --- |
| p7 (round 5) | 3245.0 ms | 39.4 | 25.35 | 148.78 / 153.67 | 1989.3 | 4eb9440... |
| p8 (this build) | **3237.2 ms** | **39.5** | **25.29** | **148.90 / 153.95** | **2082.2** | 4eb9440... |

128 tokens all `T 1236`, md5 `4eb944084f67f8a9280dd7fe91239286` identical to baseline / `/tmp/det1.out`.
Clean totals swing by tens of ms run-to-run; the profiled per-op up change (-0.56 ms/window, bitwise) is the
reliable number.  **ppl unchanged (7.066)**: `fused_gr_read_multi` is only called from the decode paths
(`verify.cpp`, `mtp.cpp`, parity tests); prefill reads HC weights through its own path, and the up kernel
change is bitwise.

## What is left for 42 tok/s

Remaining profiled budget: up 10.6, down 4.5, norm 6.2, top-10 4.4, gemv 3.8, plan 2.7, doorbell 2.2 (all
ms/window).  The 8+2 shapes tried for up (scalar, packed, shared layouts, row/warp groupings, int8) are all
slower than the current warp-cooperative bf16 kernel, and int8's win is confined to down.  The next real
step for up/down is the MUSA bf16 matrix unit (`__musa_bfmma_m16n16k16_mma` / `m16n16k32`): up is a
[10240 x 320] x [320 x 8] GEMM and down a [320 x 10240] x [10240 x 8] GEMM; a tensor-core batch over the T
tokens, with fp32 accumulation, is the only path left that removes the instruction bottleneck (it would not
be bitwise vs the scalar order; token stream would need re-checking).  For exactness-preserving work, the
remaining small items are doorbell (2.2, needs a host-pool protocol that does not need x), gemv 3.8
(bf16 multi-row already tried), plan 2.7, and top-10 4.4 (floored by its 21 us base).
