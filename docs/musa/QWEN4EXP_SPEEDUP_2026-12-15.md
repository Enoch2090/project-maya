# Qwen3.8-Flash-Next on MUSA: decode 25 -> 35 tok/s, prefill 977 -> 1703 tok/s (2026-12-15)

Scope: one session of four parallel subagents on 2 cards (MUSA mp_22, layer split 24/24, `--serve` suffix-lookup
drafting, 32K prompt `/tmp/inE6.txt`, 128 generated tokens). Every number below is a full 32K run measured after the
change was integrated into the final tree (`fa960ad3`), serialised on the GPU pair with flock. Commit only; nothing pushed.

## Final numbers (final tree, `--experts-from-gguf on`, standard 32K command)

| | before (`b27405de`) | after (`fa960ad3`) | change |
|---|---|---|---|
| decode | 25.1 tok/s (39.8 ms/token) | **35.09 tok/s (28.49 ms/token)** | **+40%** |
| prefill (32 768 tokens) | 977 tok/s (33.5 s) | **1703.2 tok/s (19.24 s)** | **+74%** |
| qsa attention, card 0 | 10 632 ms | **2 034 ms** | **5.23x** |
| output stream | 128 tokens | 128 tokens, bit-identical (`/tmp/det1.out`) | unchanged |
| perplexity (`/tmp/nat1.txt`) | 7.061 | **7.061** (mean logp -1.9547) | unchanged |

Arena-mode clean run of the same tree before the last (HC/router) merge: 33.65 tok/s decode, 1285 tok/s prefill
(`--experts-from-gguf off`). The final tree's arena run right after the gguf run was pathological (page cache evicted
by the 72 GiB arena mlock, `ram_fetch=19.5`, 15.7 tok/s) — that is an environment artefact of switching expert
sources without dropping caches, not a regression. Use `--experts-from-gguf on` (page-cache experts, 16 staging
stagers) or, for the arena, pair it with `MAYA_ARENA_PIN_GB=0 MAYA_PREFILL_RING=96`.

## What was changed (all rewrites, not knob tuning)

### 1. Signed `__dp4a` is slow on MUSA mp_22; use the unsigned byte-dot with a bias identity (`6b21e26e`, `dedc02ac`, `2cbad5fa`, `239d5a1c`, `fd49f95d`)
On mp_22 `__MUSA_ARCH__` is 220, so `mp_ext_61_intrinsics.hpp`'s `> 310` scalar-loop branch is not compiled. The
signed overload `__dp4a(int)` builds two int4 vectors (4 extracts + 4 sign extends each) and calls `__musa_dot8_s32`,
which itself runs at 3.70 lane-ops/cycle/SM (the signed path measures 3.68). The unsigned overload `__dp4a(unsigned)`
calls `__musa_dot8_u32` directly at 46.7, the same as a bare `__musa_dot8_u32`; FP32 FMA is 45 and half2 9.5. Every
signed dot is rewritten as the exact integer identity
`sum(a*b) = dot8_u32(a+128,b+128) - 128(sum a + sum b) - 4*128*128` so results stay bit-identical. This was not the
first time on this card: the same repository's 2026-11-19 rounds R54, R57, R58 and R60 (commit `2380d776`) had
already found the signed path is slow, written the `dp4a_bias` identity into `glm_fast.cu` (`q6_idot` for Q6_K,
`dw_rdna<22>` for IQ2_S, decode +4.29% and +1.12%), and noted in their comments that `__dp4a(int)` builds int4 then
calls the signed dot while the unsigned overload calls `__musa_dot8_u32` directly. This round extended the same
identity to Q5_K, IQ4_NL, shared expert and the output head, and added the shape dispatch and HOIST.
- Q6_K multi-column GEMV (dense projections + output head): new `native_q6k_fast_kernel`, plus rows-per-warp
  dispatch (R2 for n_out >= 6144, R1 for 512..1023, R4 otherwise; `MAYA_MMVQ_FAST`, `MAYA_MMVQ_R2_MIN`).
  dense 8.75 -> 6.27 -> ~5.4 ms/token; head 1.46 -> 1.0 ms/token.
- expert gate/up (Q5_K) and down (IQ4_NL) grouped kernels: weight unpack and sums hoisted out of the entry loop
  (`MAYA_EXP_FAST`); experts 4.95 -> ~2.9 ms/token.
- Verified: logits bitwise 0/496640 diff for every variant, 128-token stream identical.
- HC WMMA was tried and rejected (up 0.58x, down 0.48x: N=16 holds only 8 tokens, one physical warp per block,
  activation re-conversion). The old "HC up is 238 us" figure was a mis-attribution: it is norm + down + up + reduce + copy.

### 2. Shared expert: one weight decode for 8 columns (`c1f9d885`)
`IQ4_NL` multi-column `small_q8_dot` decoded the same 18-byte weight block 8 times (8x redundant) and only 40 of 128
threads worked; the Q6_K gate/up ran 40 blocks (< 48 SMs). New `IQ4NLFastTraits` (decode once, reuse for all window
columns), row-a-warp for small-K, R1 for [512,1024). Shared block 1.200 -> 0.35 ms/layer (3.4x), 57.6 -> 16.9 ms/window.
32K alone: 25.3 -> 28.9 tok/s (-12.4% decode time), token md5 identical.

### 3. HC read + router (`bfaa76cf`)
T=8 window breakdown before: HC read + router 50.2 ms/window (18.7%). `resident_plan` was a 1-thread O(n^2) kernel
(13.4 ms/window): now shared-memory O(n) with parallel writes and 128 threads -> 0.103 ms/layer (2.7x, -8.4 ms/window).
Router top10 goes from 8x32 threads to one 256-thread block (one warp per token, same arithmetic). HC norm fused in
registers. HC + router 52.8 -> 42.6 ms/window (-19%). 32K decode 28.9 -> 29.4 tok/s on that branch.

### 4. Prefill QSA attention: dense shared-prefix GEMM (`111a6d4d`, `19313601`, `29acda70`)
Root cause: on MUSA `__HIPCC__` is defined (through `include/strata/musa_compat/cuda_runtime.h`), so the tensor-core
path of `qsa_prompt_attn_batch` is compiled out and the engine fell back to an FP32 split-K decode kernel (~75 GB/s
logical, 10.6 s = 35% of card 0). The MUSA WMMA tile kernel was built first (v1 spilled 1112 B/thread, found from the
ELF `.note` metadata; v2 8 B/thread) but `load_matrix_sync` costs 4 KB shared traffic per 16x16 fragment on MUSA
(128 threads x 16 half, 4 replicas per physical warp), capping it at ~1.5 TB/s: only 1.48x on real ids, kept as
fallback. The winning path exploits the measured selection structure: every query's top-2051 is cells 0..2047 plus
at most 3 tail cells (158 720 queries checked, 0 violations), so the shared prefix is a dense GEMM through muBLAS
(S = Qhi K^T + Qlo K^T, masked two-pass log2 softmax, O = Phi V^T + Plo V^T, FP32 tail kernel). The first version
spent 161 ms/layer/chunk in a local-memory softmax; two-pass softmax brought it to 11-34 ms. Short prompts stay on
the old FP32 kernel (`long_ctx = (p0+T-1) >= 2051`), which keeps nat1 at 7.061; the 32K path is numerically different
by 5e-6..7e-6 of scale (FP32 accumulation order), amplified by 48 layers into ~0.2 rms logit difference but the greedy
stream is token-identical.

### 5. Prefill pipeline (`8e3689be`, `f9efee62`, `5bfe6d40`)
Profiling showed `embed+steps 2.5 s` was hand-off wait, not PLE; `wait copy` on card 1 was the Stager (the 8 GiB mapped
pin cap only pinned 5 of 48 layer slices). `MAYA_ARENA_PIN_GB=<GiB>` (0 = whole arena, `cudaHostRegister PORTABLE`)
plus `MAYA_PREFILL_RING=96` removes the wait copy: 5120 chunk 35.3 -> 30.0 s (1090.6 tok/s). Clean 5120 run after:
29 290 ms = 1118.8 tok/s (before ~990 clean). PLE row loading moved to layer 1, stream plan built once. first/tail
chunk splitting is a negative result (both off by default). Perplexity 7.061 and token md5 identical across all
chunk sizes, pin modes and ring sizes. **`MAYA_ARENA_PIN_GB=0` must be paired with `MAYA_PREFILL_RING=96`** (else the
default 384-slot ring leaves too little VRAM for the verify instance); do **not** put `MAYA_PREFILL_MMQ=0` on the
`--tokens --dump-logits` ppl path (it produces garbage logits; the serve path is unaffected).

## Where the remaining time is

decode (T=8 window, 28.5 ms/token = ~213 ms/window): dense GEMV ~41 ms, head ~8 ms, shared expert ~17 ms, HC+router
~41 ms, VRAM experts ~22 ms, QSA ~37 ms; HC up 11.2, norm 6.4, plan 4.9, top10 4.4, PLE 2.5 ms/window.
prefill (19.2 s): qsa attn 2.03 s, gemm gate/up 2.8 s, embed+steps 2.4 s, gdn recurrence 2.0 s, qsa select 1.46 s,
qsa proj 1.4 s, hc read 1.5 s, dequant 1.15 s, gemm down 0.97 s, gdn 1.0 s.

Next steps to reach 40 tok/s / 2000 tok/s: (a) HC/router remaining 41 ms/window (plan/top10 + up layout + PLE batching,
estimate 25 ms); (b) HC weights bf16 -> quantized in the pack (0.9 GB/window); (c) qsa select 1.46 s and dequant 1.15 s
on the prefill side, GEMM block size 256 -> 512 in dense attention; (d) dense workspace 59 MB from the arena rather
than cudaMalloc (so short prompts can use it too).

## Reproduce

Build (MUSA):
```
cmake -S . -B build-musa -G Ninja -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_CXX_COMPILER=/usr/local/musa/bin/mcc -DCMAKE_C_COMPILER=/usr/local/musa/bin/clang \
 -DSTRATA_ENABLE_MUSA=ON -DSTRATA_PREFILL_MMQ=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF \
 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_MUSA_ARCHITECTURES=mp_22 \
 -DSTRATA_GGML_DIR=/root/autodl-tmp/llama.cpp -DSTRATA_PLE_FIXTURE_DIR=$PWD/bench/micro
ninja -C build-musa -j 48 maya
```
Run (32K, standard):
```
MUSA_VISIBLE_DEVICES=2,3 LD_LIBRARY_PATH=/usr/local/musa/lib \
MAYA_PREFILL_MMQ=0 MAYA_TOPK_OLD=1 MAYA_POOL_SPIN_US=100 \
./build-musa/maya --pack /root/autodl-tmp/models/Qwen38/pack \
 --native /root/autodl-tmp/models/Qwen38/CYBER-FROST-3.8-PS-GUFF-Q5_K_M.gguf --ple-gguf <same> \
 --prefill 5120 --max-context 73728 --expert-profile data/expert-profile-qwen.bin --expert-cache auto \
 --vram-reserve-mib 1200 --serve --layer-split 24 --split-device 1 --pool-workers 2 \
 --experts-from-gguf on < /tmp/inE6.txt
```
PPL: `python3 /tmp/p1_ppl.py /tmp/nat1.txt` (do not add `MAYA_PREFILL_MMQ=0`).
Switches: `MAYA_MMVQ_FAST=0`, `MAYA_EXP_FAST=0`, `MAYA_MMVQ_R2_MIN`, `MAYA_MMVQ_SMALL_ROW=0`, `MAYA_MMVQ_SMALL_R=0`,
`MAYA_MMVQ_IQ4_OLD=1`, `MAYA_HC_SPLIT=0`, `MAYA_PROMPT_ATTN_DENSE=0`, `MAYA_PROMPT_ATTN_TILE=0`,
`MAYA_WIN_BREAKDOWN=1`, `MAYA_PREFILL_TIMING=1`.

Reports from the four subagents (workspace root): `DECODE_OPS_REPORT.md`, `DECODE_BREAKDOWN_REPORT.md`,
`SHARED_EXPERT_FIX_REPORT.md`, `HC_ROUTER_FIX_REPORT.md`; the prefill pipeline report is in
`docs/musa/QWEN4EXP_PREFILL_PIPELINE_2026-12-14.md`.

---

# Round 2 (02:00-02:50): decode 40 tok/s, prefill 2091 tok/s

Final tree (main `79192815` + doc). Standard 32K command, `--experts-from-gguf on`, no topk env needed
(`MAYA_TOPK_OLD` is now just an alias; the default is the original kernel again).

| | Round 1 (`fa960ad3`) | Round 2 (final) |
|---|---|---|
| decode | 35.09 tok/s (28.49 ms/token) | **39.99-40.04 tok/s (25.01 ms/token)** |
| prefill | 1703.2 tok/s (19.24 s) | **2091.2 tok/s (15.67 s)** |
| qsa attention (card 0) | 2034 ms | 781 ms |
| output stream | 128 tokens (identical) | 128 tokens (identical) |
| perplexity | 7.061 | **7.066** (mean -1.9552; the one-pass HC inject kernel) |

## Decode (28.49 -> 25.01 ms/token)

- **Q6_K shape dispatch** (`40e2f43f`): out-proj and other small `n_out` use R1 (-18% on out).
- **Q6_K HOIST** (`ee819856`): load each k-block's weight slice into registers before the activation staging
  and `__syncthreads()`, so the load latency overlaps the barrier; arithmetic unchanged, bit-identical.
  q -6.2%, qkv -5.8%, gate -5.6%, out -10.3%; 4K 24.78 -> 23.72 ms/token, 32K -1.24 ms/token.
- **QSA decode attention head split** (`a91e5541`): each KV head's 12 query heads over two blocks (671 -> 493 us,
  bitwise 0/49152).
- **Batched KV / indexer append** (`40e2f43f`), **head hc-mix shared read** (`729fad3d`), **token-parallel GDN
  conv/alpha-beta** (`647e4879`, bench 268.6 -> 191.9 us, 0 diff).
- **HC/router/plan/PLE** (`19096790`, `3d50f26a`, `606e079c`): parallel `resident_plan` build (4.94 -> 2.71 ms/win);
  batched PLE per window (key+value read once, history restored at commit; hc0 norm 5.68 -> 3.65); down k-outer loop
  order (6.70 -> 4.52 ms/win, bitwise); top-10 cached local best; HC norm 640 threads (33.8 -> 22.3 us; token stream
  identical, rs bitwise, xn <= 1 ulp 3.6e-7). HC+router+plan+PLE 42.56 -> 35.57 ms/win.
- Verified: tiny-prompt real decode logits bitwise 0/1738240; 128-token stream identical; `MAYA_MIX_RG8`,
  `MAYA_TOPK_SPLIT` are opt-in only (RG8 changes short-prompt tokens, topk split hangs prefill if it gets no
  scratch, both default off).

## Prefill (19.24 -> 15.67 s)

- **Dense QSA attention** (`c0d14baa`, `0223fc2f`): base 2048 with the tie-fill cells moved into the tail,
  1024/2048-query blocks, vectorized tail; qsa attn 2034 -> 781 ms.
- **QSA indexer scores on dense FP32 GEMM** (`4ebb5e47`): the tensor-core path is compiled out under
  `__HIPCC__`, so the warp kernel re-read q+key per (query, block) (~3 GB L2 per layer-chunk); four FP32 muBLAS
  GEMMs + relu-sum + tail: select scores 1043 -> 337 ms (-844 ms total). Do not add `MAYA_TOPK_SPLIT`.
- **HC read** (`fc9b41e0`): vectorized `gr_mix_r` (bit-exact, 2.12 -> 1.31 ms), skip the unused 52 MB FP32 mixed
  write when MMQ is off, one-pass `gr_inject_bf16` (0.87 -> 0.36 ms; ppl 7.061 -> 7.066); hc read 1513 -> 1052 ms.
- **Flat-grid int64 division** (`6d540d98`): `split_q_kernel` and `gate_attn_kernel` were 1D grids doing three
  int64 divides per element over 31.5M threads (8.9 ms each); 2D `(token, head)` grid -> qsa split q 341 -> 26 ms,
  qsa proj k 534 -> 217 ms (gate_attn ~374 -> ~70), and `rope_kernel` from 122 880 32-thread blocks to 8 rows per
  256-thread block: rope q 144 -> 47 ms. -1.2 s on the prompt. All three are bit-identical.
- Negative results (measured, kept off): dequant/GEMM double buffering (+1.96 s), tail chunk split (crashes decode
  at ~18 tokens), gdn recurrence rewrite (bit-exact variants 2.4-4.9x slower; sync/prefetch not the bottleneck),
  6144-8192 chunks (fewer cache slots hurt decode).

## Where the rest is

decode per window: up 11.2 ms (8 designs tried, existing warp kernel is best; needs a matrix/WMMA path or fusion),
norm 6.2, down 4.5, top-10 4.4, router gemv 3.8, plan 2.7, doorbell 2.2, PLE 0.8.
prefill: gemm gate/up 2.5 s, gdn recurrence 2.0 s, qsa attn 0.78 s, qsa select 0.77 s, dequant 1.0 s, combine 0.74 s,
qsa proj 0.46 s, gdn 1.0 s, hc read 1.05 s, handoff+drain ~2.4 s.

## Round 3 (03:00-03:25): shared expert and HC up T-specialization

- **Shared expert** (`1f0d9da6`): IQ4_NL down's 4x `__dp4a` (emulated on MUSA) -> exact `__musa_dot8_u32` with the bias
  identity (bitwise); gate+up Q6_K fused into one launch `native_q6k_fast2_kernel` (one activation staging + barrier,
  weights hoisted, bitwise); sigmoid folded into `scale_rows`. 4K 23.72 -> 23.33 ms/token (42.28 -> 42.98 tok/s,
  +1.6%), tiny-prompt logits bitwise 0/1738240.
- **HC up** (`6f479f5f`): compile-time T specialization of the bf16 up kernel (T=1..8 dispatch; bitwise;
  bench 85.1 -> 79.1 us; -0.56 ms/window). Q8 HC weight prototypes: down k-outer Q8 -13% (only -0.4..0.6 ms/window
  net, +0.4 GB VRAM -> not landed), up Q8 slower; up has now had 10 shapes tried and the current warp-collaborative
  kernel is the best of them. Further HC gains need the MUSA bf16 matrix unit or fusion with mixer/expert GEMM.
- **Final repeated 32K (default environment, no MAYA_TOPK_OLD)**: decode **39.97 / 40.06 / 40.04 / 39.99 tok/s**
  (24.96-25.02 ms/token), prefill **2087.2 / 2087.9 / 2086.0 / 2091.2 tok/s** (15.67-15.70 s), 128 tokens
  identical to `/tmp/det1.out` in every run, ppl 7.066.
