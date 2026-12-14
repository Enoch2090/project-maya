# prefill 第三轮（短任务）：qsa sel topk A/B（负）、qsa proj 拆相与 GEMM 形状 bench

日期：2026-12-15 夜。wt-d2，起点 `4fde9a32`（已并入 main 2b82bef2），本轮 commit：`47fc8fdd`、`281cd0a8`
（都是 `MAYA_PREFILL_TIMING` 的计时 mark，没有 compute 改动；未 push）。标准 32K、`--experts-from-gguf on`、
`MAYA_PREFILL_TIMING=1`、独占 GPU。

## 0 结论

- **本轮没有可合并的加速**：唯一动过 compute 的尝试（qsa sel topk 并行化）A/B 为 0 收益，已回退（`qsa_select.cu`
  回到 `4fde9a32` 状态，不在本轮 commit 里）。
- **得到了 qsa proj 1,394 ms 的真实分解**（见 §2）：wq 230 ms（59 TFLOPS，正常）+ indexer 22 ms（正常）+
  **wk+wv 548 ms（bench 同形状只要 21 ms，26× 差距）** + **norm 597 ms**。
- **推翻了"native_proj 每 chunk 重做 dequant-to-scratch / 小 N GEMM 慢"的猜测**：同一套 `cublasGemmEx` 的
  bench 显示所有形状都很快（N=512 54 TFLOPS、wq 70 TFLOPS、gdn qkv/z 69 TFLOPS、hc 39-42 TFLOPS）；dequant
  也不是主因（wq 的 31.5M 个 Q8_0 值含在 230 ms 里，GEMM 193 ms + dequant/启动 ~37 ms ≈ 0.9 ms/次）。
- **下一轮的两个明确目标**：① wk+wv 在引擎里为什么 26× 慢（8 段细拆 mark 已提交：`qsa proj k`/`qsa proj v` 可
  区分"第一次调用冷"还是"每次都慢"；`/tmp/qsa_bench`（已编译，5 s）可把 dequant+GEMM 序列单独量出来）；
  ② norm 597 ms 由 `qsa norm k`/`qsa split q`/`qsa norm q`/`qsa rope q` 四段定位。

## 1 qsa sel topk 并行化 A/B（负，已回退）

**改动**：`block_topk_reg_kernel` 里每轮 thread 0 的 256 步串行找 digit 换成"8 个 warp 各做 32 lane 的
shuffle 后缀和 + warp 总和求跨 warp 后缀 + thread 0 在 256 个后缀和上二分"（等价阈值与 `above`，含 tie）；
同时 `TK_T` 1024→512、`TK_PER` 33→37（hist[16][256] = 16 KB，预期更多 block/SM）；`block_excl_scan` 的
`lane < TK_T/32` 修正。
**结果（r3，32K，timing）**：`qsa sel topk` **429 ms → 429 ms（无变化）**；prompt 18,490 ms vs s1 18,554 ms
（噪声内）；128 token md5 = `85595f8c64034bf879c4dbc3db27b82e`（一致）。**判定：429 ms 不花在串行 digit 循环
和 block 数上**；更可能是每个 key 的 shared atomicAdd（每 query 4 轮 × 8193 个）和 `scores` 的跨步读
（thread t 读 `sc[t*per + j]`，32 线程跨 32 个 32B sector，8× 过取）。下一步应做 key 的 float4 合并读 + 减
atomic 数（例如两轮 11-bit radix 或按 warp 分桶），而不是改 digit 查找。已回退。

## 2 qsa proj 1,394 ms 的拆解（r3，实测）

```
qsa proj kv   548 ms   wk + wv  ([512, 2560] x2；每个 QSA layer-chunk 26.8 GFLOP；每卡 42 个 QSA layer-chunk)
qsa proj q    230 ms   wq       ([12288, 2560]；322 GFLOP/layer-chunk = 13.5 TFLOP 总计 -> 59 TFLOPS)
qsa proj idx   22 ms   indexer k/q ([128,2560]+[512,2560]；bf16)
qsa proj norm 597 ms   rms_rows(q) + rope(q) + split_q + rms/rope(Kc) + kv_append + rms/rope(q_idx)
                        合计 1,397 ms ≈ 原 "qsa proj" 1,394 ms
```
**层数更正**：每卡 6 个 QSA 层（两卡 12 个），其余 36 个是 GDN；所以 QSA layer-chunk = 42/卡。我上一轮报告里
"QSA 投影 30.7 TFLOP → 22 TFLOPS"用的是 12 层/卡，**翻倍算错了**；实际 qsa proj 的 GEMM 总量 ≈ 15.4 TFLOP
（wq 13.5 + kv 1.13 + indexer 0.71），其中 wq 已跑到 59 TFLOPS（正常）。

**GEMM 形状 bench**（`/tmp/gemm_bench.mu`，48 SM，T=5120，K=2560，与 `Gemm::f16/bf16` 同一 `cublasGemmEx`）：
| 形状 | f16 | TFLOPS | 备注 |
|---|---:|---:|---|
| N=512（wk/wv/wv/iq 形状） | 0.250 ms | 53.7 | bf16 0.259 ms，一样快 |
| N=12288（wq） | 4.597 ms | 70.1 | ×42 = 193 ms ≈ 引擎 230 ms（含 dequant） |
| N=10240（gdn qkv） | 3.913 ms | 68.6 | ×84 = 329 ms |
| N=6144（gdn z） | 2.332 ms | 69.1 | ×84 = 196 ms |
| N=128（indexer k） | 0.250 ms | 13.4 | 小 N 慢但总量小 |
| N=320, K=10240（hc down） | 0.869 ms | 38.6 | |
| N=10240, K=320（hc up） | 0.794 ms | 42.2 | |
结论：**所有形状的 muBLAS GEMM 都不慢**；wq（230 ms）与 indexer（22 ms）和 bench 对得上；**只有 wk+wv
（548 ms）对不上**：bench 预测 42 × 2 × 0.25 = 21 ms，实际 548 ms（26×）。dequant 也解释不了：wq 的
31.5M 个 Q8_0 值（dequant 到 f16 约 63 MB）含在 230 ms 里只占 ~37 ms → 每次 wq ~0.9 ms → wk 的 1.31M 值
应 ~0.04 ms。**也不是 native_proj 的 dequant-to-scratch 或小 N**。疑点：wk/wv 的调用路径或某个每次调用的
固定开销（待 8 段 min 拆/`qsa_bench` 定位）。

**新增 8 段细拆（`281cd0a8`，代码已改、未跑到）**：`qsa proj k`(wk) / `qsa proj v`(wv) / `qsa proj q`(wq) /
`qsa proj idx`(wik+wiq) / `qsa norm k`(rms/rope Kc + kv_append) / `qsa split q`(split_q) / `qsa norm q`(rms_rows q) /
`qsa rope q`(rope q + rms/rope q_idx)；八段之和 = 原 "qsa proj"。

**norm 597 ms 的候选**：每个 QSA layer-chunk 的流量 ~700 MB（split_q 读 Qf 126 MB 写 q 126 MB；rms_rows q
读 126 写 126+63；rope q 读 126 写 126；Kc/Kc-rope/kv_append/q_idx 小头）→ 按 DRAM 峰值 748 GB/s 应 ~1 ms，
实测 ~7 ms/layer-chunk（~100 GB/s）。重点怀疑 `rope`（`rope_kernel<<<T*heads, 32>>>`，每 pair 一次
powf+cosf+sinf）和 `rms_rows`（122,880 个 256 线程块，每块一次 block_sum + 同步）；8 段 mark 能直接定案。

## 3 计时归因的已知偏差

r3 的 `MAYA_PREFILL_TIMING` 里最后一块的 drain（1,060 ms）没落到任何相位（wall 18,479 vs 相位和 17,421），
且 `gather`/`handoff` 与 s1 不同（287 vs 534、1,177 vs 1,191）：`fold()` 在最后一个 MoE 层的 host sync 处
取走最后一个 mark 当新起点，最后一个 chunk 的 combine/HC 写入/handoff 会落到那个被保留的 mark 的相位上；
总量守恒（相位和+未归因 = wall）。**不影响总数**，但对比单相时要看同一版的输出。`47fc8fdd` 修正了枚举与名
字的错位（第一版 4 段 mark 漏了一个名字导致后续标签整体错位一位；数值映射已在报告里按实际枚举还原）。

## 4 本轮 commit

- `47fc8fdd`：`MAYA_PREFILL_TIMING` 把 `qsa proj` 拆成 `qsa proj kv` / `qsa proj q` / `qsa proj idx` /
  `qsa proj norm`；枚举/名字对齐。纯计时 mark。
- `281cd0a8`：进一步拆成 8 段（上面列的名字）。纯计时 mark。
- 无 compute 改动；`qsa_select.cu` 保持 `4fde9a32` 的样子（topk 改动已回退；`qsa_block_scores_tc` 之前的
  dense GEMM scores 仍在默认路径）。

## 5 下一轮建议（按收益）

1. **wk+wv 548 ms**：先跑带 8 段 mark 的 timing run（~90 s），看 `qsa proj k` vs `qsa proj v`；同时跑
   `/tmp/qsa_bench`（5 s，已编译，量 dequant+GEMM 序列）。若 wk 慢 wv 快 → 每次 prompt 的冷启动效应（可在
   第一块前预热/换调用路径）；若两个都 ~6.5 ms → 引擎里 wk/wv 走了不同的路径（查 native_type/形状；必要时
   把 `Gemm::native` 的 dequant 与 GEMM 分成两个 mark）。**预期收益 0.4-0.5 s**。
2. **norm 597 ms**：同一次 run 的 `qsa norm k`/`split q`/`norm q`/`rope q` 定位；若 rope 大 → rope 的
   cos/sin 表预计算/按 token 复用（同一 prompt 内每个位置只算一次，heads 各头复用：现在 24 头 × 每 pair 重算
   powf/cosf/sinf！）；若 rms_rows 大 → 每块处理多行、减少块数。**预期收益 0.2-0.4 s**。
3. **qsa sel topk 429 ms**：换方向：key 的 float4 合并读（现在 8× 过取）+ 减少 shared atomic（如 wq 按
   8-bit 桶后只保留非零桶）。**预期 0.1-0.2 s**。
4. `gdn` 投影 999 ms vs bench 525 ms+（qkv/z 的 dequant/启动 ~470 ms 未归因，同 wk+wv 的疑点，可一起查）。
5. 别的相位（hc 1,513、gdn rec 1,984、attn ~854/1,974、GU 2,535、combine 743）本轮没动。

---

## 6 追加（同一晚，r3b/r3c）：8 段定位、根因与修复（`6d540d98`、`9d7c1f0e`）

### 6.1 r3b（8 段 mark，修复前，timing 18,829 ms）
```
qsa proj k   534 ms   ← 注意：这个相位里除了 wk，还并进了注意力之后的 gate_attn + attn_output + half 的 HC 写
                         （pt.mark(kPfQsa) 在注意力后被重开，见 6.3）；wk 本身只有 13 ms
qsa proj v    13 ms   (wv，与 bench 0.25 ms×42=11 ms 一致)
qsa proj q   230 ms   (wq)
qsa proj idx  22 ms   (indexer k/q)
qsa norm k    69 ms
qsa split q  341 ms   ← 纯 gather 378 MB，应 ~0.5 ms/chunk，实测 8.1 ms/chunk
qsa norm q    44 ms
qsa rope q   144 ms   ← rope(q) + rms/rope(q_idx)
```
另外 r3b 的 128 token md5 = `85595f8c...`（一致）。

### 6.2 根因：flat 1D 网格里每元素 3 次 int64 除法（`split_q_kernel` / `gate_attn_kernel`）
- `split_q_kernel` 和 `gate_attn_kernel` 都是 `i = blockIdx.x*blockDim.x+threadIdx.x` 的 flat grid，每元素做
  `t = i/(24*256)`、`h = (i/256)%24`、`d = i%256` 三次 **64-bit 除法/取模**（31.5M 线程/次）。MUSA 上 64-bit
  整数除法是慢的软件序列。
- 微基准（`/tmp/mix_bench.mu`，同款 kernel 单独跑，T=5120）：`split_q` **8.925 ms/次（42.4 GB/s）**；同数据同
  目标的 float4 变体 2.259 ms（167 GB/s）；换成 (token, head) 二维 grid、256 线程=dim、**无除法**（逐 bit 相同
  的纯搬运）预计 ~0.8-1 ms。
- `gate_attn`（31.5M 线程，同款 flat grid + 除法）是同一形状的第二个坏 kernel：它藏在 `qsa proj k` 里
  （~374 ms）。
- `rope_kernel`：`<<<T*heads, 32>>>` = 122,880 个 32 线程块（32 warps/SM、74 GB/s）→ 改成每 256 线程块 8 行
  （8 warp，每 lane 同算术同地址）。

### 6.3 修复（`6d540d98`，`src/prefill/kernels.cu`，逐 bit 相同）
- `split_q_kernel`：grid `(min(T, 32768), 24)` × 256 线程，`d = threadIdx.x`，token 用循环（任意 T）；
- `gate_attn_kernel`：同样的二维 grid，同一表达式 `hf(a * 1/(1+expf(-g)))`；
- `rope_kernel`：`row = blockIdx.x*8 + (threadIdx.x>>5)`，`pair = threadIdx.x & 31`，`nrows = T*heads` 传入。
- `9d7c1f0e`（纯 mark）：注意力后的 mark 从 `kPfQsa` 改成新相位 `qsa out`（= gate_attn + attn_output + half 的 HC
  写），`qsa attn` = 注意力（+fwht）；`qsa proj k` 现在只剩 wk（13 ms）。枚举/名字保持对齐。

### 6.4 r3c（修复后，同 32K、timing、同 token 流）
| 相位 | r3b | r3c | 变化 |
|---|---:|---:|---:|
| qsa split q | 341 | **26** | −315 |
| qsa proj k (wk + gate_attn + wo + HC 写) | 534 | **217** | −317（wk 13；gate_attn ~374 → ~70；wo ~130；HC 写 ~15） |
| qsa rope q | 144 | **47** | −97 |
| qsa proj v / q / idx | 13 / 230 / 22 | 13 / 231 / 22 | — |
| qsa norm k / q | 69 / 44 | 62 / 43 | — |
| qsa sel scores / topk | 339 / 435 | 337 / 434 | — |
| qsa attn | 1,983 | 1,959 | —（gate_attn 本来就不在 attn 里） |
| **prompt** | **18,829**（1,740） | **17,630**（**1,859 tok/s**） | **−1,199 ms** |
| GPU timeline / drain 未归因 | 17,758 / 1,060 | 16,603 / 1,016 | |
**128 token md5 = `85595f8c64034bf879c4dbc3db27b82e`（128/128 一致）**；decode 3,610 ms = 35.5 tok/s。

### 6.5 合并到 main 的预期
main 的 32K（16.43 s / 1,995 tok/s）里同样有这三项：split_q 在 `qsa proj` 段、gate_attn 在 `qsa proj k` 段、
rope q 在 `qsa proj norm` 段 → 预期 **16.43 − ~0.7 s ≈ 15.7 s ≈ 2,085 tok/s**（保守：只算 split_q −0.30、
gate_attn −0.30、rope −0.07；r3c 的实测总降幅 1.2 s 里还有一部分是相位间波动/别的项）。PPL 无需重算（三处都
逐 bit 相同、token 流一致；最终以 lead 在 main 上的验收为准）。

### 6.6 修正之前报告里的两处说法
- §2 的"wk+wv 548 ms（26× bench）"：**wk 并不慢**（13 ms，与 wv 一样、与 bench 一致）；548 里是
  wk+wv + gate_attn(~374) + attn_output(~130)。"GEMM 形状不慢"的结论仍然成立且更强。
- "norm 597 ms"：拆开后 split_q 341（坏 kernel，已修 → 26）+ rope q 144（已修 → 47）+ norm k 69 + norm q 44。
- 另外：`dequant-to-scratch` 确实不是问题（wq 230 ms = GEMM 193 + dequant/启动 ~37；Q6_K Q8_0 dequant 都是
  ~0.9 ms/次量级）；`gdn` 投影 999 ms vs bench 525 ms 的 ~470 ms 差额仍未归因（gdn 的 qkv 是 Q6_K 26.2M 值、
  z 是 Q6_K 15.7M 值：dequant 只能解释 ~100 ms；剩下 ~350 ms 待查，可能同类的"隐藏相位/额外拷贝"）。
