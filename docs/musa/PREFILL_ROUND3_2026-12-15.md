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
| N=512（wk/wv/iq 形状） | 0.250 ms | 53.7 | bf16 0.259 ms，一样快 |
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
固定开销（待 8 段细拆/`qsa_bench` 定位）。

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
