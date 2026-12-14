# prefill 第二轮：qsa select 稠密 GEMM、尾块拆分、dequant 重叠 A/B、gdn 递推（wt-d2）

日期：2026-12-15。worktree `/root/autodl-tmp/wt-d2`（分支 `wt-d2`），起点 `4c273267`（集成后的 main），
改动 commit **`4ebb5e47`**（未 push）。运行条件：标准 32K（`/tmp/inE6.txt` + `GEN 128`、`--prefill 5120
--layer-split 24 --split-device 1 --expert-cache auto --vram-reserve-mib 1200 --pool-workers 2`、
`--experts-from-gguf on`、`MUSA_VISIBLE_DEVICES=2,3`），每次单独 `flock /tmp/gpu23.lock`；带/
不带 `MAYA_PREFILL_TIMING=1` 分别标注。

## 0 结论摘要

| 项 | 结果 | 采用？ |
|---|---|---|
| qsa select 稠密 FP32 GEMM scores（`MAYA_SEL_GEMM`，默认开） | `qsa sel scores` **1,043 → 337 ms**；prompt（timing）**19,398 → 18,554 ms（1,689 → 1,766 tok/s）**；128 token 流 md5 与基线相同 | ✅ 默认开 |
| 尾块拆分（`MAYA_PREFILL_TAILSPLIT`，默认关） | prompt（timing）18,554 → 18,448 ms（**−106 ms**）；**解码在 ~18 token 后段错误**（前 18 token 与基线相同） | ❌ 默认关，未采用 |
| dequant/GEMM 双缓冲重叠（`MAYA_DEQ_OVERLAP`，默认关） | prompt（timing）19,398 → **21,360 ms（+1,962 ms，负收益）** | ❌ 默认关 |
| gdn recurrence 重写（独立 bench） | 转置+shuffle 慢 2.4–4.7×；去 sync / 预取无收益；小 block 慢 2.9–5× | ❌ 不采用 |
| clean 标准跑（无 timing，默认开关：selgemm on、tailsplit off、deq overlap off） | **18,288 ms = 1,791.8 tok/s**（decode 3,628 ms = 35.3 tok/s，128 token，md5 一致）；基线 clean 19,239 ms / 1,703.2 → **−951 ms（+5.2%）** | — |

- **当前 gguf 下 32K 的账（`4c273267` 基线，timing）**：prompt 19,398 ms（1,689.3 tok/s），GPU timeline
  18,226 + drain 1,159。逐相：gemm gate/up 2,525、gdn recurrence 1,984、qsa attn 1,956、hc read 1,513、
  qsa select 1,457（**scores 1,043 + topk 429**）、qsa proj 1,394、handoff 1,271、dequant 1,031、gdn 999、
  gemm down 979、combine 743、gdn out proj 529、gather 507、router+shared 377、host grouping 276、ple 184、
  conv 137、embed 121、ple wait 71、steps 1、plan 0、wait copy gpu 157。
- **「embed+steps 2.4 s」不成立**：新计时里它 = **handoff 1,271 + drain 1,159 = 2.43 s（全是流水线尾巴）**；
  embed+ple wait+steps+plan 合计只有 **193 ms**。handoff 也不是拷贝慢（D2H 实测 53 GB/s），是等 card1 的
  倒数第二块（1,241 ms）。
- **和 prefill-attn 的合并预期**：attn 的 `c0d14baa` 自己报 r5 = 18,124 ms / 1,808 tok/s（其分支，无我的
  select 改动）；合并 select GEMM（−844 ms）≈ **17.3 s ≈ 1,900 tok/s**（与 lead 的 17.2–17.5 s 估计一致；
  合并后需在 main 上验证 token 流 + PPL）。

## 1 计时：gguf 下 32K 的构成（before，`4c273267`）

| 相位 | ms | 占比 | 说明 / roofline |
|---|---:|---:|---|
| gemm gate/up | 2,525 | 13.9% | 172k 次 cublasGemmEx（每 expert M=1–300）；42 TFLOPS（down 56、muBLAS 8K 78.5） |
| gdn recurrence | 1,984 | 10.9% | 12 层 GDN × 7 chunk = 7.87 ms/层·chunk；bench 16.4 ms/层（引擎 23.6，差额待查） |
| qsa attn | 1,956 | 10.7% | prefill-attn 的 dense-base 路径（已降到 854，见 §7） |
| hc read | 1,513 | 8.3% | HC 投影 3 GEMM × 2 half × 48 层 = 67.6 TFLOP → **44.8 TFLOPS**（峰值 57%） |
| qsa select | 1,457 | 8.0% | scores 1,043（warp，L2 受限）+ topk 429 |
| qsa proj | 1,394 | 7.6% | 12 层 QSA 投影，~22 TFLOPS（待查：dequant-to-scratch 每 chunk 重做 + 小 N） |
| handoff | 1,271 | 7.0% | 7×4 ms D2H + **1,241 ms 等 card1 倒数第二块** |
| dequant | 1,031 | 5.7% | 172k 次（gu、down 两个 kernel/expert） |
| gdn | 999 | 5.5% | GDN 投影（qkv/z/alpha/beta），33 TFLOPS |
| gemm down | 979 | 5.4% | 56 TFLOPS |
| combine | 743 | 4.1% | ≈705 GB/s = DRAM 峰值 748 的 **94%**，无空间 |
| gdn out proj | 529 | 2.9% | |
| gather | 507 | 2.8% | 读 262 MB + 写 262 MB，≈1 TB/s（L2/DRAM 混合），接近 |
| router+shared | 377 | 2.1% | shared expert 3 GEMM + router，56 TFLOPS |
| host grouping | 276 | 1.5% | 同步 + D2H + 计数 + H2D |
| ple | 184 | 1.0% | PLE block |
| conv / embed / ple wait | 137 / 121 / 71 | | |
| steps / plan | 1 / 0 | | seq 计划每 prompt 只建一次 |
| wait copy gpu | 157 | 0.9% | 流式搬运的 GPU 等待（gguf 非驻留全在 RAM tier → 直 DMA） |
| **drain** | **1,159** | — | card1 最后一块（2047 token）单独跑 |
| **prompt** | **19,398** | | wall 19,385（timing）；clean 19,239 = 1,703.2 tok/s |

**尾部模型**：墙钟 = ΣA + 尾巴；尾巴 = max(0, B_倒数第二 − A_最后) + B_最后。5120×6+2047 时：
card0 各块 ~2.48–2.80 s（随位置增长，qsa select 变大）、card1 各块 2.26–2.53 s、最后块 A=1.29 / B=1.16；
尾巴 = max(0, 2.53−1.29)+1.16 = 2.40 s ✓。D2H 微基准（`/tmp/d2h_bench.mu`，200 MiB）：**D2H 53.4 GB/s
（4 ms）、H2D 53.0、kernel→mapped host 28.3、peer 0→1 24.1** → handoff 的 1,271 ms 里拷贝只占 28 ms。

## 2 qsa select：稠密 FP32 GEMM scores（`MAYA_SEL_GEMM`，默认开）

**根因**：`qsa_block_scores_tc` 在 MUSA 上被 `#if defined(__HIPCC__) return false;` 编译掉（MUSA 没有
`mma.sync`；compat 头把 `__MUSACC__` 映射成 `__HIPCC__`），所以 32K prompt 一直走 `block_scores_kernel`：
8 warps/block、每 (query, block) 对一个 warp，重读 q_idx（4 head × 128 × 4 B = 2 KB）与池化 key（512 B）——
每层每 chunk 约 3 GB L2 流量（~52 GB/层-chunk 按 5120 查询计，实测 17 ms/层-chunk → 与 L2 带宽吻合）。
**改法**：`Gemm::f32`（`gemm.cu`，cublasGemmEx FP32→FP32，行步长可给）；对每个 256-query batch：4 个 GEMM
`[nq,128]×[128,reach]`（每个 indexer head 一个，reach = batch 内最大 n_bid+1，K=128 小但输入只读一次），
`qsa_block_scores_gemm_post` 做 relu 并按 head 顺序累加（与 warp 版加法顺序一致），
`qsa_block_scores_gemm_tail` 用 `dead` 按 warp 版原式算 tail block（含 +1e9），覆盖 GEMM 在 b=n_bid 的错值。
临时缓冲 `sel_tmp` = `sel_batch × max_blocks` floats = 18.9 MB，放在 prompt 路径现有 region 内
（`qsa_set_bytes` / `carve` / `bytes_needed` 三处同步加；region = max(attention, moe, qsa)，加后仍是 moe 最大，
不抬高借用的 cache 槽数；各跑仍然走 "allocates its own buffers (too few cache slots to borrow)" 与原基线相同，
2182 MiB free 不变）。
**结果**：`qsa sel scores` **1,043 → 337 ms**（−706 ms）；prompt 19,398 → **18,554 ms（1,766.1 tok/s）**；
其他相不变（dequant 1,042、GU 2,506、down 931、gdn rec 1,984、hc 1,514、attn 1,971、qsa proj 1,395、handoff
1,191、drain 1,060；GPU timeline 18,542）。
**正确性**：128 token 贪心流 md5 = `85595f8c64034bf879c4dbc3db27b82e`（128/128 与基线相同）。数值上不是
逐 bit（FP32 GEMM 的求和次序与 warp 的 4+树不同），但这条 32K 输入的选择→贪心输出完全一致。
**开关**：`MAYA_SEL_GEMM=0` 回退 warp 版；`MAYA_SELECT_OLD=1` 也回退（老 A/B）；MUSA 上 tc 先试（返回 false）。
残余 337 ms：4×GEMM（K=128，小 K）+ 4 次 post pass + tail kernel；可试 sel_batch=512 或把 relu-sum 融进
epilogue（需自写 kernel）。

## 3 尾块拆分（`MAYA_PREFILL_TAILSPLIT`，默认关）

`chunk_len`：剩余 token 在 (m.T, 2·m.T] 时拆成两块（倒数第二 = rem − last，最后 ≈ 47% rem，128 对齐）：
32K → 5×5120 + 3839 + 3328（仍 7 块）。
**A/B（s2b vs s1，同二进制、同命令，仅 env 不同，均带 timing）**：
- prompt（timing）**18,448 ms vs 18,554 ms（−106 ms）**；`handoff` 1,191 → **556 ms**（−635，等 card1 倒数
  第二块的等待按预期缩短），但最后一块变成 3328 → 尾部 drain 1,060 → **1,661 ms**（+601）；各 compute 相不变
  （GPU timeline 16,787 + 未归属 1,661 = wall 18,448；这次 drain 没被计到 `drain` 相里，见下）。
- **问题：这次跑解码在 ~18 个 token 后段错误**（没有 DONE/serve prompt 行；out 只有 18 个 T + STAT；前 18 个
  T 与基线逐 token 相同）。与上一轮 `p8192`（最后块 8191）的"~18 token 后段错误"症状相同；`s1`（最后块 2047）
  正常 128 token。**原因未查**（怀疑解码/verify 路径对最后块大小有隐含假设或与 VRAM 余量有关，两例 free 都
  偏低：2182 / 3080 MiB；不是这次要修的范围）。**因此默认关、不采用**；报告为"−0.1 s，但解码不稳，弃"。
- 另：这次 `drain` 相 0 而 wall−phases = 1,661 ms（`MAYA_PREFILL_TIMING` 的 drain 归因在尾部两块拆分时
  漏计，`s1` 正常计到 1,060）；若以后再用 tailsplit 需要一起看。

## 4 dequant / GEMM 双缓冲重叠（`MAYA_DEQ_OVERLAP`，默认关）——负结果

把 dequant 移到独立流 `m.dq`（`dq_gu_ready[DQ]`/`dq_d_ready[DQ]`/`dq_free[DQ]`，DQ=2 双缓冲），compute 流
等 gu ready 做 gate/up、等 down ready 做 down；`used[slot]` 在 cs 上等 down-ready 后记（blob 读完），
`dq_free` 在 down GEMM 后记。A/B（t1：`MAYA_DEQ_OVERLAP=1`，其余同 t0）：
**prompt 21,360 ms（1,534.0 tok/s）vs 19,398（1,689.3）= +1,962 ms**；`dequant` 1,031→1,738、`gemm gate/up`
2,525→2,730、`gemm down` 979→**2,298**、`host grouping` 276→363、`wait copy gpu` 157→11；GPU timeline
18,226→20,112。**判断**：每 expert 的跨流事件（3 wait + 4 record）开销大于藏掉的 dequant，且 down 必须等
另一个流上的 dequant，两条流没有真正重叠（MUSA 上跨流事件代价高）；down 相变差最多。→ **默认关**，代码留作
A/B 臂；以后若再试，方向是"一条流做完 deq_gu 再让 GEMM 等"，不要跨流 ping-pong，或者直接把 dequant 融进
GEMM（见 §8）。

## 5 gdn recurrence：独立 bench 与结论（不采用）

bench `/tmp/gdn_bench.mu`（48 SM、T=5120、S=128、HV=48、HK=16、C=10240、ZV=6144；负 gate/小 beta 的稳定
输入、非零初值；每层 12 层 GDN）。逐 bit 对拍：`v1/v6/v7/v8` 的 `oc`/`state`/`y` 全 diff = 0。
| 变体 | cols ms | out_norm ms | 合计 | 结论 |
|---|---:|---:|---:|---|
| v0 基线（5 sync） | 16.38 | 1.15 | 17.53 | 引擎 23.6 ms/层（差额 ~6 ms/层待查） |
| v1 去一次 sync（4 sync） | 16.29 | 1.14 | 17.44 | 逐 bit 同；sync 不是瓶颈 |
| v6 v1 + q/k 预取 | 17.30 | 1.14 | 18.44 | 逐 bit 同；略慢 |
| v2 转置布局 + warp shuffle（1 sync/token） | 38.74 | 1.14 | 39.88 | **2.3× 慢** |
| v3 v2+预取 / v4 NCB8 / v5 NCB2 | 64.8 / 76.8 / 61.6 | | 66–78 | 2.5–3.8× 慢 |
| v7 CB=16（64 线程块，384 块） | 46.66 | 1.14 | 47.80 | 逐 bit 同；慢 2.7× |
| v8 CB=8（32 线程块，768 块） | 80.00 | 1.13 | 81.14 | 逐 bit 同；慢 4.6× |
**为什么慢**：64 线程/32 线程块每块重读全部 q/k（128+128 个 float）且块数×2/×4，总 L2 流量上升；转置布局把
状态列的 4 个行组放到同 warp 的相邻 lane，state 的行跨步访存变成 4 段分散 + shuffle 变长链，省下的同步
抵不过。**唯一能加线程数的是 RG>4（8/16 行组，每线程 16/8 行）**，但那改变求和的结合次序 → 不逐 bit，
需要重新验证 token/PPL；本轮没测，留作后续（若要试：bench 加 RG=8/16 变体，diff 预期非零但可看 token）。
另外更正上一轮报告的口误：**每卡 12 层 GDN（36 层两卡），不是 36 层/卡**；引擎 1,984 ms = 两卡各 7 个
chunk × 12 层 → 7.87 ms/层·chunk ≈ 4.6 µs/token·层。

## 6 正确性 / 质量

- 128 token 贪心流：`s1`（默认开关，timing）md5 = `85595f8c64034bf879c4dbc3db27b82e`（与基线 128/128 相同，
  也与上一轮 val5120/p5120r96/p6144/f5120/g8192/g8192t 相同）。
- PPL：**本次 commit 没有重跑**（排队的 `ppl_d2_mmq` 被 lead 清掉以让 decode-breakdown 的 p3 先过；参考值
  **7.061** 是上一轮在 4c273267 上测的）。理由：selgemm 只改 qsa select 的 scores；PPL 的 prompt 1099 token、
  `n_kv ≤ 1099 < 2051` → `qsa_block_topk` 走恒等（`n_kv <= width`），长上下文 dense attn 也不启用 →
  scores 的值不进 PPL 的结果；ttoken 流又逐 token 相同。**若需正式复盘，在 main 上用 2 分钟跑一遍 `/tmp/ppl.py`。**
- clean 标准跑：`cleanx`（`MAYA_PREFILL_TIMING` 关；`--experts-from-gguf on`；默认开关）：
  **prompt 18,288 ms = 1,791.8 tok/s**；decode 3,628 ms = 35.3 tok/s（128 token，drafts 107/109）；
  128 token md5 = `85595f8c64034bf879c4dbc3db27b82e` ✓；2182 MiB VRAM free（与基线同）；
  对比 `4c273267` clean 19,239 ms / 1,703.2 → **−951 ms，+88.6 tok/s（+5.2%）**（timing 跑 s1 18,554，说明
  这次 timing 自身多了 ~0.27 s，故以 clean 对比为准）。

## 7 改动与开关（commit `4ebb5e47`，wt-d2，未 push）

- `include/strata/prefill/gemm.hpp`、`src/prefill/gemm.cu`：`Gemm::f32`（FP32 GEMM，行步长 ldx/ldw/ldy）。
- `include/strata/kernels/qsa_select.hpp`、`src/kernels/cuda/qsa_select.cu`：`qsa_block_scores_gemm_post`（relu-sum，
  add 标志）、`qsa_block_scores_gemm_tail`（dead 键 + 1e9）及导出。
- `src/prefill/prefill.cpp`：
  - select 循环：tc → （MUSA 上 false）→ 稠密 FP32 GEMM（`MAYA_SEL_GEMM`，**默认开**；=0 回退 warp；
    `MAYA_SELECT_OLD=1` 回退）；`sel_tmp` 字段 + `qsa_set_bytes`/`carve` 各加一处。
  - `MAYA_PREFILL_TIMING`：新增 `qsa sel scores` / `qsa sel topk` 两相（select 拆开；原 `qsa select` 不再出现）。
  - `MAYA_PREFILL_TAILSPLIT`（**默认关**；=1 开）：`chunk_len` 尾部两块 53/47 拆。
  - `MAYA_DEQ_OVERLAP`（**默认关**；=1 开）：`m.dq` 流 + 6 个事件 + DQ 双缓冲的 FP16 路径分支（MMQ 路径未动）。
- 默认未变：`MAYA_PREFILL_FIRST/TAIL=0`、`MAYA_PREFILL_MMQ=0`（标准命令）、`MAYA_TOPK_OLD=1`、`MAYA_POOL_SPIN_US=100`、
  `MAYA_PREFILL_RING`、`MAYA_PREFILL_ISSUER=1`、`MAYA_PLE_BATCH=1`。
- 过程注记：排队中的 `s2`、`clean2`、`s2b`、`t2` 各有一次被外部清理误杀（等待中的 `flock ... ./build-musa/maya`
  cmdline 命中 `grep build-musa/maya` 式清理；rc=137、err/out 空；不是本代理所为）。之后改为经 `/tmp/ppbin`
  符号链接启动（等待中的 flock cmdline 不含 build-musa/maya），未再被误杀。

## 8 未完成 / 建议

1. **qsa sel topk 429 ms**：`block_topk_reg_kernel` 1024 线程/块、4 轮 256 桶 radix，每轮 thread 0 的 256 步
   串行找 digit + 多次 syncthreads；可改并行后缀和+二分、或 512 线程（TK_PER=37 覆盖 73K 上下文）、或把
   hist fold 并行化。预计 −0.2 s。
2. **qsa sel scores 337 ms**：4×GEMM（K=128 小 K 效率低）+ 4 次 post pass；sel_batch=512 或 epilogue 融合。
3. **gemm gate/up 2,525 ms**：172k 次 small-M GEMM（42 TFLOPS vs down 56、muBLAS 8K 78.5）；要么 grouped
   GEMM（大改写），要么加 chunk 摊薄每 chunk 固定开销（dequant 147 ms、GEMM 启动、hc 固定；`--prefill
   6144/8192` + 抬 RAM tier 可减少块数，但 8192 会伤 decode cache 槽，需一起看）。
4. **gdn recurrence**：RG=8/16（不逐 bit，需验证 token/PPL）或把 gdn 投影/递推融合；引擎 23.6 vs bench 17.5
   ms/层 的差额待归因。
5. `hc read`（44.8 TFLOPS）、`qsa proj`（22 TFLOPS）、`gdn`（33 TFLOPS）的 GEMM 效率低于 8K 实测 78.5：
   查 muBLAS 形状/算法或 `native_proj` 每 chunk 重做 dequant-to-scratch 的代价（后者可改成缓存 bf16 副本或
   融合 dequant）。
6. **tailsplit 解码段错误**的根因（若以后想用尾块拆分）：`p8192`（最后块 8191）与 `s2b`（最后块 3328）都是
   ~18 token 后崩，前 18 token 与基线相同；`s1`（最后块 2047）正常。
7. 与 attn 的合并验证：`c0d14baa` + `4ebb5e47` 在 main 上跑 clean 32K + token 流 + PPL（预计 ~17.3 s ≈ 1,900
   tok/s）。
