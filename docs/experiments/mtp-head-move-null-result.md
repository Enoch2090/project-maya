# 把 NextN 草稿块搬出 tail 组：实测 0 收益，§11.4 的前提被推翻

读者：lead、nonmoe-lab、引擎开发者。2026-11-30，作者 draft-move。
状态：**实测完成。方案按预期实现并生效，收益 0（-0.15%），原因已定位；改动已回滚。**

## 0. 结论

1. **把草稿 head（316 MB，占草稿块 592 MB 的 53%）从 CUDA7 搬到 CUDA0，解码 52.75 → 52.83 ms/tok（-0.15%，略慢）。**
   不是实现没生效：日志有 `glm spec: the draft head runs on CUDA0 for CUDA7 (one 16384 B hop a round)`，
   CUDA0 dense weights 1.37 → 1.85 GB（+496 MB，`output.weight` 整张就地读），pool 仍 `complete`。
2. **原因是 §11.4 的账算错了**：草稿块**本来就不在 tail pass 的关键路径上**。CUDA7 是 tail 组的最后一棒，
   它的层要等 CUDA4→5→6 的接力 hop（约 27.6 ms）才能开始；草稿块在轮起点就能跑，2.5-3 ms 内跑完，
   **全部藏在 CUDA7 的等 hop 空窗里**。搬走它的字节不会让 tail 的 token 早到。
3. **因此全量搬 592 MB 也是 0，不需要做。** `nonmoe8-analysis.md` §11.4 的 +5.7% 应撤回。

## 1. 改了什么（已回滚，patch 在 `/tmp/draftmove/mtp_head_move_full.patch`）

`MAYA_GLM_MTP_HEAD=1`（默认关）：
- 加载期：head 组第一个 part（CUDA0）也装 `output.weight`（496 MB，草稿 head 是它的前 98741 行，就地读），
  并做 vocab 扫描 / `mtp_draft_setup` / 自己的 `mtp_logits`/`mtp_tok`/`mtp_tok_h`/`ev_mtp`。
- decode_spec：新增 `DP`（跑草稿 head 的 part）。草稿块仍跑在 CUDA7（读它自己的 carrier row 和 cache），
  用 `fast_mtp(..., head=false)`（现成的拆分点，「the caller runs the head」）停在 shnorm，
  再 1 次 16 KB D2H → pinned → CUDA0 H2D，CUDA0 上跑 GEMV + argmax + read-back + `ev_mtp`。
- 关掉时：`mtp_head_here_` 恒 false、`DP` 为 null、不分配、走原分支。

## 2. 数据

同一 prompt（32K ctx + 256 out）、`--layer-split auto`、8 卡、无 PROF、`MAYA_GLM_REPEATABLE=1`，ABBA 各两次：

| run | `MAYA_GLM_MTP_HEAD` | decode ms/tok | tok/s | token md5 |
|---:|---:|---:|---:|---|
| 1 | 0 | 52.79 | 18.94 | `484a5bf2` |
| 2 | 1 | 52.84 | 18.93 | `484a5bf2` |
| 3 | 1 | 52.82 | 18.93 | `484a5bf2` |
| 4 | 0 | 52.71 | 18.97 | `484a5bf2` |

- 关掉臂与干净基线（52.72 ms，md5 `484a5bf2`）**逐位一致** ✓
- 打开臂 token 流也一致（搬 head 不改浮点结果），且两次可复现 ✓
- 两臂 CUDA0 pool 都是 `complete: every expert, 3 spares and 98 lendable slots a layer`（389 slots/layer，
  和 arm0 相同；`vram hit 100%`）✓

## 3. 为什么是 0：诊断（`MAYA_GLM_SPEC_PROF=1`，仅诊断，不作速度依据）

| 相位 (ms/step) | HEAD=0 | HEAD=1 | 变化 |
|---|---:|---:|---:|
| wait tail token | 45.54 | 45.35 | **-0.19** |
| **draft** | **0.03** | **1.43** | +1.40 |
| enqueue tail | 4.93 | 3.73 | -1.20 |
| enqueue head | 2.52 | 2.56 | +0.04 |
| round 合计 | 53.02 | 53.07 | +0.05 |

| CUDA0 | HEAD=0 | HEAD=1 |
|---|---:|---:|
| DEVICE token | 16.22 | 16.22 |
| gap before | 36.10 | 36.14 |

读法：

1. **`wait tail token` 几乎没动（-0.19 ms）**。这是判据：如果草稿 head 的 316 MB 原来串在 tail pass 里，
   搬走后 tail 的 token 应该早到约 1.24 ms。它没有。**所以那 316 MB 原来就在 CUDA7 的空窗里。**
2. **`draft` 相位 0.03 → 1.43**：搬过去的 head 让主机多等了 1.4 ms（这是「替代解释」，确实存在）。
   但它没有拖慢 round（+0.05 ms），因为 head 组每轮有约 36 ms 空档（`gap before 36.1`），这 1.4 ms 被它吸收。
3. 两者合起来：tail 侧没省下时间，head 侧吃掉了新增的等待，净 0。

**为什么 §11.4 的账会错**：它用 CUDA7 的 ledger 行（2287.2 MB/token、15.01 ms、152 GB/s）推断草稿块占 2.5-3 ms。
但 `spec_span_start` 是在**等上游 hop 之后**才记时的（代码注释原话「after the wait: the wait for the predecessor
is idle, not work」），草稿块的时间不进那个区间，**而它的 592 MB 字节进了分子**——152 GB/s 是分子加字节、
分母不加时间算出来的构造数。独立证据：§11.1 自己的 `draft` 相位就是 0.04 ms（主机等草稿时它早跑完了）。

## 4. 对后续的意义

- **不要再搬草稿块**（不管是 head、eh_proj、还是整块 592 MB）。搬多少都是 0。
- 真正的暴露项仍是 §11.3 的那两项：**主机入队 7.7 ms/轮** 与 `fast_boundary` 的串行同步，以及
  head 组 36 ms 的空闲。要动就动那里，不是动草稿块。
- 副产品：`MAYA_GLM_MTP_HEAD` 这条通路（跨卡 hop + 在另一张卡上跑 head）可以作为以后别的搬卡实验的骨架，
  patch 留着。

## 5. 产物

- patch：`/tmp/draftmove/mtp_head_move_full.patch`（164 行）
- 日志：`/tmp/draftmove/{base_1917,ab1_head0,ab2_head1,ab3_head1,ab4_head0,prof_head0,prof_head1}.log`
- 汇总：`/tmp/draftmove/{abba_summary2,prof_pair_summary}.txt`
