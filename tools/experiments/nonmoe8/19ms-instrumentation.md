# 19 ms 主机侧串行的拆解方案

读者：lead（由你改 src/ 与重编）。2026-11-30，nonmoe-lab。
现状：8 卡 auto 切分，每轮 wall 61.60 ms（带 profiler），head 组 pass 40.30 ms，tail 组 pass 42.62 ms，
两组只重叠 21.3 ms，**每轮 19.0 ms 落在两组 ledger interval 之外**（占 token 31%）。
已经排除的三个旋钮（同 prompt 32K+256，四臂各 80 秒，token 流 md5 全同 `484a5bf2`）：

| 臂 | decode | tok/s |
|---|---:|---:|
| base（无 knob） | 13504.9 ms | 18.96 |
| `MAYA_GLM_SPEC_BOUNDARY_N=8` | 13450.6 ms | 19.03 |
| `MAYA_GLM_SPEC_SCR_RING=2` | 13502.4 ms | 18.96 |
| `MAYA_GLM_SPEC_SCR_RING=2 MAYA_GLM_SPEC_PIPE=1` | 13515.9 ms | 18.94 |

所以 19 ms **不在 stream 同步上**。下面按「先不改代码」到「要改」排序。

## 第 0 步（不改代码，先做这个）

`decode_spec` 里已经有 6 个 host 相位计时器，由 `MAYA_GLM_SPEC_PROF=1` 打开
（`glm_fast_path.cu:8820` 附近的 `lap_names[]`，收尾在 `:9152` 打印 ms/call）：

| 相位 | 覆盖什么 | 预期 |
|---|---|---|
| `wait tail` | `take()` 里 `wait_event(ev_done_at(q+1))` 的阻塞，即等 tail 组跑完 | ≈ tail pass |
| `draft` | `fast_mtp` + `wait_event(ev_mtp)`，即草稿块 + 草稿 argmax 的 host 往返 | 关键嫌疑 |
| `redo` | 错草稿的 `kda_all(true)` + `spec_head` 重跑 | ≈0（接受率 99.2%） |
| `enqueue tail` | `spec_tail_front` / `spec_tail` 的入队（含其中的 sync 与 `fast_boundary`） | 关键嫌疑 |
| `enqueue head` | `spec_head` 的入队（含其中两处 sync） | 关键嫌疑 |
| `emit` | 输出一个 token 的 host 工作 | ≈0 |

**只要一次 80 秒的运行**（8K ctx + 256 out 就够，相位结构不随上下文变），就能把 19 ms 分到 4 个非零相位上。
判据：`wait tail + draft + enqueue tail + enqueue head − tail pass` 就是那 19 ms 的构成。

## 第 1 步（若第 0 步指向 `enqueue tail` / `enqueue head`，加这批 mark）

现在的 `lap()` 只在函数粒度上计时。要拆到「哪一次 sync」，在下面几处加 `std::chrono` host 计时
（不要用 `mark()`／事件，那是 device 侧的，会把问题又搅回 stream）：

| 位置 | 记什么 |
|---|---|
| `spec_tail_front` `:8407` `cudaStreamSynchronize(F->cs)` 前后 | 前端 part 的 sync 等待 |
| `spec_tail_front` `:8411` `fast_boundary(err)` 前后 | boundary 的 host 开销（含 `:6112` 的 sync 与 `while (processed<expected)`） |
| `spec_tail_front` `:8420` 循环里，每个中间 part 的 `cudaStreamSynchronize` + `fast_boundary` 前后 | **8 卡下这里 3 个 part 各一次，是候选里最可疑的一处** |
| `spec_head` `:7981` `if (spec_pipe())` 分支与 `:8065` 前后 | 头组的两处 sync |
| `take()` 里 `glmfast::wait_event(TL->fast_->ev_done_at(pp), ...)` 前后 | 已经在 `wait tail` 相位里，不必再加 |
| `draft()` 里 `wait_event(TL->fast_->ev_mtp, ...)` 前后 | 已经在 `draft` 相位里，不必再加 |

建议直接扩 `spec_t_[]`：从 6 个槽扩到 12 个（6 个相位 + 6 个 sync/boundary 子槽），收尾打印一并输出。

## 第 2 步（若第 0 步指向 `draft`）

那就是真依赖，不是同步：草稿必须读 tail 在 q+1 的 hidden state，所以 head 组的下一位置只能等它。
两条可行方向，都不是环境变量：

1. **把 NextN 草稿块搬离 tail 组的最后一张卡**（现在在 CUDA7，和 tail 的 pass 串在同一条 stream/同一个池上）。
   搬到一张不在关键路径上的卡（8 卡时空闲显存 172 GB，草稿块只要 751 MB 级），
   让它与 tail 的 q+2 pass 并行；代价是它要跨卡读 tail 的 hidden state（64 KB hop，本来就有）。
   另一台机器的 R82 对同类改动估 +6.5%，值得在我们的账上重估。
2. **换草稿源**：`MAYA_GLM_NGRAM_DRAFT`（`glm_ngram_draft.hpp`）的 n-gram 草稿不依赖 tail 的 hidden state，
   因此不占这条依赖；代价是接受率下降。只有接受率仍 ≥90% 时才可能净赚。

## 一个不要追的线索（我原先报错了，纠正）

`mtp_eh_proj` 0.803 ms / 27.5 MB / 34 GB/s 看起来像「白送 1.3%」，**但它不是独立成本**：

- 它的 kernel 本身是 **136.5 µs / 201.7 GB/s**（R43 §4 的单卡探针，同形状同内核）。
- ledger 的 `ms` 是「上一个 mark 到本 mark」的区间，草稿块入口之前那段 **host 间隙**（`take()` 返回后的
  host 工作 + 草稿块的 embedding 反量化与 H2D）被算进了这个区间。
- **那 0.67 ms 的差就是第 0 步要拆的那 19 ms 的一部分**，不能再单独算一次收益。
- 顺带：`mtp_emb_pending` 那条路（pinned `mtp_emb_h` + event）已经避开了 `cudaStreamSynchronize`，
  所以入口处没有「等整个 stream」的同步；剩下的只是 host 反量化 + 一次 16 KB H2D。
