# 8 卡 Maya-L decode 基线（expand8 实验第 1 步）

2026-11-30，autodl-container-p5m4fn65fq-878a88ca（8×MTT S4000，单卡 48 GiB，合计 384 GiB，每卡 56 SM、L2 24 MiB、显存 8012 MHz × 384 bit ≈ 769 GB/s 理论带宽，128 核、内存 1007 GB）。
引擎二进制 `build-musa-q6-dense/maya`，md5 `6701a76341bb4b13c1ae60a27407301b`，干净 b352586（16:05 构建，未含任何展开改动）。未改 `src/`、`include/`。

## 配方

```bash
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
MAYA_GLM_REPEATABLE=1 MAYA_GLM_LANE_STEPS=0 MAYA_GLM_FIXED_MOVES=0 \
MAYA_GLM_CPU_CAL=/tmp/exp8/cpu_cal.txt \
./build-musa-q6-dense/maya --serve --glm-pack /root/autodl-tmp/models/Maya-L/pack \
  --max-context 131072 --expert-cache auto --prefill auto --kv-streaming off \
  --layer-split <split> --prompt-cache 0 < /tmp/exp8/gen_32k_512.txt
```

输入是 `GEN <max_new> temperature=0 <32769 个逗号分隔的 token id>`。引擎输出 `DONE <gen> <prompt> <prompt_ms> <decode_ms> ...`，tok/s = gen / decode_ms × 1000。
**注意 `id` 之间必须用逗号**，用空格会被当成只有一个 token 的 prompt，我第一跑就是这么错的（DONE 里 prompt=1）。

## 结果（32K 上下文 + 512 输出，各跑一次）

| 配置 | decode ms/token | decode tok/s | prefill tok/s | 备注 |
|---|---:|---:|---:|---|
| 8 卡 `--layer-split auto` | 52.57 | 19.02 | 888 | auto 切分 8/5/6/5/5/6/5/5 |
| 8 卡 `6,12,18,24,30,35,40` | 52.64 | 19.00 | 905 | 前 5 卡 6 层、后 3 卡 5 层 |
| 8 卡 `6,12,18,24,30,36,41` | 52.51 | 19.04 | 906 | 5/5/5/5/5/5/5/4 |
| 4 卡 `12,23,34`（同机对照） | 52.44 | 19.07 | 762 | vram_hit 99.82%，cpu lane 0.59 |
| 8 卡 `6,12,18,24,30,36,41` + 2048 输出 | 52.51 | 19.05 | 906 | 生成 1025 个 token 后遇 stop，见下 |

结论：**8 卡 decode 19.0 tok/s，prefill 905 tok/s；layer-split 在 19.00 到 19.04 之间，全部落在测量噪声里（±0.2%）。同机 4 卡是 19.07 tok/s，8 卡只快 0.4%。**

2048 输出的复核跑到 `DONE 1025 32769 36152.2 53817.9 stop`：只生成 1025 个 token 就遇到 stop token（随机 token prompt 加温度 0，输出退化后撞上终止符），decode 仍是 52.51 ms/token = 19.05 tok/s，与 512 输出那一跑一致，说明这个速度是稳定的、不是启动噪声。

`6,12,18,24,30,36,41` 这个切法与 auto 完全等价，没有"最优切法"可言。用 5 层均分的 `5,10,15,20,25,30,35,40` 试过，引擎直接拒绝：`8 boundaries need 9 devices, 8 available`，8 卡只能给 7 个边界值，最后一张卡吃掉剩余层数。

## 为什么 8 卡没有比 4 卡快

decode 一个 token 要串行走完 45 层，每层的计算量固定，layer-split 只是把同一份总工作分到更多卡上，单 token 的临界路径（各卡时间之和）不变。流水线并行只在同时有多个 token 在飞时提高吞吐；这个配方一轮只有 1 到 2 个位置（depth-3 投机默认关），所以多卡没有收益。4 卡时每卡 24.54 ms、一轮 53.8 ms 的 2.2 倍差就是这种"串行链加少量重叠"的表现。

因此 **8 卡的价值是显存（384 GiB 可以全量展开专家），不是算力**。要真正把 decode 推快，只有减少临界路径上的工作量：换展开格式（减少解包指令），或者把每层的 MoE 再切给两张卡（专家并行，引擎目前没有这个能力）。

## 每卡 pool 行原文（auto 切分）

```
glm fast: CUDA0 VRAM before the expert pool: 3.98 of 47.90 GB in use - dense weights 1.37, state/KV (131072 ctx) 0.32, activations 0.10, other (context, MTP, scratch, prompt path) 2.20
glm fast: CUDA0 layers [0,8) expert pool 23.03 GB, 389-389 slots/layer (1945 total) - complete: every expert, 3 spares and 98 lendable slots a layer
glm fast: CUDA1 VRAM before the expert pool: 3.06 of 47.90 GB in use - dense weights 0.67, state/KV (131072 ctx) 0.17, activations 0.09, other (context, MTP, scratch, prompt path) 2.13
glm fast: CUDA1 layers [8,13) expert pool 21.57 GB, 397-397 slots/layer (1985 total) - complete: every expert, 3 spares and 106 lendable slots a layer
glm fast: CUDA2 VRAM before the expert pool: 3.20 of 47.90 GB in use - dense weights 0.81, state/KV (131072 ctx) 0.17, activations 0.09, other (context, MTP, scratch, prompt path) 2.13
glm fast: CUDA2 layers [13,19) expert pool 24.78 GB, 380-380 slots/layer (2280 total) - complete: every expert, 3 spares and 89 lendable slots a layer
glm fast: CUDA3 VRAM before the expert pool: 3.24 of 47.90 GB in use - dense weights 0.69, state/KV (131072 ctx) 0.31, activations 0.09, other (context, MTP, scratch, prompt path) 2.16
glm fast: CUDA3 layers [19,24) expert pool 21.57 GB, 397-397 slots/layer (1985 total) - complete: every expert, 3 spares and 106 lendable slots a layer
glm fast: CUDA4 VRAM before the expert pool: 3.19 of 47.90 GB in use - dense weights 0.67, state/KV (131072 ctx) 0.17, activations 0.09, other (context, MTP, scratch, prompt path) 2.26
glm fast: CUDA4 layers [24,29) expert pool 21.57 GB, 397-397 slots/layer (1985 total) - complete: every expert, 3 spares and 106 lendable slots a layer
glm fast: CUDA5 VRAM before the expert pool: 3.17 of 47.90 GB in use - dense weights 0.81, state/KV (131072 ctx) 0.17, activations 0.09, other (context, MTP, scratch, prompt path) 2.10
glm fast: CUDA5 layers [29,35) expert pool 24.78 GB, 380-380 slots/layer (2280 total) - complete: every expert, 3 spares and 89 lendable slots a layer
glm fast: CUDA6 VRAM before the expert pool: 3.20 of 47.90 GB in use - dense weights 0.69, state/KV (131072 ctx) 0.31, activations 0.09, other (context, MTP, scratch, prompt path) 2.11
glm fast: CUDA6 layers [35,40) expert pool 21.57 GB, 397-397 slots/layer (1985 total) - complete: every expert, 3 spares and 106 lendable slots a layer
glm fast: CUDA7 VRAM before the expert pool: 3.86 of 47.90 GB in use - dense weights 1.16, state/KV (131072 ctx) 0.31, activations 0.12, other (context, MTP, scratch, prompt path) 2.27
glm fast: CUDA7 layers [40,45) expert pool 27.15 GB, 370-370 slots/layer, the draft layer 370 (2220 total) - complete: every expert, 3 spares and 79 lendable slots a layer
```

每张卡都打印 `all experts fit in the GPU pool; RAM tier is staging only`，`vram_hit=100%`、`ram_fetch=0`、`cpu lane=0.00/tok`。

| 项 | 数值 |
|---|---:|
| pool 合计（8 卡） | 185.02 GB |
| pool 之前固定占用合计 | 26.90 GB |
| 总占用 | 211.92 / 384 GB |
| 真空闲 | 172.08 GB |
| pool 内 spare + lendable 槽位 | 185.02 − 144.12 = 40.90 GB |

layers 区间是全部 45 层（前 3 层 dense、没有专家，所以 `[0,8)` 只有 5 个 MoE 层；`389 slots/layer × 5 = 1945` 正是这样来的）。

## 两点测量说明

1. 引擎默认启用 MTP 投机（日志有 `glm mtp: CUDA7 the MTP decode drafts ...`）。`temperature=0` 加随机 token prompt 会让模型退化到重复输出，实测 draft 接受率 99.6%（`508 of 510`），所以这个 tok/s 是"投机几乎全中"的乐观值。4 卡对照用同样输入，两者可比；真实文本输出会低于这个数。
2. prefill 905 tok/s 是 32769 token prompt 全程（36.2 s）。4 卡同机对照 762 tok/s，所以 prefill 上 8 卡比 4 卡快 18.8%（这里流水线并行确实有用，因为 prompt 有大量 token 在飞）。
