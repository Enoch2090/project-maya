# Maya-L 非 MoE 路径在 8×MTT S4000 上的优化探查

读者：lead 与引擎开发者。2026-11-30，作者 nonmoe-lab。
状态：**代码分析与字节账完成；微基准与整模型测量进行中。未实测的数字都标了「估」。**

目标：MoE 之外还能不能挤出 10% 以上的 decode 提升，以及具体改什么。

---

## 0. 结论摘要

1. **8 卡几乎不比 4 卡快**。本机 auto 切分、32K ctx、512 out 实测 `DONE 512 32769 36866.0 26915.3` → **19.02 tok/s（52.57 ms/token）**；四卡基线 18.58 tok/s（53.8 ms）。只快 2.4%。
   不是模型没放好（`vram_hit=100%`、`ram_fetch=0`、cpu lane 0），而是 layer-split 的 decode 是**接力**：一个 token 依次过 8 段，时间约等于各段（字节 / 带宽）之和。加卡只是把同一批字节切成更多段，**总和不变**；卡多能换来的只有段间重叠，实测这部分只值 2.4%。
2. **每 token 要读约 12.0 GB 权重**（8 卡，按 pack 的真实类型逐张量算）。这个账和四卡实测闭合：四卡同法估算 11.5 GB，与四卡 per-card 实测合计 11551.5 MB 只差 6-8%。
3. 非 MoE 部分的字节占比：**attention 投影 40%**、router 加 shared expert 9%、两个 output head 7%、dense FFN 3%、MTP 层本体 3%、hc 权重 1%。非 MoE 合计 **61%**，比 MoE routed 的 36% 大。所以「MoE 之外」不是边角料，是主战场。
4. 当前**聚合带宽 228 GB/s**（12.0 GB / 52.57 ms）。最好的 stage 能到 283-305 GB/s（head），最差 158（kda_out）。若所有 stage 都到 283，理论 42.4 ms → **+19.5%**。这是非 MoE 方向的物理上限，且不含任何字节削减。
5. 三个测点见 §5。**P1 在实测后改名成「重叠诊断」并成为最高优先**（见 §8）：每轮 61.6 ms 里有 19.0 ms 是主机侧串行，两组只重叠了 21.3 ms（满重叠应为 42.6 ms）。

---

## 1. 架构不是全 DSA（这一条改变了整个账）

model 元数据（shard 1 的 GGUF header 实读）：`block_count 46`、`nextn_predict_layers 1` → 主干层 0..44 共 45 层，层 45 是 NextN 草稿块。
`attention.head_count_kv` 逐层为 `[0,0,0,1,0,0,0,1,...]`，**0 表示 KDA（线性注意力）层，非 0 是 DSA（稀疏注意力）层**：

| 类别 | 层号 | 层数 | FFN |
|---|---|---:|---|
| KDA 注意力 | 0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38,40,41,42,44 | **31** | 层 0-2 dense（n_ff 12288），3-44 MoE |
| DSA 注意力（带 indexer） | 3,7,11,15,19,23,27,31,35,39,43 | **11** | 同上 |
| NextN 草稿块 | 45 | 1 | DSA 加 MoE 加自己的 head |

所以「attention 28.6%」其实是两种完全不同的东西混在一起，**KDA 是多数（31/45）**，而且它的字节比 DSA 还大：KDA 每层 attention 侧 115.7 MB，DSA 每层 104.3 MB。

### 1.1 每 token 权重字节（8 卡，单请求单 token）

按 pack 每个张量的真实类型算（Q6_K 210 B / 256 值，Q8_0 34/32，IQ3_S 110/256，Q5_K 176/256）：

| 项 | 每 token 字节 | 占比 |
|---|---:|---:|
| attention 投影，KDA 31 层 × 115.7 MB | 3587 MB | 30% |
| attention 投影，DSA 11 层 × 104.3 MB | 1147 MB | 10% |
| MoE routed（42 层 × 8 专家 × 12.98 MB） | 4360 MB | 36% |
| router（F32 4096→288，4.72 MB）加 shared expert（20.64 MB），42 层 | 1065 MB | 9% |
| 主干 output head 520.4 MB 加草稿 head 约 331 MB（子词表 98741/154880） | 852 MB | 7% |
| dense FFN（层 0-2，gate/up 4096→12288 加 down 12288→4096） | 372 MB | 3% |
| MTP 层本体：eh_proj 27.5 加一层 DSA 104.3 加该层 MoE 129.2 | 338 MB | 3% |
| hc（hyper-connection）权重 fn 16384→24 F32，45 层 ×2 | 141 MB | 1% |
| **合计** | **约 11.9 GB** | 100% |

对账：四卡（切分 12,23,34）同法估算 11.5 GB，与四卡实测 2767.5+2489.1+2473.9+3821.0 = 11551.5 MB 差 6-8%，差异来自 attn_k_b、attn_v_b 在 MLA 吸收里的读法和少数小张量，量级正确。

### 1.2 每层张量清单（决定 launch 形态）

KDA 层（31 个）：

| 张量 | 形状 | 类型 | 字节 |
|---|---|---|---:|
| attn_q / attn_k / attn_v | 4096→8192 | Q6_K | 3×27.53 MB |
| attn_output | 8192→4096 | Q6_K | 27.53 MB |
| ssm_beta / ssm_f_a / ssm_g_a | 4096→64 / 4096→128 / 4096→128 | Q8_0（引擎按 BF16 用） | 3.62 MB |
| ssm_f_b / ssm_g_b | 128→8192 | Q8_0 | 2.23 MB |
| ssm_conv1d q/k/v 加 ssm_a/dt/norm | F32 | 小 | 0.43 MB |
| hc_attn_fn / hc_ffn_fn | 16384→24 | F32 | 1.57 MB 各一 |

DSA 层（11 个）：

| 张量 | 形状 | 类型 | 字节 |
|---|---|---|---:|
| attn_q_a | 4096→1536 | Q6_K | 5.16 MB |
| attn_kv_a_mqa | 4096→512 | Q6_K | 1.72 MB |
| indexer.attn_k / compressor_gate | 4096→128 | Q8_0 | 0.557 MB 各一 |
| indexer.proj | 4096→32 | Q8_0 | 0.139 MB |
| attn_q_b | 1536→16384 | Q6_K | 20.64 MB |
| indexer.attn_q_b | 1536→4096 | Q8_0 | 6.68 MB |
| attn_k_b / attn_v_b | 256×512×64 | Q6_K | 6.88 MB 各一 |
| attn_output | 16384→4096 | Q6_K | 55.05 MB |

MoE 层（42 个，层 3-44）：router F32 4096→288 是 4.72 MB，shared expert gate/up 4096→2048 加 down 2048→4096 是 3×6.88 MB，routed 8 专家 × (gate 3.60 + up 3.60 + down 5.77) = 103.8 MB。

**注意 router 加 shared expert 每层 25.36 MB，是 8 个 routed 专家的 1/4，而且 F32 与 Q6_K 混在一个 launch 里。**

---

## 2. attention 的调用链（每层几个 kernel、每次多少字节）

`fast_layers`（`src/core/glm_fast_path.cu:6915`）逐层：
`hc`（hyper-connection 的 attention 侧读，同时把上一层 FFN 的输出加进残差）→ 按 `Ly.recr` 分两支 → FFN 侧 `hc` → MoE 或 dense FFN。

### 2.1 KDA 层：7 个 launch，attention 侧 115.7 MB

| 序 | 调用 | launch 数 | 每次字节 | 实测带宽（四卡 ledger） |
|---:|---|---:|---:|---|
| 1 | `gf::hc`（残差加 hyper-connection） | 1 | 约 2 MB | 未单独记 |
| 2 | **`gf::mv`，6 个 job**：q、k、v（4096→8192 Q6_K，各 27.53 MB）加 f_a、g_a（BF16 4096→128）加 beta（BF16 4096→64） | **1** | **85.2 MB** | **221 GB/s**（形状上限约 260） |
| 3 | `gf::kda_prep` | 1 | 小 | 未记 |
| 4 | `gf::kda_rec`（SSM 递推，读 KDA 状态 S） | 1 | 状态 64 head × 128×128 ×4 B = 4 MB 读加写 | 未记 |
| 5 | **`gf::mv`，1 个 job**：attn_output 8192→4096 Q6_K | **1** | **27.53 MB** | **158 GB/s**（上限 202，78%） |
| 6-7 | MoE 侧：`moe_gate_up` 加 `moe_down`（或 dense FFN 两个 `mv`） | 2-3 | 见 §1 | routed 约 90 GB/s |

**关键点：q/k/v 三个 27.5 MB 的矩阵已经合成一次 launch（`mv` 的 6 个 job）**，KDA 投影这一项没有「多次小 launch」的浪费，问题只是 221 对 260 的上限（85%）。真正低效的是 `kda_out`：单 job、4096 行、只有形状上限的 78%。

### 2.2 DSA 层：9 个 launch，attention 侧 104.3 MB

`fast_dsa_glm`（`src/core/glm_dsa_mixer.cu:445`）→ `glmdsa::mixer_layer`（`src/core/glm_dsa_mixer.hpp:167`）：

| 序 | 调用 | launch 数 | 每次字节 | 实测带宽 |
|---:|---|---:|---:|---|
| 1 | **`mv`，4 个 job**：q_a 5.16 加 kv_a 1.72 加 indexer.attn_k 0.557 加 idx_proj 0.139 | **1** | **7.6 MB** | **97 GB/s**（上限 137） |
| 2 | `glmd::set_dev_pos`（位置记录） | 1 | 24 B | 不适用 |
| 3 | `dsa_prep`（q/kv 归一化，写 latent、k_pe、index key 缓存） | 1 | 小 | 未记 |
| 4 | **`mv`，2 个 job**：q_b 20.64 加 indexer.attn_q_b 6.68 | **1** | **27.3 MB** | **204 GB/s**（上限 230） |
| 5 | `dsa_rope_q` | 1 | 小 | 未记 |
| 6 | `idx_score`（indexer 打分，池子超过 top_pools 才跑） | 0-1 | 小 | 未记 |
| 7 | `idx_topk` | 1 | 小 | 未记 |
| 8 | `mla`（吸收式 MLA：读 attn_k_b、attn_v_b 各 6.88 MB 加紧选中的 2048 格 latent） | 1 | 约 14-20 MB | 未记 |
| 9 | **`mv`，1 个 job**：attn_output 16384→4096 | **1** | **55.05 MB** | **181 GB/s**（上限 148，已超探针） |

**DSA 的两个小 launch 值得注意**：第 1 个只有 7.6 MB（2048 行 = 128 block），是全场最小的 launch，上限本来只有 137 GB/s，实际 97。它一共只占 11×7.6 = 84 MB/token（0.7% 的字节），**不值得为它改 kernel**；但它证明了一件事：**行数少的 launch 在这张卡上就是拿不到带宽**，这是 §4 里 228 GB/s 缺口的一部分。

### 2.3 有没有重复读

- KDA 的 q/k/v/f/g/beta 一次 launch 读完，无重复。
- DSA 的 q_a/kv_a 与 q_b/idx_q_b 是两次 launch，读的是不同张量，无重复。
- **唯一确定的重复读是 output head**：主干 head 与草稿 head 读同一份 `output.weight`，一个 token 读两遍（主干 520.4 MB 全词表，草稿 316 of 496 MiB 的子词表）。见 §3。
- `attn_k_b`、`attn_v_b` 在 MLA 吸收里按选中的 2048 格读，**不是**每 token 读全量 6.88 MB ×2；§1.1 按全量计入，估算可能偏高，等 ledger 校正。

---

## 3. output head 的调用链

### 3.1 主干 head（每轮 1 次）

`spec_tail_head`（`glm_fast_path.cu:8110`）与 `fast_token`（`:7132`）两处同构：

1. `glmres::res_head(g, R, output_norm.weight, hx, hxq, s)`：读 R（hc × n_embd = 16384 float，64 KB）与 output_norm F32 16 KB，写归一化后的 hx 与它的 q8_1 形式 hxq。**1 个 launch。**
2. **`gf::mv`，1 个 job：`output.weight` 4096→154880，Q6_K，520.4 MB。** 实测 274-283 GB/s（四卡 ledger 1.900 ms；探针 1.839 ms、283 GB/s；单卡纯读 661 GB/s）。
3. `gf::argmax`：1 个 launch，读 154880 float = 620 KB。
4. `cudaMemcpyAsync` 4 B D2H 加 `cudaEventRecord`。

**这个 head 是 ALU 受限而不是带宽受限**：Q6_K dense GEMV 实测 338.1 G值/s，154880×4096 = 634 M 值 → 1.88 ms，与实测 1.84-1.90 ms 对得上。纯读 520 MB 只要 0.79 ms（661 GB/s）。所以 head 想更快，得换更便宜的每值成本（见 §5 备选）。

### 3.2 草稿 head（每轮 1 次）

`fast_mtp` 末尾（`glm_fast_path.cu:7367`）：`gf::mv` 读同一份 output.weight；`sub` 打开时是「前 mtp_dv 行加收集的 mtp_dx 行」两次 job。本机启动行写着 `the MTP decode drafts over 98741 of 154880 tokens (316 of 496 MB a draft)`，即约 331 MB。

### 3.3 R44 的合并为什么不能重做，但可以绕

R44（`ed4ecab`）把两个 head 合成一次 `ncol=2` launch：微基准 1.435 倍（1.839 ms 一列对 2.639 ms 两列，省 520.4 MB 与 1.04 ms），**但整模型从 14.86 掉到 8.24 tok/s（-44.5%）**。原因写在 commit 里：草稿 head 的 argmax 是 head 组下一次 enqueue 的唯一输入，合并把它从 tail 组开始之前推到 tail 组结束之后，head（29.5 ms）与 tail（52 ms）的重叠被杀掉，一轮变成 tail 加 head 加 host。

**绕法不是「再合并一次」，而是把一次 launch 拆到多张卡上**（§5 P3）：argmax 依赖完全不动，只多一次 4 B 级的跨卡归约。

---

## 4. 8 卡的账：为什么加卡不加速度

### 4.1 auto 切分的每段负载

本机 auto 实测切分：`[0,8) [8,13) [13,19) [19,24) [24,29) [29,35) [35,40) [40,45)`，草稿块与两个 head 在 CUDA7。按 §1 的每层字节算每段：

| 卡 | 层 | 段内字节（估） | 相对 |
|---|---|---:|---:|
| CUDA0 | 0-7（3 个 dense 层与 6 个 KDA 层） | 1921 MB | 1.6 倍 |
| CUDA1 | 8-12 | 1213 MB | 1.0 倍 |
| CUDA2 | 13-18 | 1458 MB | 1.2 倍 |
| CUDA3 | 19-23 | 1202 MB | 1.0 倍 |
| CUDA4 | 24-28 | 1213 MB | 1.0 倍 |
| CUDA5 | 29-34 | 1458 MB | 1.2 倍 |
| CUDA6 | 35-39 | 1202 MB | 1.0 倍 |
| CUDA7 | 40-44 加草稿块加两个 head | **2326 MB** | 1.9 倍 |

首尾两段是中间段的 1.6-1.9 倍，接力被这两段拖住。**这两段一个装着 3 个 dense 层，一个装着草稿块与两个 head，都不是「多分几层就能摊薄」的东西。**

### 4.2 接力模型对卡数的解释

组内一个 token 依次过每张卡，所以一组的时间等于该组每张卡（字节 / 带宽）之和。把层从 A 卡挪到 B 卡只是重新分配，**总和不变**。spec decode 里唯一真正的并行是 **head 组与 tail 组各跑一个位置**（`decode_spec` 默认路径每轮：tail 组跑 q+2 一个位置，head 组跑 q+3 一个位置），所以一轮的时间约为两组时间的较大者，加上没被盖住的部分。

按字节算，auto 切分下 head 组 5794 MB、tail 组 6199 MB（tail 重 7%），但 tail 还额外扛着草稿块的入口等待、两个 head 的 argmax 到 host 的依赖、每轮 `take()` 必须等它结束。**哪一组是限速组必须实测，这是 P1 的第一件事。**

卡数不敏感的一个推论：**`MAYA_GLM_SPEC_HEAD`（head 组的卡数）本身不该显著改变速度**，它只改变组内接力段数与 hop 次数。如果扫出来敏感，说明有未发现的串行点，那反而是个机会。

### 4.3 228 GB/s 的缺口在哪

聚合 228 GB/s 对各 stage 上限（四卡探针，同一 kernel 同形状）：head 283-305、kda_proj 221/260、kda_out 158/202、dsa_q 204/230、dsa_out 181/148、router_shexp 134/194、dsa_proj 97/137。

两类缺口：
1. **形状注定的低上限**：行数少的 launch 拿不到带宽（dsa_proj 7.6 MB 只有 137 的上限）。这类只能靠「把更多行塞进同一次 launch」或改 kernel 形态，字节太小不值得。
2. **没到自己的上限**：kda_out 78%、router_shexp 69%、kda_proj 85%。这类是 `MAYA_GLM_MV_SHAPE` 能碰的（P2）。

若所有 stage 都能到 283 GB/s，12.0 GB / 0.283 = 42.4 ms → 23.6 tok/s，**+19.5%**。这是非 MoE 的物理上限，不含任何字节削减。

---

## 5. 三个测点

### P1（最高优先）：定位限速组，把切分点挪到两组时间相等

**改什么**：不改代码，只用 `--layer-split` 与 `MAYA_GLM_SPEC_HEAD`。
**为什么现在不知道答案**：两组字节只差 7%（估），但 tail 组多扛草稿块入口等待与两个 head 的 host 依赖，实际哪组慢没测过。
**验证方法**：
1. 一轮 `MAYA_GLM_R63_STAGE=1` 加 `MAYA_GLM_PROF=1`（32K ctx 加 64 out）：读每卡 `ms/token` 与 `MB/token` 的 ledger 行，比较 head 组 4 张卡与 tail 组 4 张卡的忙碌时间与空转。
2. 若 tail 限速：把界从层 24 往前挪（tail 少拿层），例如 `6,12,18,23,29,35,40`、`6,12,17,22,28,34,40`。
3. 若 head 限速：把界往后挪，例如 `6,12,18,25,31,37,42`。
4. `MAYA_GLM_SPEC_HEAD=3/5` 各一次，确认卡数不敏感（不敏感才是接力模型对）。
**预期收益**：若两组时间差 10%（比如 26 ms 对 23.6 ms），挪到相等就是 -2.4 ms/token 约 +4.8%；若差 20%，+10%。**唯一有希望到 +10% 的单点改动，且不改代码。**
**风险**：低。显存极宽松（pool 合计 185.02 GB、总占用 211.9/384 GB、每层还有 79-106 个可借槽），挪几层不会掉出 `vram_hit=100%`。token 流不变（切分不影响数学，只影响谁算哪层）。

### P2（第二）：扫 `MAYA_GLM_MV_SHAPE=r,u,wpb,lds`

**改什么**：环境变量，不改代码。默认 `r=2,u=1,wpb=8,lds auto`。
**为什么**：默认形状是**在 Radeon 8065S APU 上量出来的**，只在四卡整模型上确认过一次 1.053 倍，**没有在 S4000 上按 Maya-L 的真实 7 个形状重扫过**。S4000 是 HBM 独显，与 APU 的 LPDDR5X 延迟特性相反（引擎注释也写了「在这张卡上 in-flight 深度越深越差」）。当前 kda_out 只到形状上限的 78%。
**关键约束**：`g_mv_r/u/wpb/lds` 是**全进程共享**的四个原子量，一个形状要同时服务 4096 行（kda_out）到 154880 行（head）的 launch，所以要找「按字节加权总时间最小」的折中，不是每个形状各自最优。
**验证方法**：`tools/experiments/nonmoe8/mv_shape_bench.cu`（单卡、模型无关、用引擎自己的 `gf::mv`，7 个真实 job 组合 × 3×3×2×3 = 54 个形状），按每 token 字节加权排名，取前 3 名上整模型 ABBA。
**预期收益**：+1-3%（保守估计）。**实测见下面的 P2 结果：全局换形状只值 +1.0%，这条路基本可以关掉；但每 stage 各自的形状表值 3.1%。**
**风险**：极低。形状只改 launch 参数，各组合实现在同一份 kernel 源码里；归约顺序不变时结果逐位相同。

### P2 实测结果（2026-11-30 16:36，单卡 S4000，54 个形状 × 7 个真实 job 组合）

工具：`tools/experiments/nonmoe8/mv_shape_bench`（引擎自己的 `gf::mv`，随机 Q6_K / Q8_0 / BF16 / F32 权重，每个组合 3 预热 + 20 次计时）。权重按每 token 的 launch 次数加权（kda_proj×31、kda_out×31、dsa_proj×11、dsa_q×11、dsa_out×11、router_shexp×42、head×2，合计 6015 MB 的 dense GEMV）：

**结论 1：全局共用一个形状时，默认 (r=2, u=1, wpb=8, lds=auto) 已经基本最优。**
默认 29.73 ms/token，最好的 (2,1,4,-1) 是 29.43 ms（**+1.0%**，在噪声边缘）；r=1 全线慢 8%，r=4 慢 28%，u=4 慢 25-30%。这条方向可以关掉，不必再花整机时间去扫。

**结论 2：每个 stage 自己的最优形状差得很远。** 默认 → 该 stage 自己的最优：

| stage | 默认 | 自己最优 | 收益 | 每次 MB | 默认的 GB/s |
|---|---:|---|---:|---:|---:|
| head（4096→154880） | 1818 µs | (2,1,**4**,1) 1662 µs | **+9.4%** | 496 | 286 |
| kda_out（8192→4096） | 142.3 µs | (2,1,8,1) 138.9 µs | +2.5% | 26 | 193 |
| dsa_q（1536→16384） | 165.3 µs | (4,1,4,0) 156.6 µs | +5.5% | 26 | 165 |
| router_shexp（F32+Q6_K 三 job） | 121.3 µs | (2,1,4,0) 103.2 µs | **+17.5%** | 18 | 152 |
| dsa_proj（2048 行小 launch） | 109.0 µs | (1,2,4,0) 84.7 µs | **+28.8%** | 7.8 | 75 |
| kda_proj（3×8192 行） | 342.7 µs | (2,1,8,1) 342.0 µs | +0.2% | 81 | 249 |
| dsa_out（16384→4096） | 267.8 µs | (2,1,4,-1) 263.4 µs | +1.7% | 53 | 206 |

**若允许每个 stage 用自己的形状**（把 `g_mv_r/u/wpb/lds` 从全局原子量改成按 launch 传参，`MvJob` 加 4 个字段或按 stage 名查表），加权总时间 29.73 → 28.11 ms，**省 1.62 ms/token，约 3.1% 的整模型时间**。不改数学，只改 launch 参数。

**head 的 +9.4% 是这里面最值的一格**：head 是 ALU 受限（286 GB/s 对纯读 661 GB/s），wpb 从 8 降到 4 让每个 block 的 warp 数减半、驻留块数翻倍，正好对上它的瓶颈。两个 head 合计省 0.31 ms/token。它与 P3（head 行切多卡）可以叠加：先换 wpb=4 到 1662 µs，再拆两卡约 850-900 µs。

**仍未确认的一条**：+9.4% 只跑了一轮（每组合 36 ms 计时），严格说还要重复一次排除噪声。整模型上的实际收益必须 ABBA 验证，因为微基准是空闲卡上的孤立 launch。

### P3（第三）：把 head 的输出行切到多张卡（只测不实现）

**改什么**：`output.weight` 的 154880 行按 2-4 张卡切，每张卡只读自己那段（520.4 MB / N），各自在本段内做 argmax，再做一次 N 路的 4 B 级归约。草稿 head 同理。
**为什么不是 R44 的合并**：R44 是把两次 launch 塞进一次 `ncol=2`，延迟了草稿 argmax 导致重叠被杀；这里是**把一次 launch 拆到多张卡的多个 stream 上并发跑**，argmax 依赖链完全不动，只多一次 4 B 归约。
**为什么有空间**：head 存在的那个时刻（一轮末尾）其余 6-7 张卡是空的，而 head 是 ALU 受限（338 G值/s），两卡并行各读半份权重，墙钟约减半。
**验证方法**：先做单机探针（CUDA6 加 CUDA7 各读一半 520.4 MB 加 4 B 归约），量实际时间与归约成本；有数之后再走 lead 的 src/ 流程。
**预期收益**：2-4%（1.84 ms → 0.9-1.2 ms，两个 head 合计省 0.9-1.8 ms/token）。**不到 10%，是补充项。**
**风险**：中。要改 src/；跨卡归约引入一次 host 往返（约 10-20 µs）；tail 段有草稿块抢带宽。

### 备选（列出来但暂不排期）

- **换掉 head 的每值成本**：Q6_K 的 6-bit 解包是 head 的瓶颈（338 G值/s 对纯读 661 GB/s）。若把 output.weight 无损展开成 int8（6-bit 值精确可表示）加 dp4a 点积，字节加 33%（520→693 MB）但每值成本可能降一半以上，净收益约 2-3%，且要新增一种权重常驻格式。与 lead 正在做的 IQ3 展开是同一类思路，可以共用机制。
- **草稿词表再缩**：现在子词表覆盖 98741/154880（接受率 99.6%），若缩到 50% 覆盖，草稿 head 从 331 MB 降到约 260 MB，省 0.3 ms（0.6%），但要接受率略降，不划算。

---

## 6. 已知结论，不要重复验证

- `MAYA_GLM_HEAD_MERGE`（两个 head 合成 `ncol=2` 一次 launch）：微基准 1.435 倍但整模型 **-44.5%**，已由 R44 实测，不要重试。原因是草稿 argmax 依赖被推迟、head 与 tail 的重叠被杀。
- depth 2/3 投机（R47）：功能正确但慢 3.7%，默认关。
- `MAYA_GLM_SPEC_D2=1`（一轮两个 tail 位置）：慢（R47 记录），默认关。
- depth 1 是当前配置，接受率 99.6%（本机实测）。

---

## 7. 产物与复现

| 产物 | 位置 |
|---|---|
| 微基准源码 | `tools/experiments/nonmoe8/mv_shape_bench.cu` |
| 微基准构建脚本 | `tools/experiments/nonmoe8/build_bench.sh` |
| 本机基线日志（16:11） | `/tmp/exp8/base_auto32k_512.log` |
| 冻结的对照二进制 | `tools/experiments/nonmoe8/maya-r63`（= 16:05 的 `build-musa-q6-dense/maya`，md5 `6701a76341bb4b13c1ae60a27407301b`） |

单卡微基准跑法（不占整机）：

```bash
cd /root/autodl-tmp/project-maya
MUSA_VISIBLE_DEVICES=7 bash tools/experiments/nonmoe8/build_bench.sh
MUSA_VISIBLE_DEVICES=7 LD_LIBRARY_PATH=/usr/local/musa/lib:$LD_LIBRARY_PATH \
  tools/experiments/nonmoe8/mv_shape_bench 0 > /tmp/nonmoe8/mv_shape.csv
```

整模型 ledger（需要协调整机，8 卡）：

```bash
cd /root/autodl-tmp/project-maya
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MAYA_GLM_PROF=1 MAYA_GLM_R63_STAGE=1 \
  LD_LIBRARY_PATH=/usr/local/musa/lib:$LD_LIBRARY_PATH \
  ./tools/experiments/nonmoe8/maya-r63 --serve \
    --glm-pack /root/autodl-tmp/models/Maya-L/pack \
    --max-context 131072 --expert-cache auto --prefill auto --kv-streaming off \
    --layer-split auto --prompt-cache 0 < /tmp/nonmoe8/gen_32k_64.txt > /tmp/nonmoe8/ledger_auto.log 2>&1
# 读 "glm fast gemv ledger CUDA<n>" 行（每卡 MB/token、ms/token、GB/s）与其上的 % 表
```


---

## 8. 测量结果（2026-11-30 17:00 第一轮，8 卡）

### 8.1 每卡字节与实际耗时（`MAYA_GLM_R63_STAGE=1 MAYA_GLM_PROF=1`，auto 切分，32K ctx + 256 out）

wall = **61.60 ms/token**（16.23 tok/s；带两个 profiler，比无 profiler 的 52.57 慢，绝对值不可比，结构可比）。

| 卡 | 组 | MB/token | ms/token（ledger interval） | interval 内 GB/s |
|---|---|---:|---:|---:|
| CUDA0 | head | 1866.5 | 12.52 | 149.0 |
| CUDA1 | head | 1130.0 | 8.71 | 129.8 |
| CUDA2 | head | 1359.1 | 10.36 | 131.2 |
| CUDA3 | head | 1114.8 | 8.71 | 128.0 |
| CUDA4 | tail | 1130.0 | 8.60 | 131.3 |
| CUDA5 | tail | 1359.1 | 10.34 | 131.5 |
| CUDA6 | tail | 1114.8 | 8.67 | 128.6 |
| CUDA7 | tail | 2287.2 | 15.01 | 152.4 |
| **合计** | | **11361.5** | **82.92** | |

实测合计 11.36 GB，与 §1.1 按张量算的 11.9 GB 差 5%（多算了 attn_k_b / attn_v_b 的全量读）。**字节账闭合。**

### 8.2 重叠诊断（这是本轮最重要的结论）

- head 组 pass = 12.52+8.71+10.36+8.71 = **40.30 ms**
- tail 组 pass = 8.60+10.34+8.67+15.01 = **42.62 ms**
- 两组完全串行 = 82.92 ms；两组完全重叠 = max(40.30, 42.62) = **42.62 ms**；**实测 61.60 ms**
- 所以重叠只做到 21.3 ms，**每轮有 61.60 − 42.62 = 19.0 ms 是纯串行暴露的，占 token 的 31%**

每卡忙碌 8.6-15.0 ms 看着像空转 76-86%，但那是接力结构的必然（一组里同一时刻只有一张卡在跑）。**真问题是那 19 ms，它不是接力应有的。**

### 8.3 逐 stage（CUDA0，head 组第一张卡）

| stage | ms/token | MB | GB/s | 占该卡 stream |
|---|---:|---:|---:|---:|
| moe_gate_up（IQ3_S, type 21） | 3.455 | 322.8 | **93.4** | 27.6% |
| moe_down（Q5_K, type 13） | 2.008 | 220.2 | **109.7** | 16.0% |
| kda_proj_mv（Q6_K） | 2.381 | 511.2 | 214.7 | 19.0% |
| dense_gu_mv（Q6_K） | 1.160 | 247.7 | 213.6 | 9.3% |
| kda_out_mv（Q6_K） | 1.052 | 165.2 | 157.0 | 8.4% |
| dense_down_mv（Q6_K） | 0.733 | 123.9 | 169.1 | 5.8% |
| dsa_out_mv（Q6_K） | 0.606 | 110.1 | 181.6 | 4.8% |
| router_shexp_mv（Q6_K） | 0.592 | 80.6 | 136.1 | 4.7% |
| dsa_q_mv（Q6_K） | 0.337 | 66.5 | 197.5 | 2.7% |

两条结论：
1. **MoE 的每字节效率（93-110 GB/s）只有 attention（157-215）的一半**，而 MoE 在 CUDA0 上占 29% 的字节、43.6% 的时间。这条归 expand-lab，但它也解释了为什么「展开格式」收益不稳：整模型的 MoE 访问模式（每 token 碰 336 个专家）本来就更依赖 L2 复用，而 262B 格式把每专家从 7.2 MB 涨到 17.2 MB，L2（24 MB）能装的专家从 3 个掉到 1 个。
2. 非 MoE 的 attention stage 在 157-215 GB/s，而单卡微基准同内核能到 193-249（§5 P2）→ 每个 stage 还有 10-20%，合计就是 per-stage 形状的 +3.1%。

CUDA7（tail 组最后一张，固定开销都在这）额外有：`head_mv` 1.885 ms（496 MB，263 GB/s）、`mtp_head_mv` 1.239 ms（草稿头，约 316 MB，255 GB/s）、**`mtp_eh_proj` 0.803 ms 只为 27.5 MB（34 GB/s）**（R44 记过的草稿块入口等待，0.83 ms/轮即 1.3%）、`moe_route` 0.752 ms。

### 8.4 19 ms 的机制与下一步

主机侧的串行点都在 `decode_spec` 的同步上，且**都已有开关，不需要先加 mark**：

1. `spec_tail_front`（`glm_fast_path.cu:8395`）：`spec_bnd_due()` 为真时先 `cudaStreamSynchronize(F->cs)`，再 `fast_boundary()`（内部还有一次 `cudaStreamSynchronize`，`:6112`，以及 `while (processed < expected) cpu_relax()` 等设备把这个位置的路线全答完）。**`spec_bnd_due()` 默认 N=1 = 每个位置都做，而且对 tail 组的每个中间 part 各做一遍**（`:8420` 的循环），8 卡 tail 组 3 个中间 part → 每轮光这里 6 次全 stream 同步。
2. `spec_head`（`:7981`）里同样有两处 sync，只有 `MAYA_GLM_SPEC_PIPE=1` 加 `MAYA_GLM_SPEC_SCR_RING>=2` 才去掉。R49 测过这两个开关只买到 0.5 ms（时间随后以 `boundary` 12.64 ms/次的形式重新出现），所以**主因不是这两个 sync 本身，而是 `fast_boundary` 里那次「等设备跑完」**。

所以下一步是三个已有开关的同 prompt A/B，按预期收益排序：
- `MAYA_GLM_SPEC_BOUNDARY_N=8`（预期最大：7/8 的位置不再等设备，理论上限 12.64 ms/轮）
- 加上 `MAYA_GLM_SPEC_PIPE=1 MAYA_GLM_SPEC_SCR_RING=2`（R49 的 0.5 ms，可叠加）
- 若仍压不下去，才需要加 mark。要加的位置：`spec_tail_front` 的 `lap(0)`（sync 后）与 `lap(1)`（`fast_boundary` 后）、`spec_head` 两处 sync 前后、`take()` 的 `wait_event` 前后。

**这两个臂的第一轮尝试因显存污染作废**（见 `/tmp/nonmoe8/p1_summary.txt` 的 INVALID 段），结论仍待测。


---

## 9. 第二轮：三个调度旋钮的同 prompt A/B（2026-11-30 17:10，8 卡，全部无效）

同一二进制（md5 `6701a763`）、同 prompt（32K ctx + 256 out）、无 profiling、`--layer-split auto`、每臂一次：

| 臂 | decode_ms | tok/s | token 流 md5 |
|---|---:|---:|---|
| base（无 knob） | 13504.9 | 18.96 | `484a5bf24e09595081a79cb20eae0af4` |
| `MAYA_GLM_SPEC_BOUNDARY_N=8` | 13450.6 | 19.03 | 同上 |
| `MAYA_GLM_SPEC_SCR_RING=2` | 13502.4 | 18.96 | 同上 |
| `MAYA_GLM_SPEC_SCR_RING=2 MAYA_GLM_SPEC_PIPE=1` | 13515.9 | 18.94 | 同上 |

**四条全部落在 18.94-19.03（极差 0.5%），token 流四次逐位相同。** 两个结论：
1. 这三个旋钮**不改算术**（md5 相同，符合预期）。
2. 它们**也不在关键路径上**（±0.5% 是噪声）。所以 §8.2 那 19 ms 不是 stream 同步造成的，
   而在主机侧的串行等待：`take()` 等 tail 的 `ev_done`、草稿块入口与草稿 argmax 的 host 往返。

### 9.1 变量的真实语义（按代码，不按记忆）

- `MAYA_GLM_SPEC_BOUNDARY_N=<n>`（`:6099`，默认 1）：boundary（含 `:6112` 的 `cudaStreamSynchronize` 与
  `while (processed < expected)`）每 n 个位置做一次。
- `MAYA_GLM_SPEC_SCR_RING=<depth>`（`:1223`，**默认 1 = 关，是深度不是开关**）：层体的 scratch 每位置一个槽。
- `MAYA_GLM_SPEC_PIPE=1`（`:242`）：head 组不再在每个位置的入口等自己的 stream。**只在 RING≥2 时成立**
  （R49；单独开会让两个位置共用 scratch），所以测的是 RING=2 与 RING=2+PIPE=1 两臂。

### 9.2 一处纠正：`mtp_eh_proj` 的 0.803 ms 不是独立的 1.3%

- 该 kernel 本身 **136.5 µs / 201.7 GB/s**（R43 的单卡探针，同形状同内核）。
- ledger 的 ms 是「上一个 mark 到本 mark」，草稿块入口之前那段 host 间隙被算进这个区间。
- **那 0.67 ms 的差额就是 §8.2 的 19 ms 的一部分**，不能重复计算成另一项收益。
- 入口处没有「等整个 stream」的同步（`mtp_emb_pending` 那条 pinned + event 的路已经避开），
  剩下的只是 host 反量化 + 一次 16 KB H2D。

### 9.3 「非 MoE 还能挤多少」的最终答案

按实测（不是估算）：

| 方向 | 收益 | 状态 |
|---|---:|---|
| 全局换 `MAYA_GLM_MV_SHAPE` | +1.0% | 微基准实测，接近噪声，**放弃** |
| 每 stage 独立 GEMV 形状 | **+3.1%** | 单卡微基准实测，需改 `MvJob`（草案见 `per-stage-mv-shape.md`） |
| head 行切多卡 | 1.7-3.4% | 未测，需改 src/，属补充项 |
| 调度旋钮（boundary / ring / pipe） | 0% | **四臂实测，已排除** |
| 那 19 ms 主机侧串行 | 上限 +45%（消掉一半 +21%） | 待 `MAYA_GLM_SPEC_PROF=1` 一次运行定位（方案见 `19ms-instrumentation.md`） |
| 减字节（attention 权重/两个 head 的重复读） | 最多 2-4%（head 合并已在 R44 判死） | 无可观空间 |

**所以「MoE 之外挤出 10% 以上的 decode」的答案是：单靠现有 kernel 与调度旋钮拿不到（实测上限约 6-7%）。
唯一的 ≥10% 路径是那 19 ms 的主机侧串行，它的上限是 +45%，而且它的机制已经明确指向「tail 的 token 到
head 组下一位置之间的真依赖链」而不是可以关掉的同步。** 下一步是 `19ms-instrumentation.md` 的第 0 步。

## 10. 数据作废的原因和过程（留档，供以后看日志的人）

2026-11-30 16:56，我在第一条引擎（`base8k`）已经启动的情况下误判「没起来」，又启动了第二条重复引擎。
两条引擎同时抢显存与 pinned host 内存，导致 `base8k` 失败（`the CPU experts' host buffers did not allocate`）、
`bnd8_32k` 失败（`the recurrent-state backup did not allocate`），并且 `bnd8_32k` 的 `--layer-split auto`
在低显存下选了 `[0,9)/[9,21)/[21,27)…` 而不是常规的 `[0,8)/[8,13)/[13,19)…`，与基线不可比。
我随后 `kill -9` 了重复进程，它占的显存未立即回收；此时 lead 的 `exp_p22f55` 正在启动，
撞上这批占用后把专家池从 451 槽/层压到 288 和 60 槽/层（CUDA0 池前 "other" 占用 30.40 GB），
prefill 从 905 tok/s 掉到 9.5 tok/s，那条数据作废。

清理时我还犯了一个判断错误：看到 8 张卡有 12-23 GB 占用而无 `maya-r63` 进程，误判为幽灵显存，
对设备 0-3 发了 `mthreads-gmi -r 2`（一次一条、间隔 6 s）。事后确认那是 lead 正在启动的引擎，
四次 reset 都返回 rc=0 但显存读数未变、进程仍存活，因此实际未造成影响，但这个判断是错的：
**应先 `ps` 查全部引擎进程名（不只是自己的），再决定要不要 reset。**
kill 掉该引擎后 8 张卡立刻回 0 MiB，**说明本次并不需要任何 reset**。

两条作废的臂已在 `/tmp/nonmoe8/p1_summary.txt` 里标为 INVALID。有效数据是 16:51 那一轮（在显存污染之前）。

---

## 11. `MAYA_GLM_SPEC_PROF=1` 的相位拆解：19 ms 归因完成（2026-11-30 17:50，8 卡）

同一 prompt（32K + 256 out）、auto 切分、无 GPU profiler、`MAYA_GLM_SPEC_PROF=1`（只读 host 时钟）。
绝对时间：prof 臂 52.91 ms/token（18.90 tok/s），同条件无 profiler 臂 52.75-52.81（18.93-18.96）→ **profiling 只贵 0.3%**。

### 11.1 全局 6 相位（254 步，ms/step）

| 相位 | ms/step | 占 round |
|---|---:|---:|
| **wait tail token** | **45.36** | **85.7%** |
| enqueue tail | 5.03 | 9.5% |
| enqueue head | 2.67 | 5.0% |
| draft | **0.04** | 0.08% |
| redo | 0.01 | 0.02% |
| emit | 0.00 | 0% |
| 合计 | 53.11 | ≈ 实测 52.91 ✓ |

**草稿块被彻底排除**：`draft` 只有 0.04 ms/step（含 `fast_mtp` 与 `wait_event(ev_mtp)`），
不是此前最可疑的「草稿块入口 + argmax 的 host 往返」。

### 11.2 CUDA0（head 组第一张卡，258 次调用）

| 项 | ms/次 |
|---|---:|
| sync | 0.337 |
| boundary | 0.214 |
| embed | 0.017 |
| **enqueue layers** | **2.264** |
| **DEVICE token（实际干活）** | **16.23** |
| **gap before（等前一个位置）** | **36.15** |

16.23 + 36.15 = 52.38 ≈ 一个 round。**head 组的那张卡有 69% 的时间在空转，只用了 31% 的产能。**

### 11.3 归因结论

1. **round = 等 tail 组（42.6 ms 的 pass）+ 约 2.8 ms 额外等待 + 7.7 ms 主机入队工作。**
   两组 pass 相加 82.92 ms，实际重叠了 30.0 ms（head pass 的 74% 被藏住），**暴露 10.3 ms**。
2. **19 ms 的主体不是同步、不是草稿、不是 hop**：`draft` 0.04、`sync` 0.337、`boundary` 0.214（每卡每次），
   与之前三臂（boundary/ring/pipe 全平）一致。**暴露的是 `enqueue tail` 5.03 + `enqueue head` 2.67 = 7.7 ms
   的主机入队时间**，再加约 2.6 ms 未覆盖部分。
3. **head 组是唯一有余量的资源**（每卡 36 ms 空闲），而 **tail 组是限速的**（round 的 85.7% 在等它）。
   所以「把工作从 tail 组搬到 head 组」是唯一还能动大手术的方向；但**单纯挪层**受接力约束限制，
   上限只有把两组字节配平（5680 / 5680），wall 52.9 → 51.7 ms，**约 +2.3%**。
4. `CUDA0 enqueue layers 2.264 ms/次` 偏大：主机为一张卡的 6 层入队要 2.26 ms（约 0.38 ms/层）。
   这是 7.7 ms 主机入队里的主要成分，**减少每层 launch 数（或让入队与设备并行）比减少字节约更值钱**。

### 11.4 由这次数据得出的唯一「大」方向

**把 NextN 草稿块从 tail 组最后一张卡搬到 head 组的空闲卡上**：
- 草稿块（eh_proj 27.5 + 一层 DSA 104.3 + 该层 MoE 129.2 + 草稿 head 316，合计约 592 MB）现在坐在
  **限速的 tail pass 里**，约 2.5-3 ms。
- 搬走后 tail pass 减少约 3 ms（round 的 5.7%），而 head 组每卡有 36 ms 余量，接得下。
- 代价：草稿要读 tail 在 q+1 的 hidden state（64 KB hop，实测 101 µs 量级 ×1 次），可接受。
- 另一台机器的 R82 对同类改动（把草稿器搬离最后一张卡）估 +6.5%。
- 这与「加卡」「层内并行」「三个调度旋钮」都不同：它**直接缩短限速的那一段**。
