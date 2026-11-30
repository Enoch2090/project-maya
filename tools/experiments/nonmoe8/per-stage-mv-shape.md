# 每个 stage 用自己的 GEMV 形状：补丁草案

读者：lead（决定要不要走 src/ 流程）。2026-11-30，nonmoe-lab。
来源：`tools/experiments/nonmoe8/mv_shape_bench`（单卡 S4000、引擎自己的 `gf::mv`、7 个真实 job 组合 × 54 个形状、每组合 3 预热 + 20 次计时）。数据见 `docs/experiments/nonmoe8-analysis.md` §5 的 P2 实测结果。

## 0. 一句话

`g_mv_r / g_mv_u / g_mv_wpb / g_mv_lds` 是**全进程共享**的四个原子量，一个形状要同时服务 4096 行到 154880 行的 launch，所以默认形状只能是折中（实测已经接近全局最优，+1.0%）。**但每个 stage 自己的最优形状差得很远**；按 stage 分别传形状，加权总时间 29.73 → 28.11 ms/token，**省 1.62 ms/token，约 3.1% 的整模型时间**。

| stage | 默认 | 该 stage 的最优 | 收益 | 每次 MB | 每 token 次数 | 每 token 省 |
|---|---:|---|---:|---:|---:|---:|
| head（4096→154880，两个 head 同形） | (2,1,8,auto) | (2,1,**4**,1) | +9.4% | 496 | 2 | 0.31 ms |
| router_shexp（F32 4.7 + Q6_K 6.88×2） | (2,1,8,auto) | (2,1,**4**,0) | **+17.5%** | 18 | 42 | **0.89 ms** |
| dsa_proj（2048 行，全场最小 launch） | (2,1,8,auto) | (**1,2**,4,0) | **+28.8%** | 7.8 | 11 | 0.27 ms |
| dsa_q（1536→16384 + 1536→4096） | (2,1,8,auto) | (**4**,1,4,0) | +5.5% | 26 | 11 | 0.10 ms |
| dsa_out（16384→4096） | (2,1,8,auto) | (2,1,4,-1) | +1.7% | 53 | 11 | 0.05 ms |
| kda_out（8192→4096） | (2,1,8,auto) | (2,1,8,1) | +2.5% | 26 | 31 | 0.04 ms |
| kda_proj（3×8192 行 + 3 小 job） | (2,1,8,auto) | (2,1,8,1) | +0.2% | 81 | 31 | 0.01 ms |
| **合计** | | | | | | **1.67 ms** |

（`lds`：-1 = 自动，0 = 关，1 = 开。除 head 与 dsa_proj 外差别都在 ±2% 内，所以**真正值得单独给的只有 3 个：head 的 wpb=4、router_shexp 的 wpb=4 且 lds 关、dsa_proj 的 (1,2,4,0)**。）

## 1. 为什么这几个 shape 有效

- **head：wpb 8 改 4**。head 是 ALU 受限而不是带宽受限（实测 286 GB/s，同卡纯读 661 GB/s；每值成本 338 G值/s）。wpb 减半让每个 block 的 warp 数从 8 降到 4、驻留 block 数翻倍，正好补上它的占用率。这是整份数据里最大的一格。
- **router_shexp：wpb 4 且 lds 关**。这个 stage 是三个 job 拼一次 launch（F32 4096→288 的 router 加两个 Q6_K 4096→2048 的 shared gate/up），合计 18 MB、8192 行；行数不多，8 warp/block 撑不住，4 warp/block 的驻留块数更多。lds 关是因为它的 K=4096，正是引擎注释里「K ≤ 4096 时自动开 LDS」的边界，实测在这里关掉更好。
- **dsa_proj：r=1、u=2**。这是全场最小的 launch（7.8 MB、2048 行、128 block），完全被延迟支配（空 kernel 地板 3.5-4 µs，128 block 空 kernel 4.4 µs，而它要 109 µs）。r=1 加 u=2 在这个尺寸上比默认的 r=2,u=1 更会填 pipe。
- 其余 stage 的差别在噪声边缘，不值得为它们增加代码路径。

## 2. 建议的改法（最小侵入）

现在形状只有一个入口：`src/kernels/cuda/glm_fast.cu:6297` 的 `mv_config(r, u, wpb, lds)`（给基准用的），引擎自己走 `mv_rdna()` 里读四个全局原子量（同文件 6247 起）。三种改法，按侵入从小到大：

**方案 A（推荐，只碰一个结构体和两处判断）**

1. `include/strata/kernels/glm_fast.hpp` 的 `MvJob`（第 30 行起）加四个 `int8_t` 字段，默认 0 表示跟随全局：
   ```cpp
   int8_t sh_r = 0, sh_u = 0, sh_wpb = 0, sh_lds = 0;   // 0: the process-wide shape
   ```
2. `mv_rdna()`（`glm_fast.cu:6226` 起）在算出 `r/u/wpb/lds` 之后加一次覆盖：
   ```cpp
   const MvJob& h = b.j[0];            // one mv() call is one stage: its first job carries the shape
   if (h.sh_r) r = h.sh_r;
   if (h.sh_u) u = h.sh_u;
   if (h.sh_wpb) wpb = h.sh_wpb == 4 ? 4 : 8;
   if (h.sh_lds) lds_mode = h.sh_lds - 1;   // 1: auto, 2: off, 3: on
   ```
3. 三个 call site 填字段（其余全部不动）：
   - head：`glm_fast_path.cu:7201` 的主干 head 与 `:7367` 的草稿 head，`o.sh_wpb = 4; sh_lds = 1;`
   - router_shexp：`fast_moe` 里 router 那个 job，`sh_wpb = 4; sh_lds = 2;`
   - dsa_proj：`glm_dsa_mixer.hpp` 第 1 步的四个 job，第一个设 `sh_r = 1; sh_u = 2; sh_wpb = 4; sh_lds = 2;`
4. 一个环境变量 `MAYA_GLM_MV_SHAPE_STAGE=0` 关掉全部覆盖，作为 A/B 对照。

**方案 B（不改结构体）**：加 `bool mv_with_shape(const MvJob*, int n, int r, int u, int wpb, int lds, cudaStream_t)`，launch 前设四个值、launch 后恢复。缺点是多一次全局原子量写与恢复，且不是线程安全的（引擎都从同一线程按设备顺序调用，实际可用，但不如 A 干净）。

**方案 C（最省事）**：只给 head 一个特例（wpb=4），在 `mv_rdna()` 里按 `n_out == 154880` 判断。收益 0.31 ms（0.6%），但代码里多一个魔数，不推荐。

## 3. 验证方法

1. 微基准已做（`tools/experiments/nonmoe8/mv_shape_bench`，数据在 `/tmp/nonmoe8/mv_shape.csv`）。
2. **重复一次排除噪声**：head 的 +9.4% 只跑了一轮。用 `--reps 50 --cases head` 跑三次，确认 1662 对 1818 µs 稳定（单次约 10 秒，1 张卡）。
3. **整模型 ABBA**：同一二进制，`MAYA_GLM_MV_SHAPE_STAGE=0/1` 交替，8 卡、`--layer-split auto`、8K ctx + 256 out（约 1.5 分钟一臂）。看 `DONE` 的 `gen/decode_ms`。
4. **数值**：形状只改 launch 参数，归约顺序在多数组合下不变，但 r 改变了每 wave 的行数、u 改变在飞 super-block 数，**必须确认 token 流逐位相同**（`grep '^T ' | md5sum`），不同就只保留不改变结果的组合。

## 4. 风险

- 低：只改 launch 形状，不改数学、不改内存布局、不改 dispatch 的分支条件。
- 唯一的真实风险是数值：见上，用 token 流 md5 卡住。
- 微基准是**空闲卡上的孤立 launch**，整模型里 launch 之间有依赖与其它卡的等待，所以 3.1% 是上界，实际可能 1.5-2.5%。ABBA 之前不要写进结论。
