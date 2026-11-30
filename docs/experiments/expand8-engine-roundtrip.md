# 运行时展开的整模型实测（R75 四轮到修正）

2026-11-30 下午，8×MTT S4000。引擎是 lead 的 `project-maya` 工作树，二进制 `build-expand/maya`。本文件记录"用真实 decode 速度验证展开收益"这一轮的每一次运行，包括失败的与作废的。

## 各轮二进制

| 时间 | md5 前 8 位 | 状态 |
|---|---|---|
| 16:05 | `6701a763` | 冻结基线 `build-musa-q6-dense/maya`（b352586 干净树） |
| 16:28 | — | 首版 R75：运行时展开，`need` 按整个 blob 算（多占 38% 显存） |
| 16:46 | — | 按本报告建议改成只展开 gate/up（`gu = 2*gu_bytes`，17.17 MB/专家） |
| 17:26 | `ab123e48` | 接上 `EXP=true` 模板分派（此前 `EXP` 从未传 true，展开路径是死代码） |

## 每一轮的结果

配方：32K 上下文（32769 个随机 token）+ 1024 输出，`--layer-split 6,12,18,24,30,36,41`，`MAYA_GLM_REPEATABLE=1 MAYA_GLM_LANE_STEPS=0 MAYA_GLM_FIXED_MOVES=0`，不开 `MAYA_GLM_PROF` / `MAYA_GLM_R63_STAGE`。展开列表是"每层前 k 个专家 id"的均匀子集（随机 token prompt 下路由接近均匀，所以覆盖约等于密度）。

| 轮次 | 配置 | 实际展开 | decode ms/tok | tok/s | 结论 |
|---|---|---|---:|---:|---|
| 控制组（16:52） | `build-expand` 16:46，无展开 | 0 | 52.46 | **19.06** | 基准，二进制未变慢（冻结基线同输入 19.05） |
| 25%（16:56） | `EXPAND=7500` | 216 到 432 专家/卡 | 53.39 | 18.73 | 噪声内，无收益 |
| 50%（16:57） | `EXPAND=14800` | 作废 | — | — | 幽灵显存，`expert pool 25710 MB did not allocate` |
| 50%（17:17） | `EXPAND=14800` | 864 专家/卡 = 50%，13.82 GB | 52.51 | 19.04 | **0.1%，无收益** |
| 55% + 缩池（17:21） | `POOL_GB=22` + `EXPAND=17000` | 948 专家/卡 = 55%，15.16 GB | 53.09 | 18.84 | 更慢：vram_hit 99.34%，cpu lane 2.24/tok，ram tier 113 槽 |
| 50%（17:27，17:26 二进制） | `EXPAND=14800` | 864 专家/卡 | **289.29** | **3.46** | EXP 接通后展开内核慢 5.5 倍 |

控制组与 25%/50% 三跑之间 vram_hit 都是 100%，ram fetch 0，cpu lane 0，所以"平"不是内存层的问题。

## 为什么前两轮是平的：`EXP` 模板参数从未传 true

`src/kernels/cuda/glm_fast.cu:5151` 的声明是

```cpp
template<int TG, int NW = GU_WARPS, bool LUT = false, bool GLOBAL = false, bool SPLIT = false,
         bool DIRECT = false, bool WIDE = false, int MINWAVES = 0, bool MULTI = false, bool STG = false,
         int KU = 1, bool EXP = false>
```

`EXP` 是第 12 个参数、默认 false。全部 7 个 `moe_gate_up_kernel<...>` 启动点最多只给到第 11 个参数（`glm_fast.cu:7776 / 7780 / 7784 / 7906 / 8081 / 8084 / 8089`）。于是 `if constexpr (EXP)` 包住的整段（读 `d.exp_ptr`、`rb = n_embd/256*262`、调 `rows_dot_exp21`）在所有实例化里都是死代码，编译器直接删掉。路由内核把 `exp_ptr` 填好了（`glm_fast.cu:4777`），显存里也真展开了（日志有 `IQ3_S expanded 864 experts, 13.82 GB`），但 GEMV 执行的机器码和展开前完全一样。

所以 25% 的 18.73 与 50% 的 19.04 都不是"展开无效"的证据，它们测的是同一份机器码。

## 接通 EXP 之后：展开内核慢 5.5 倍，以及根因

17:26 的二进制接了运行时分派（`d.exp_ptr != nullptr` 走 `EXP=true` 实例）。50% 密度结果：**289.29 ms/token，3.46 tok/s**，vram_hit 100%、cpu lane 0、展开数不变。即展开路径被执行了，但极慢。

引擎外复刻 `tools/experiments/expand8/replica.mu`：同一块 824 MB 的 262 布局数据（196608 行 × 4192 字节，16 块 × 262，真实 blk.3 gate/up 前 8 专家权重，按 288 专家池 tiled），单卡冷态（每次计时前冲 32 MiB L2），同一程序里只改取址写法：

| 变体 | 取址写法 | ms | GB/s |
|---|---|---:|---:|
| var0 | 循环内 `p = rows[r] + (size_t)(k/8)*262`（引擎现在这行） | 9.167 | 89.9 |
| var1 | 循环外 `base = w + (size_t)row*4192`，循环内 `p = base + (size_t)sb*262` | 9.156 | 90.0 |
| var7 | 同 var1 但去掉内层 `#pragma unroll` | 9.186 | 89.7 |
| var6 | 访问点一次算完：`p = w + ((size_t)row*16 + sb)*262` | **1.615** | **510.3** |
| var3 | var6 的另一份拷贝（探针原写法） | **1.601** | **514.7** |

**5.7 倍差异，唯一变量是"把每行基址指针提到循环外、循环内做 `base + 偏移`"还是"用内核入参基址加整数下标在访问点一次算完"。** 与 `#pragma unroll` 无关（var7 去掉仍慢），与激活加载形式无关（var6 用同样的 `xv[j]` 仍然 510），与数据、规模、L2 都无关。

同一现象在本次实验的探针里出现过一次：`expand8.mu` 的第一版把 `rs = row*4192`、`q = p + 2 + ib*32` 预计算成指针变量，测出 262B 比 110B 慢一倍；改回访问点一次算完后 262B 是 110B 的 2.21 到 2.69 倍。**这是本机 mcc/ptxas 在这个循环形态上的一个稳定代码生成陷阱。**

### 可行的修法

引擎的调用方是 `blob = expanded ? exp_blob : ptr`（一个专家的 blob），行地址始终是"同一个 blob + 整数行号 × 行字节"。因此把 `rows_dot_exp21` 的接口从指针数组 `rows[]` 换成 `blob` 加整数行号，循环内写成：

```cpp
const uint8_t* p = blob + (size_t) (row_idx * 16 + k / 8) * 262;   // row_idx*16 是该行的 16 个块
```

gate 行 `row_idx = r`，up 行 `row_idx = n_ff + r`。等价于 var6，实测 510 GB/s。

## 为什么接通 EXP 后输出全错（0/1022 接受率）

不是算术错，是**加载顺序错**：展开在专家数据读进槽位之前就跑了。

运行时日志的顺序（`/tmp/exp8/exp_f50b.log`）：
```
77:  glm fast: CUDA0 IQ3_S expanded 432 experts, 6.91 of 14.45 GB
80:  glm fast: CUDA0 warming the expert tiers 10% (1.1 of 11.2 GB)
93:  glm fast: CUDA0 tiers warm: 864 experts (11.2 GB) in 2 s
```
源码对应：`glm_fast_path.cu:4620-4665` 的 R75 展开块用 `F->lp[xl].slot_ptr(sl)` 当源，而槽位数据要到 `glm_fast_path.cu:4715` 起的 "stream them: 8 experts per batch" 循环才写进去，函数末尾才是 `tiers warm` 打印和 `return true`。所以 `iq3_expand` 把刚 cudaMalloc 的未初始化显存当 IQ3_S 解码，展开池里全是垃圾 → gate/up 算错 → draft 0/1022 全拒。

这个 bug 在 EXP 没接通时无害（那段数据没人读），接通的第一次运行才暴露。修法：把「扫描列表 + iq3_expand 写数据」整块移到 `tiers warm` 之后、`return true` 之前（`F->exp_pool` 的分配可以留在原处）。

接上后的 5.5 倍慢不是独立问题，是 0% 接受率的后果：`DONE` 里专家访问数从 352,416（346/token）涨到 523,776（512/token），每轮 1022 个 draft 全被拒。

## 接通 EXP 之后的密度曲线与「混合 kernel」代价

三个 bug 修好（EXP 接通、展开移到 warm 之后、地址形态换掉）之后，17:47 的二进制上跑出的密度曲线。全部 32K 上下文 + 1024 输出，vram_hit 100%、cpu lane 0、ram fetch 0，接受率都是 99.8%（正确性好了）：

| 密度 | decode ms/tok | 相对控制组 | 展开专家/卡 |
|---|---:|---:|---:|
| 控制组（EXP=false 实例） | 52.46 | 1.00× | 0 |
| **0.35%**（`EXPAND=100`） | **114.60** | **2.18×** | 6 |
| 25%（`EXPAND=7500`） | 131.26 | 2.50× | 432 |
| 50%（`EXPAND=14800`） | 148.62 | 2.83× | 864 |

**密度 0.35% 就已经慢 2.18 倍**，密度再往上只多 0.32 到 0.65 倍。即一旦分派到 `EXP=true` 实例，就有一个与展开数量无关的固定退化：两条解码路径都编进同一个 kernel，打包路径本来就寄存器吃紧，再加展开路径导致占用率下降。

受控实验 `tools/experiments/expand8/mix.mu`（同一个程序，N/2 行展开 + N/2 行打包，冷态）量化了这个代价：

| 方案 | ms | 有效 GB/s |
|---|---:|---:|
| 两次纯 launch（展开一次 + 打包一次） | **2.927** | 199.9 |
| 同一 kernel 运行时分支混合 | **4.875** | 120.0 |
| 只跑展开那半 | 0.841 | 490.2 |
| 只跑打包那半 | 2.155 | 80.3 |

`0.841 + 2.155 = 2.996 ≈ 2.927`，两次 launch 没有额外开销；混合版慢 1.67 倍。引擎里退化更大（2.18 倍）是因为它的打包路径比复刻重（符号表、codebook、KU 展开）。

结论：把展开专家和打包专家分成两次 launch（`EXP` 作为编译期常量），能拿回几乎全部性能。按 490 / 80 GB/s 重算，50% 密度下 gate/up 时间 = 0.5G + 0.5G×(2.38×80/490) = 0.694G：

- gate/up 占每 token 时间 30% → 解码 ×0.908 → **21.0 tok/s**
- 占 45% → ×0.862 → **22.1 tok/s**
- 25% 密度 → 20.0 到 20.8 tok/s
- 100% 密度（只能靠离线转换）→ 23 到 25 tok/s

## 新取址形态的逐位验证

`tools/experiments/expand8/verify_exp.mu`：用引擎 `iq3_expand_kernel` 的逻辑生成 262B，用 lead 新写的形态 `p = blob + (size_t)((row0 + r) * 16 + k / 8) * 262` 解包（q8_1 激活、`p+2+ib*32+j*4`、`p[258+ib/2]` 取 scale nibble、`p[0..1]` 取 fp16 d、gate `row0=0` / up `row0=n_ff=2048`），与出厂 110B 路径（grid 查表 + 符号位）逐位比较：

```
verify rows=32768 nonzero=32768 float_bit_mismatch=0
```

32768 行真实权重（blk.3 的 8 个专家 × gate/up，每行 4096 值）float 完全一致。加上同一形态 510 GB/s（见上一节），说明「布局、scale 索引、gate/up 偏移、新接口语义」全对，剩下的只有加载顺序和引擎侧调用。

## 两个最隐蔽的坑

### 1. 这种损失只在流水线重叠时出现，MAYA_GLM_PROF 会掩盖它

同一份二进制（18:44，md5 `4b87e9f9`）、同样只展开 1 个专家（0.06% 密度）：

| 测法 | 控制组 | 展开 1 个 | 变化 |
|---|---:|---:|---:|
| 正常跑 32K ctx + 1024 输出 | 113.53 ms/tok | 115.50 ms/tok | +1.7% |
| `MAYA_GLM_PROF=1` 跑 | 118.19 ms/tok | 120.26 ms/tok | +1.8% |
| 与「不展开的旧二进制」比（52.71） | 52.71 ms/tok | 115.50 ms/tok | **+119%** |

`MAYA_GLM_PROF` 在这个规模下自身慢 2.25 倍（不是常说的 8.6%），并且把 8 卡流水线的重叠串行化了。**用 PROF 判断展开有没有退化会得出"没问题"的错误结论。** 判断展开净效果必须用同一份二进制、同一条 GEN、无 PROF 的正常 decode 做 A/B，并把 md5 和结果放在一起。

### 2. 18:36 之后的构建让不展开的路径也慢了 2.16 倍

同一份 GEN、同一套参数、`EXPAND=0`（完全不展开）：

| 二进制 | 构建 | decode ms/tok | tok/s |
|---|---|---:|---:|
| md5 `747c3ec5` | 18:23 | **52.71** | 18.97 |
| md5 `4b87e9f9` | 18:44（两次 launch + 显式启动语句） | **113.53** | 8.81 |

**不展开也慢 2.16 倍**，所以 18:36 之后的重构把打包路径本身搞慢了，与展开无关；那个区间测到的 0.06% / 25% / 50% 密度数据都被这个退化污染，「2.2 倍固定退化」不能全记在展开头上。按 18:44 拆：控制 113.53 → 50% 展开 149.92（+36.4 ms），而 `moe_gate_up` 只占 GPU 时间 52%，说明展开半边在引擎里仍只有约 30 到 40 GB/s，比探针的 490 GB/s 慢 3 到 5 倍。**两件事要分开修：(a) 新构建对打包路径的 2.16 倍退化；(b) 展开内核在引擎里的实际带宽。**

## 缩池换密度是亏的

`MAYA_GLM_POOL_GB=22` 让 6 层卡的专家（20.16 GB）放不下：`vram_hit` 掉到 99.34%，`ram fetches 0.04/tok`、`promotions 0.04/tok`、`cpu lane 2.24/tok in 0.53 ms/tok`、ram tier 113 槽。decode 18.84 tok/s，比控制组慢 1.2%。**展开空间只能用 auto 池留下的每卡 17 到 24 GB 空闲，不要再缩池。**

## 容量结论（8 卡实测空闲）

`build-expand` 的 pool 行与 `maya serve: CUDAx: N MiB of VRAM free with everything loaded`：

| 项 | 数值 |
|---|---:|
| auto pool 合计 | 216.2 GB（每卡 16.35 到 25.11 GB） |
| pool 之后每卡空闲 | 17,291 到 23,822 MiB |
| 8 卡合计空闲 | 约 172 GB |

- 不缩池时安全密度约 50%（每卡展开上限 14,800 MB，最紧的 CUDA7 剩 2.5 GB）。
- 59% 需要每卡 17,000 MB，CUDA7 只剩 0.3 GB，会踩 4 卡那台 0.7 GB 的阈值（实测缩池方案更慢，见上）。
- 全量 100% 需要 207.7 GB 展开空间，与原池并存放不下；唯一路径是离线把 gate/up 转成 262B 存盘，加载时不放 110B 版本（约 265 GB，余量 92 GB）。

## 下一步

1. lead 按上面的接口改 `rows_dot_exp21` → 重编。
2. 用 `EXPAND=14800` 重测 50%：按复刻的 510 GB/s 预测 gate/up 时间 ×0.70，若 gate/up 占每 token 时间 30% 到 45%，则总时间 ×0.91 到 ×0.86，即 **20.9 到 21.6 tok/s**。
3. 若 50% 验证成立，再评估离线全量转换（23 到 25 tok/s）。
