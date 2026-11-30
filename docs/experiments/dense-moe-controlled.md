# 同形状 dense / MoE gate-up 对照（开发实验）

读者：引擎开发者。2026-11-28；仅独立探针，未改引擎源码。GPU2测试得到lead明确许可，测试完成已释放并通知lead与q6-full-team。

## 来源与历史比较问题

历史原始来源：`/root/autodl-tmp/research/r52/r52_probe.cu`、`/root/autodl-tmp/research/r52/r52_all.log`。

- log第6行：Q6 MoE，4096输入、2048 FF、8专家、110.1 MB，2.115 ms，63.5 Gval/s，输出非零字节数为0。
- 第28行：dense Q6，4096输入、196428输出行、660.0 MB，2.380 ms，338.1 Gval/s。
- 第29行：dense Q6，32738输出行、110.0 MB，0.480 ms，279.2 Gval/s。
- dense调用`mv()`只做点积、写float；MoE调用`moe_gate_up()`还做带限幅SwiGLU及q8_1量化。dense与MoE并非同形状同算术。历史check仅统计非零字节，不能证明正确。
- 历史输入手填q8_1：d=2^-5、32个代码16，但s填1；按输入语义s应为16。新探针用公开`quantize_q8_1()`从float生成输入，不再依赖该手填输入。
- 历史338是Gval/s，不是GB/s。不能以338/63.5直接解释小矩阵、寄存器或占用率原因。

## 本次对照

最终可编译源码：[controlled.mu](../../tools/experiments/dense_moe_controlled/controlled.mu)。`prepare.py`是初版生成器，不用于重建最终ABBA源码。

两条路径共享同一块权重、同一份量化输入。每专家权重排列为gate 2048行、up 2048行；8专家，每行4096输入。Q6_K和IQ3_S分别比较，绝不以两种格式的随机字节代表相同实数权重。

- MoE：引擎公开`moe_gate_up()`，设备plan_ptr指向8个专家，limit=10，无共享专家。
- dense：8个`MvJob`，每个4096输出行（gate+up），一次`mv(jobs,8)`，然后每专家一次`swiglu_q8()`；输出仍是每专家2048值、q8_1排列。
- 默认alpha=1，ncol=1，不启用approx。SwiGLU为gate只截上界、up两侧截断，与源码4057–4063一致。
- 输入为`sin(i*0.127)*0.03+cos(i*0.019)*0.01`，先用引擎量化；权重沿用R52常量码模式与合法half scale（不是实际模型分布）。此设计消除了原输入导致的全零输出，但权重重复较强、输出幅度小；不代表真实权重上的完整数值验证。
- 每格式两路径输出16384个非零解量化值，全部18432字节完全相同；最大绝对差0。每个计时组后重新跑两条路径并逐字节校验。这里逐字节校验的是q8_1整个输出（含half d、half s和int8代码），同时解量化比较h的最大绝对差为0；并非比较中间gate/up float或独立CPU权重解码。没有shared expert，没有route weights乘权（本任务仅gate/up，乘权属于下游moe_down），也未测试down输出。不是CPU独立参考，也未覆盖空plan、共享专家、分层搬运及真实分布。

## 实测

设备物理GPU2，MTT S4000，PCIe 00000000:27:00.0；`MUSA_VISIBLE_DEVICES=2`使进程内CUDA0指向物理2。测试前mthreads-gmi显示四卡均0MiB、无运行进程，ps亦未见引擎任务。

每格式同进程顺序A(MoE)、B(dense)、B、A，每组5次预热、30次event计时；之后点积单测、后处理单测。无L2驱逐；属于驻留权重热态比较。原始逐次样本：[abba.log](../../tools/experiments/dense_moe_controlled/abba.log)，汇总：[summary.txt](../../tools/experiments/dense_moe_controlled/summary.txt)。

|格式/组|中位ms|标准差ms|Gval/s|
|---|---:|---:|---:|
|Q6 A1|2.119749|0.001940|63.318|
|Q6 B1|0.543474|0.003420|246.962|
|Q6 B2|0.544594|0.005161|246.455|
|Q6 A2|2.116046|0.002344|63.429|
|IQ3 A1|0.620114|0.002826|216.440|
|IQ3 B1|0.823657|0.008577|162.953|
|IQ3 B2|0.823429|0.008785|162.999|
|IQ3 A2|0.620503|0.002599|216.305|

Q6 dense完整路径约快3.89倍，IQ3则MoE更快。总权重数134217728，Q6字节110100480，IQ3字节57671680；Gval/s仅为权重标量数/耗时，不代表指令吞吐。

Q6 dense点积单测0.479954ms，后处理单测0.139657ms；IQ3分别0.761280ms、0.137989ms。独立阶段耗时不能直接相减解释融合成本，阶段单测热态与连续完整路径不同。launch_errors=0。

## 编译与复现

工作目录`/root/autodl-tmp/project-maya`：

```sh
/usr/local/musa/bin/mcc --cuda-gpu-arch=mp_22 -O2 -std=c++17 -DSTRATA_USE_MUSA \
  -Iinclude/strata/musa_compat -Iinclude \
  tools/experiments/dense_moe_controlled/controlled.mu build-musa/libstrata_kernels.a \
  -L/usr/local/musa/lib -lmusart -o tools/experiments/dense_moe_controlled/controlled
MUSA_VISIBLE_DEVICES=2 LD_LIBRARY_PATH=/usr/local/musa/lib:$LD_LIBRARY_PATH \
  tools/experiments/dense_moe_controlled/controlled
```

默认mp_31编译曾因兼容头`__ldcg`重定义失败；指定实际mp_22后成功，不据此推断硬件功能限制。

SHA256：最终二进制`1009470fe962f38adb2dbe7e7e2ebae8b8161aa9080fecec499aef89d3036469`；链接库`960466fd25d2ccc3d8ff6ec20ae87691b1b4d7cbad2af339fa7e72735631d7b2`。

## 能测与尚未证明

当前测得驻留权重端到端gate/up+SwiGLU+量化，以及dense点积和后处理。点积包含权重读取、解码、乘加，尚未单独拆解解码与计算。可后续加入同形状预解码权重参考、只解码写回、纯读取校验和、RAM到VRAM复制；每项要记录新增输出写流量，不能把差值直接称纯解码成本。

未测RAM/PCIe搬运、真实路由、整模型质量、真实专家权重、占用率、实际机器指令数。未证明硬件不支持某计算单元。Q6权重更大，当前结果不证明Q6整模型端到端更快。

## 最小默认关闭的Q6集成建议（未实施）

1. 增加仅开发使用、默认关闭的Q6 gate/up dense开关，仅type14且4096/2048、k<=8时启用；IQ3不改变。
2. 不把设备plan_ptr拿到CPU逐专家同步：当前mv的MvJob含host已知w指针，而运行时plan在设备，miss/promote可能改变它。应增加独立设备plan间接寻址dense kernel入口，或仅在明确host已知且稳定驻留plan的实验模式使用现有mv。必须保留null plan与skip检查，空专家输出清零。
3. 每专家中间float为gate/up连续4096值，8专家需128KiB临时空间；后处理仍用引擎swiglu_q8，写现有hq专家顺序、每专家64个36字节块。moe_down接口、plan_w与路由不变。
4. 若共享专家sh_down/sh_out存在，原MoE路径还承担额外shared down；新分支必须单独调用等价dense down并保持相同stream依赖，或初版遇共享融合参数非空直接走原路径，不能静默跳过。
5. 先加真实权重数值测试，覆盖负gate、上下限、不同输入幅度、null plan、skip及共享专家。先单卡独立专家，再四卡整模型测试。对比完整token速度、RAM流量及质量，而不只比较当前热态gate/up数字。
