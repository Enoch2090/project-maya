# IQ3_S 三种无损布局 GPU 对比

2026-11-28，面向引擎开发者。task-6，未修改共享引擎、未提交git。物理GPU1已释放并通知lead与Q6队员。

## 结论及适用范围

同一独立探针、相同权重/激活/点积与归约下，真实Maya-L gate/up完整扫描：110B约0.776ms，166B约0.764ms，262B约0.322ms。262B在这个探针中约快2.41倍，166B仅约1.5%。这不是生产kernel或整模型收益，不能直接替代生产MoE速度。CPU转换和链路搬运均会抵消部分收益；缺少真实路由trace，缓存实际重用和容量损失收益未知。

## 来源、环境和复现

源码：[layout.mu](<../../tools/experiments/iq3_lossless/layout.mu>)；抽样：[prepare_gpu.py](<../../tools/experiments/iq3_lossless/prepare_gpu.py>)；逐布局CPU转换计时：[time_conversion.py](<../../tools/experiments/iq3_lossless/time_conversion.py>)。原始记录：[真实权重GPU](<../../tools/experiments/iq3_lossless/real-gpu.log>)、[随机块GPU](<../../tools/experiments/iq3_lossless/random-gpu.log>)、[转换](<../../tools/experiments/iq3_lossless/conversion.log>)、[抽样元数据](<../../tools/experiments/iq3_lossless/source.json>)、[二进制hash](<../../tools/experiments/iq3_lossless/binary.sha256>)。

MUSA 5.2.0、mcc 5.2.0，编译`mcc -O3 -std=c++17 layout.mu -o layout`。二进制SHA256：`4cfb951602430f04b98fb4571a5bcc4d43dc5e66480d891afe9113d81f77638c`。

运行使用`MUSA_VISIBLE_DEVICES=1`，程序`musaSetDevice(0)`。运行后用相同环境执行musaInfo确认逻辑0为MTT S4000、PCI bus 0x1a；mthreads-gmi物理1为0000:1a:00.0，48GiB卡。musaInfo报告L2为24MiB、硬件warpSize为128。源码以32线程为一行的逻辑分组，不据此推断生产占用率。mthreads-gmi确认GPU计算结束后无进程。

先运行合法随机110B块（有限FP16 d，共1024块），再运行真实抽样。GGUFReader读取Maya-L第一分片真实元数据，blk.3.ffn_gate_exps.weight、blk.3.ffn_up_exps.weight均为IQ3_S，shape=[4096,2048,288]，各取专家0..7。元数据数据偏移分别3538028960、4587735456，不由猜测偏移抽样。抽样hash分别为`028c5acf4cdfffdcee413401eeceffa6953eeb748d7b3c1f61c93aac953f6375`、`d34575c0c503f8038466e464a0bf56e9cf882cdf3e3a0612e89ab3a52d6452f3`。

```bash
cd tools/experiments/iq3_lossless
python3 prepare_gpu.py
/usr/local/musa/bin/mcc -O3 -std=c++17 layout.mu -o layout
MUSA_VISIBLE_DEVICES=1 ./layout random110.bin grid.bin
MUSA_VISIBLE_DEVICES=1 ./layout real110.bin grid.bin
python3 time_conversion.py
```

## 算术与正确性

三格式只改变读取/解码：110B查询真实码本，166B用预拼索引仍查询，262B读提前带符号网格。每组同样8个dp4a，随后乘原整数scale，按同样顺序乘原FP16 d与固定激活scale=1/256，最终同样归约。激活int8由`(i*73+19)%256-128`生成，三者完全相同，覆盖-128..127；不是重新量化权重Q8。

真实样本32768行、每行4096权重，涵盖8专家gate/up。三格式4194304个分组int32全部相同，最终32768个float逐位相同，且有限。随机样本8192组int32、64个float也全部相同。比较对象是独立原布局参考kernel，不是共享引擎调用。此前CPU穷举验证另见[CPU报告](<iq3-lossless-validation.md>)。

真实float输出再经共同host SwiGLU和q8_1样式量化，18432字节全部相同。该host后处理不包含在GPU计时，不是生产限幅/量化kernel等价性验证。随机小样本不满足完整gate/up几何，host量化输出0字节，不能把该项当有效验证。

## 每次完整驻留计算

A为110B，分别对B=166B和B=262B做5轮ABBA；每个位置预热3次，记录10次完整扫描，共每对每格式100个样本。下表是全部样本中位数与范围，不是单块/单行时间。

|成对测试|布局|完整计算ms中位数|最小..最大ms|样本|
|---|---|---:|---|---:|
|110/166|110|0.775931448|0.773325741..0.787268579|100|
|110/166|166|0.764399975|0.760868609..0.776022851|100|
|110/262|110|0.776068568|0.773965716..0.786811411|100|
|110/262|262|0.321702853|0.320502847..0.333325714|100|

没有主动冲刷L2，属于重复驻留扫描，不是强制冷缓存。所有真实布局载荷大于24MiB L2，但不能因此称每次读取全为DRAM。每次逻辑上每权重读一次；110/166还读码本、符号，scale/d可能重复加载。实际事务、DRAM读取次数、缓存命中与机器指令未测量。不能用读取字节差值直接命名为“解包耗时”。

## 转换、H2D及容量分开列出

|布局|有效载荷=设备申请字节|行跨度字节|CPU独立NumPy转换ms（5次中位数）|H2D单次ms|
|---|---:|---:|---:|---:|
|110|57,671,680|1760|无转换|6.603200|
|166|87,031,808|2656|456.124303|8.335497|
|262|137,363,456|4192|2853.693195|11.317898|

每行跨度16字节对齐，布局内超级块仍可能非4字节对齐。表为实际musaMalloc请求字节，无额外槽填充；设备分配器内部页粒度未测量。另有三个布局同时驻留、输出131072B、调试整数16777216B、激活4096B和码本2048B；调试整数只在校验kernel写入，不在计时kernel写入。显存峰值不是单一布局容量。

NumPy记录含各自索引构造与输出分配，五次完整原始值在转换日志。探针C++一次同时生成166和262的耗时154.518441ms，不能当作每个布局独立转换时间；实现效率相差很大，故两类计时不能混用。H2D来自普通pageable host内存，单次event间包含同步拷贝行为，未使用pinned吞吐微测；不承诺传输带宽。没有测GPU展开成本。

## 计算复用次数的条件估算

只在这份完整gate/up扫描不变、缓存容量引入额外miss为0的假设下：

- 166每次省0.011531472ms；按当前NumPy独立转换加额外H2D，需约39705次扫描才抵消一次构建。
- 262每次省0.454365715ms；按NumPy独立转换加额外H2D，需约6292次扫描。
- 若改用已测C++同时构建程序，将154.518441ms全部归给262作为保守构建成本，再加额外H2D，约351次扫描；同样全部归给166则约13550次。这不是独立转换实测值，只是该实现的保守分摊情景。

因此262的现有两种CPU实现情景约351..6292次完整样本复用；不能当成生产缓存阈值区间。真实分专家时间未拆分，单专家大小/局部性不同，不能简单套用整体扫描均值。GPU构建可能改变次数，但尚未测试。真实trace、RAM压缩原本保存、展开容量挤掉的专家及额外miss均未知，现阶段不能断言选择性缓存净收益。

下一步优先取得真实分阶段路由trace，按每专家shape与重用距离重放容量预算，再决定是否实现GPU异步展开。生产接入前还须对生产MoE点积/限幅/q8输出直接A/B，不能凭独立探针2.41倍承诺生产收益。
