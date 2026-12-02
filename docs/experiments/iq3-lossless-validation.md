# IQ3_S 无损展开 CPU 验证

读者：引擎开发者与GPU探针实现者。2026-11-28。

## 已完成

独立工具：[validate.py](<../../tools/experiments/iq3_lossless/validate.py>)。没有修改引擎、运行GPU或提交git。

按task-4要求先读回[前一份报告](<lossless-repack-cache-plan.md>)：主体完整保存；此前超时的补充码本集合和去掉expert_stride不精确行号的命令未生效。本次不修改旧报告，其expert_stride行号不应作为精确定位。

工具直接读取真实512项码本，原始结构为：d[2]、qs[64]、qh[8]、signs[32]、scales[4]。索引按qs低8位与qh对应位合并；四维码字按little-endian逐字节拆开，每四权重使用四个独立符号位。

两种输出有效载荷：

|格式|字节布局|每256权重|
|---|---|---:|
|merged166|原d2 + 64个little-endian uint16索引128 + 原signs32 + 原scales4|166B|
|signed262|原d2 + 256个有符号int8网格值256 + 原scales4|262B|

signed262不是重新量化Q8：没有新scale、舍入或截断。原d和scale逐字节保留；只提前完成码本查询和符号应用。局部scale仍在32值整数点积之后乘，不能折进int8或FP16 d。

## 可复现命令

在远程仓库根执行（正常Python，不使用`-O`，测试依赖assert）：

```bash
python3 tools/experiments/iq3_lossless/validate.py \
  --codebook /root/autodl-tmp/llama.cpp/ggml/src/ggml-common.h
```

CPU测试已在本机和远程各执行一次，均PASS。远程实际码本源码SHA256：`0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c`。实际幅值集合`{1,3,5,7,9,11,13,15}`。

|测试|结果|
|---|---|
|512索引 × 16种四维符号组合|8192完整块，PASS|
|上述每块逐权重比较|2,097,152值，原始参考/166B/262B完全一致|
|索引第9位|穷举涵盖0..255与256..511；随机块补充混合qh位|
|原FP16 d位模式|65536种逐字节保留，包括正负零、非正规数、Inf、NaN|
|scale字节|0..255全部取值，覆盖每组低/高半字节0..15|
|随机完整110B块|1000块，随机种子20261128，混合索引、符号、scale与int8激活|
|边界完整块|全0/全255块，分别搭配全127/全-128激活，共4例|
|错误长度|0/109/111字节单块转换均拒绝|

原始参考函数按`dq_iq3_s`的ib/il/half/j顺序独立读取字段，转换路径按码字序号生成。逐权重比较有符号网格及乘局部scale后的精确整数系数，另比对八个分组int32点积。每组仍为8次四元素整数点积，随后乘`1+2*s`。最坏绝对值上界`32*15*128*31=1,904,640`，不超过int32。d逐位相同且整数系数相同，因此数学权重未改变；特殊d位模式不依赖NaN浮点相等判断。

未测试GPU机器指令、归约、浮点乘法顺序及整模型输出一致性。CPU整数验证不代表浮点求和顺序已被验证，也不是性能结果。

## 转换已有原始块

```bash
python3 tools/experiments/iq3_lossless/validate.py \
  --codebook /root/autodl-tmp/llama.cpp/ggml/src/ggml-common.h \
  --input /path/to/raw-iq3s-blocks.bin \
  --output /path/to/new-signed262.bin --format signed262
```

`--format merged166`生成另一候选。输入必须是连续原始IQ3_S块，不是GGUF/混合格式pack；长度必须为110的倍数。输出以独占新建方式创建，已有文件不覆盖，并打印输入/输出SHA256。输出是实验裸块，不带shape和类型头，必须由调用方保存shape/格式，不可让引擎当GGML type21读取。工具当前整文件读写，只适合抽样和独立探针，不用于整模型批量转换。

## 下一阶段 GPU 三格式最小探针

等Q6任务释放GPU，再实现独立探针，不接入共享引擎：

1. 相同n_in=4096、n_ff=2048、8专家，相同真实IQ3_S权重块和Q8激活，比较原110B、预拼索引166B、带符号262B。
2. 三者共享每32值整数点积、原scale乘法、原d和激活scale浮点乘法顺序与归约结构；先比较分组整数结果，再比较浮点输出。
3. 分开计时：格式构建、权重H2D、驻留设备计算；报告实际对齐容量和逻辑读取字节，DRAM字节只在有测量时报告。不要用混合GB/s推出指令瓶颈。
4. 转换一次是否划算须结合真实路由trace中的重用次数和距离、展开后容量减少产生的额外miss，不能从已有排名或VRAM命中率推出热度。
