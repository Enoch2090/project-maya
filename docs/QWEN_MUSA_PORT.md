# Qwen3.8-Flash-Next（原生引擎）在 MUSA 上的移植记录

目标：让 `maya` 引擎的原生架构（qwen4exp）在 4×MTT S4000 上跑通并达到 GLM 引擎的速度
（32K prefill ≥1650 tok/s，32K+32K 真实对话 decode ≥42 tok/s）。

## 模型与 pack

| 项目 | 数值 |
| --- | --- |
| 模型 | CYBER-FROST-3.8-PS（Qwen3.8-Flash-Next 微调），180B，512 专家，每 token 10 个 |
| 文件 | 单个 GGUF 112.5 GB，Q5_K 门/升 + IQ4_NL 下投影，MTP 内嵌（blk.48） |
| sha256 | `1c03787f…`，校验通过 |
| pack | `models/Qwen38/pack`（dense.bin 1.54 GB，1079 张量，302 原生服务）+ `models/Qwen38/drafter`（MTP，0.82 GB） |
| 显存需求 | 84 GB；四卡 13265 个专家槽按 profile 填满 |

建包命令（`MAYA_GGUF_PY` 必须指向 `gguf` 包的父目录）：

```
export MAYA_GGUF_PY=/usr/local/lib/python3.10/dist-packages
python3 tools/iq_pack.py --gguf <GGUF> --out models/Qwen38/pack --compat-bf16
python3 tools/mtp_from_gguf.py --gguf <GGUF> --out models/Qwen38/drafter
```

`mtp_from_gguf.py` 输出的是**独立的草稿器 pack**，指向主 pack 目录会覆盖主 pack 的 `dense.bin`。

## 已解决的三个阻塞

### 1. 窗口图实例化被拒（节点数上限）

MUSA 拒绝实例化超过约 550 个节点的窗口图，且不说明原因（`musaGraphInstantiateWithParams`
返回 `invalid argument`、`result=0`、`errNode=nil`）。实测用引擎自己的图：

| 层数 | 节点 | 结果 |
| --- | --- | --- |
| 11 | 546 | 通过 |
| 12 | 606 | 拒绝 |
| 12（从第 24 层起） | 594 | 拒绝 |

与具体层无关，是数量上限。解法：窗口按 ≤10 层分段捕获成多张图，`run()` 逐段启动。
段 i+1 在宿主服务完段 i 的最后一层并发布标志后启动——此时段 i 内已没有等宿主的内核。

### 2. `route` 内核在图里死锁

`native_router.cu` 的 `route<<<1, dim3(32, 8)>>>`：256 线程的 block，第 50 行
`if (threadIdx.y != 0) return;` 让 224 个线程提前退出，剩下 32 个做 `__syncthreads()`
和 `__shfl_xor_sync(0xffffffff, …)`。

CUDA 允许这样。MUSA 的物理 warp 是 128 线程：那个 block 占 2 个物理 warp，活着的 32 个
lane 与 96 个已退出的 lane 同处一个物理 warp，栅栏和全掩码 shuffle 等不到那 96 个 lane。
**直接 launch 时它恰好能完成，在图里启动则永久挂起**——窗口的第 0 层门铃因此永不敲响。

定位方法：对真实窗口图做前缀截断（保留前 N 个节点），前 21 个完成，加第 22 个
（`doorbell_publish`）即卡住；而 `doorbell_publish` 单独在图里正常。真正的元凶是排在它前面
的 `route`：截断到 21 个时 `route` 是最后一个节点，它的悬挂不计入流完成。

解法：MUSA 下 block 改为 `dim3(32, 1)`，每个 lane 都活着。算术不变。

### 3. commit 的嵌套捕获

`record_commit` 内部有一次 `cudaStreamBeginCapture`，而 `capture_commit` 在调它之前已经开过
捕获。嵌套捕获被 MUSA 拒绝（`the operation cannot be performed in the present state`），
且错误以 `err` 字符串残留的形式报成 `begin commit capture failed`。解法：`record_commit`
只负责录制，捕获由调用方管理。另外，同一条流连续捕获多张图后，下一次 `BeginCapture`
之前需要 `cudaStreamQuery` 一次。

### 顺带修掉的两个

- `native_router_top10` 之外，`qsa_select.cu` 的 `block_topk_reg_kernel`（1024 线程 + 33 个
  key 寄存器 + 32 KB 共享内存）所在的图也被拒绝实例化。`MAYA_TOPK_OLD=1` 让它改用
  `qsa_block_topk_ref` 后，48 层的 5 段图全部实例化通过。**当前依赖这个开关。**
- 词嵌入表：`NativeEmbed` 在 MUSA 下多放一份显存副本（`MAYA_EMBED_MAPPED=1` 可改回读映射内存）。

## 当前状态（2026-12-12）

| 指标 | 数值 | 对照 GLM |
| --- | --- | --- |
| 32K prefill | 未测（短提示 5 到 10 tok/s） | 1656 tok/s |
| decode | **3.1 tok/s** | 42.7 tok/s |
| 投机接受率 | 0% | 87.9% |
| 输出 | 恒为 token `1236`，与输入无关 | 正常 |

启动命令：

```
MAYA_TOPK_OLD=1 MUSA_VISIBLE_DEVICES=0,1,2,3 ./build-musa/maya --pack models/Qwen38/pack \
  --native <GGUF> --ple-gguf <GGUF> --mtp models/Qwen38/drafter --spec 2 --prefill 512 \
  --max-context 4096 --expert-profile data/expert-profile-qwen.bin --expert-cache auto \
  --tokens "785,676,330,9625,374" --max-new 16
```

### 两个未解决的结构性问题

**数值错误（内核级，与图和分段无关）。** 无图重放路径（`STRATA_MUSA_NO_VERIFY_GRAPH=1`）
同样输出 `1236`，所以错误在分段之前就存在。已排除：

- 第 0 层的嵌入、GR、GDN 各中间量量级正常（嵌入 0.019，GDN 输出 3.17）
- 路由权重和为 1.0，十个专家的 `parts` 全 2560 列最大 0.148
- 两个 combine 实现（`native_moe` 的 256 线程版与 `shared_expert` 的 128 线程版）单独
  在图里跑都与 CPU 参考一致（diff 5e-9），A/B 切换输出不变
- arena 布局无重叠
- 第 0 层之后残差 R 的量级为 3e6，逐层放大到 1e9

即：专家路径的全部输入都正常，combine 的输出却是 1e7，而 combine 内核本身正确。
定位它需要逐内核与 CPU 参考对照，不能靠在图内插入同步探针——那会改变捕获的时序，
本轮多次被这类探针误导。

**速度（结构性）。** decode 的 `wait for rings` 为 132 ms/round：原生引擎每层有两次
主机与 GPU 的握手（GPU 敲门铃 → 宿主发布专家结果 → GPU 等待），48 层 × 2 次 × MUSA 的
每次 launch 约 1.4 ms。GLM 引擎没有这种逐层握手，所以能到 42.7 tok/s。即便数值修好，
要接近 GLM 的速度需要把逐层握手改成批量（`MAYA_VERIFY_DEVICE_PLAN=1` 让 GPU 自己做专家
计划，但该路径的 `wait_flag_ge_or` 内核同样未在 MUSA 上验证）。

## 相关文件

- `src/core/verify.cpp`：分段捕获（`capture_one` / `capture` / `run` 的段启动）、`record_commit` 的捕获归属
- `src/kernels/cuda/native_router.cu`：`route_block()`，MUSA 下 32-lane block
- `src/core/native_head.cpp`：词嵌入的显存副本
- `include/strata/musa_compat/cuda_runtime.h`：图相关的名字映射（`cudaGraphInstantiateWithParams` 的
  `musaGraphInstantiateParams`、`cudaGraphDestroyNode`、`cudaPointerGetAttributes` 等）
- `src/kernels/cuda/elementwise.cu`：`copy_from_mapped` / `copy_i32_from_mapped` 在 MUSA 下走拷贝引擎，
  方向按指针类型判断
- `docs/EXP4_FUSED_GEMM.md`：GLM 引擎的融合 GEMM 研究（另一个方向）
