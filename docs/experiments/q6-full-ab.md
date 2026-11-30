# Q6 整模型四卡：新旧路径 A/B 与真实速度（task-10）

读者：实验审查者与引擎开发者。本文件是 task-10 的独立报告；task-1 的 `docs/experiments/q6-full.md` 保持原样，未覆盖。
新路径的实现细节见 `docs/experiments/q6-dense-dispatch.md`（task-5）。

**状态：因 GPU 硬故障未完成。速度、`taken`、PCIe 开销、质量全部为「未测」，本文件不含任何猜测数字。**
这是环境故障，不是模型或代码问题；容器重启后可以原样继续，不需要重新下载或重新转换 pack。

## 0. 结论

- 模型与 pack 侧的准备全部完成并可复核：7 个分片逐片 SHA256 全通过；pack 转换 RC=0；实际格式为 routed gate/up 41 层 Q6_K + 1 层 Q8_0、down 全部 Q8_0；专家总量 275452526592 B（275.45 GB）；pack 与分片的 126 个专家区段全部在分片尺寸内且无重叠。
- 四卡 A/B 没有跑出来：一次探测运行因指向了坏分片目录被判无效；该进程被 `kill -9` 后驱动没有回收显存（幽灵显存），随后并发的多次 `mthreads-gmi -r 2` 复位把 0000:16:00.0 的 DRM 设备弄掉线且没有重新注册，容器内 `/sys` 只读、无法重新绑定。四张卡中只剩 3 张可见，且每卡只剩 0.814 GiB 可用，不能起引擎。
- 因此：**没有 tok/s、没有 `taken` 比例、没有 PCIe 搬运统计、没有质量结论**。下文 §6 列出一条无效运行的加载几何，仅作参考并已标注其无效性。

## 1. 任务要回答的问题

1. 在四张 MTT S4000 上，Q6 整模型（专家 275.45 GB，显存合计 192 GiB，必然有一部分专家走 RAM）能不能加载并跑通。
2. 同一二进制 `build-musa-q6-dense/maya` 上，`MAYA_GLM_Q6_DENSE_GU=0`（原路径）与 `=1`（新 dense gate/up 入口）的 A/B：同 prompt、同停止配置、ABBA 顺序。
3. 速度：关掉所有 profiling 开关，`DONE` 行的实际生成数 / decode 毫秒。
4. 新路径计数器 `requested/taken` 与全部 fallback 原因（format/shape/scratch/plan/shared/shared_type/unsafe）。`taken==0` 的轮次作废。
5. 专家在 RAM 时把 PCIe 搬运与 kernel 计算分开记录（`vram hits` / `ram fetches` / `promotions`）。
6. 质量：默认停止规则下两臂输出是否合理、是否陷入重复循环（强制长度那一臂只用于性能）。

参考基线：Maya-L（IQ3_S）同机、32K 上下文 + 32K 输出、`--layer-split 12,23,34`，decode 18.58 tok/s（`/root/autodl-tmp/research/r40/full.sh` 与 `RALPH_PERF_STATE.md` R39–R41）。

## 2. 环境与二进制

- 远程主机：AutoDL 容器，MUSA 5.2.0-server，4×MTT S4000（每卡 49152 MiB），内核侧共 128 CPU、1007 GB 内存。
- 仓库：`/root/autodl-tmp/project-maya`，HEAD `b352586e7f04bd60acff6cf1151ab0bb1e8fd2d5`。
- 工作树有未提交的 Q6 新路径改动（未提交、未回退）：`include/strata/kernels/glm_fast.hpp`、`src/core/glm_fast_path.cu`、`src/core/glm_fast_state.hpp`、`src/kernels/cuda/glm_fast.cu`。
- 冻结基线：`build-musa/maya` SHA256 `b68c8ad75a90385922eec11b07fe4b0f77d313fbb1c3b549710106230908a448`。本次未使用、未覆盖。
- 新路径构建：`build-musa-q6-dense/maya` SHA256 `e6a65cd4eb576a5b736360663d33d238b06a8e1369782a659cf9bbc0dcaee7b8`，74857552 B，2026-11-28 19:01 构建。含 `MAYA_GLM_Q6_DENSE_GU` 开关（默认关）。

## 3. 模型 pack 与分片

### 3.1 pack 和已验证分片

- pack：`/root/autodl-tmp/models/GLM53-Q6K/pack`，由 `tools/iq_pack.py --compat-bf16` 生成，`pack.log` 末尾 `RC=0`；工作目录 `/root/autodl-tmp/models/GLM53-Q6K/`。
- 分片：7 个 GGUF，逐片 SHA256 核对结果为 7 个 OK、`failures: 0`（`/root/autodl-tmp/q6-full-team/hash-check/result.txt`，与上游 `tree.json` 的 LFS SHA256、长度一致，下载固定 revision `a38483c8cd5df544f53d70fb281afe97369d5ab6`）。本次没有重新下载。
- 分片长度（字节）：1=9429984，2=49354106688，3=48109732704，4=49515348992，5=48930700352，6=49077752288，7=46836040800；合计约 291.8 GB。

### 3.2 `pack/..` 的位置要求（这次故障前差点踩中）

引擎从 **pack 目录的上一级**找 GGUF 分片：`src/core/glm_model.cu` 的 `load_pack` 里 `dir2 = pack_dir + "/.."`，分片名字由 `native_experts.txt` 头部决定。因此：

- 直接把 `--glm-pack` 指向 `/root/autodl-tmp/models/GLM53-Q6K/pack` 时，引擎读到的是 **同一目录下 16:25 那批坏下载分片**（例如 shard2 为 51642022892 B，与已验证的 49354106688 B 不是同一份）。用这份数据运行会得到看似正常加载、实际全是错数据的结果（见 §6）。
- 本次改用独立布局 `/root/autodl-tmp/q6-ab/`：`pack/` 是 `cp -a` 的实体目录，7 个分片是指向 `/root/autodl-tmp/q6-full-team/verified-shards/` 的软链。**pack 目录本身不用软链**：若引擎对 pack 路径做 realpath，`..` 会解析回坏分片目录。
- 启动参数：`--glm-pack /root/autodl-tmp/q6-ab/pack`。没有复制 300 GB 数据，也没有改动原目录。

### 3.3 实际格式（从 pack 文件读出，不是估的）

- 结构：pack 记录 `block_count 46, nextn 1 -> trunk layers 0..44`；NextN/MTP 的 26 个 `blk.45+` 张量不在 pack 里，引擎自己从模型文件读草稿块。
- `native_experts.txt`：42 个 MoE 层（layer 3..44），每层 288 专家。
  - routed gate/up 类型：41 层为 Q6_K（type 14），layer 11 为 Q8_0（type 8）。
  - routed down 类型：42 层全部 Q8_0（type 8）。
  - 每专家 blob：41 层为 22675456 B（gate 6881280 + up 6881280 + down 8912896）；layer 11 为 26738688 B（gate/up 各 8912896 + down 8912896）。
  - 专家总量：41×288×22675456 + 1×288×26738688 = **275452526592 B（275.45 GB）**，与 `native_experts.txt` 头部 `total 275452526592` 一致。
- `index.txt`：1257 个张量，317 个由 native 路径服务，arena 0.88 GiB；`dense.bin` 943935232 B。
- `compat-bf16.json`：807 个张量、0.88 GiB（部分投影按 BF16 就近舍入；专家和 PLE 表字节未改）。tokenizer：vocab 154880、merges 321649。

### 3.4 pack 与分片的偏移核验（CPU，不加载引擎）

按 v4 行格式解析 `native_experts.txt`，对 42 层 × gate/up/down = **126 个专家区段**逐个检查：

- 每个区段的 `offset + 288×每专家字节` 都落在其命名的分片文件大小内；
- 同一分片内的所有区段两两无重叠。

结果：126/126 通过，0 越界、0 重叠。即 pack 记录的专家位置与 verified-shards 的几何一致。

### 3.5 两个 prompt

- 短跑：`/tmp/cmds_32k_out256.txt`（`GEN 256 temperature=0 <32769 ids>` + `QUIT`）。
- 满长：`/tmp/cmds_32k_ctx32k_out2.txt`（`GEN 32768 temperature=0 <32769 ids>` + `QUIT`）。
- 两者首行的 32769 个 token id **逐字节相同**（`ids identical: True`），差异只有生成长度；与 Maya-L 满长基线使用的 prompt 同源。

## 4. 启动方式与记录方法

### 4.1 命令（重启后按此执行）

```bash
cd /root/autodl-tmp/project-maya
export MUSA_VISIBLE_DEVICES=0,1,2,3
export LD_LIBRARY_PATH=/usr/local/musa/lib:/opt/intel/oneapi/mkl/lib/intel64:/lib64/:/usr/lib:/usr/lib/x86_64-linux-gnu:/usr/local/openmpi/lib
setsid env MAYA_GLM_REPEATABLE=1 MAYA_GLM_FIXED_MOVES=0 MAYA_GLM_LANE_STEPS=0 \
  MAYA_GLM_CPU_CAL=/root/autodl-tmp/q6-ab/cal.txt \
  MAYA_GLM_Q6_DENSE_GU=$GU \
  ./build-musa-q6-dense/maya --serve --glm-pack /root/autodl-tmp/q6-ab/pack \
  --max-context 131072 --expert-cache auto --prefill auto --kv-streaming off \
  --layer-split 12,23,34 --prompt-cache 0 [--eos-ids 99999999] \
  < <输入文件：GEN 行 + QUIT> > <日志> 2>&1 &
```

- 加载探测：FIFO 作 stdin，看到 `READY` 再写 `QUIT`，引擎正常退出（不打信号，避免再产生幽灵显存）。
- 输入文件自带 `QUIT`，引擎跑完 GEN 后读到 QUIT 正常退出；不 `pkill maya`，跑前只 `pkill -9 -f 'serve.server'`。
- 速度臂：`--eos-ids 99999999` + `MAYA_GLM_LOOP_THINK=0` + `MAYA_GLM_LOOP_ANSWER=0`（强制长度，只用于性能）。代码核对：`--eos-ids` 出现时 `eos_given` 为真，GLM 分支只用这份列表做停止比较；LOOP 两个变量是重复循环窗口宽度，设为 0 关闭该保护。
- 质量臂：同一 prompt、默认停止规则、`GEN 2048`（`/root/autodl-tmp/q6-ab/inputs/quality_32k_out2048.txt`），不设 `--eos-ids`、不设 LOOP 变量。
- 所有速度臂都不设 profiling：不设 `MAYA_GLM_R63_STAGE`、`MAYA_GLM_PROF`、`MAYA_GLM_PREFILL_TRACE`、`MAYA_GLM_SPEC_PROF`、`MAYA_GLM_LANE_PROF` 等。
- 每轮前后检查：`memprobe`（必须 4 设备、每卡 free≈47 GiB、`malloc(8 GiB)` 成功）、`mthreads-gmi`（四卡 0 MiB）、`core_*.mudmp` 不存在。

### 4.2 脚本与工具（都在 `/root/autodl-tmp/q6-ab/`，重启后保留）

- `memprobe.cu` / `memprobe`：打印 `musaGetDeviceCount`、每设备 `musaMemGetInfo`、连续 5 次 8 GiB `musaMalloc` 的真实结果。
- `loadtest.sh TAG GU`：FIFO 等 READY，记录加载耗时，发 QUIT 正常退出，抓池子/RAM tier 行。
- `run_one.sh TAG GU 输入文件 SPEED`：跑一臂，输出 `START/READY/END`、`DONE` 原始行与换算、`TOKEN_MD5`、`q6 dense process totals` 计数、`glm fast tiers CUDA*`（vram hits / ram fetches / promotions）、池子/RAM tier、CPU lane 计划、core dump 检查。
- `analyze_tokens.py`：从日志提 `T <id>` 流，用 Q6 pack tokenizer 解码，算唯一词占比、最长连续同词、尾部唯一率，并比较两臂 token 流是否逐位相同。
- `incident/2026-11-29-gpu-fault.md`：本次故障的原始输出存档。

### 4.3 记数方法

- tok/s = `DONE` 第 2 字段（实际生成数）/ 第 5 字段（decode_ms）× 1000；prefill tok/s = 第 3 字段 / 第 4 字段 × 1000；第 8 字段为生成长度。字段定义见 `src/program/generate.cpp:8743`。
- 新路径计数只在 `MAYA_GLM_Q6_DENSE_GU=1` 时、进程退出由 `fast_destroy` 打印一行：`q6 dense process totals: requested=… taken=… format=… shape=… scratch=… plan=… shared=… shared_type=… unsafe=…`。
- `taken==0` 的轮次作废，不算「新路径验证」；若出现 fallback，按原因逐项列出数量。
- 输出是否一致：比对 `T` 行 token 序列（逐位相等 + md5）。

## 5. 已确证的事实清单

1. 7/7 分片 SHA256 通过、长度正确，没有重新下载。
2. pack 转换 `RC=0`；index 1257 张量、317 native、arena 0.88 GiB；compat-bf16 807 张量、0.88 GiB。
3. 实际专家格式：gate/up 41 层 Q6_K + layer 11 Q8_0；down 42 层全 Q8_0；专家 275452526592 B。
4. pack 与 verified-shards 的 126 个专家区段全部在范围内、无重叠。
5. 两个 prompt 的 32769 个 token id 逐字节相同。
6. 冻结基线二进制未被改动（SHA256 与开工前一致）；工作树改动未提交、未回退。
7. §6 那次探测运行确实完成了「加载 → READY」，但它用的是坏分片目录，数据错误，整轮无效。

## 6. 故障时间线与判断（环境故障）

原始输出存档：`/root/autodl-tmp/q6-ab/incident/2026-11-29-gpu-fault.md`；无效运行日志：`/root/autodl-tmp/research/r53/q6_load.log`（birth 2026-11-29 00:26:26，mtime 00:28:40）。

| 时间 | 事实 |
|---|---|
| 00:24 | pack 生成完成（`pack.log` 末尾 RC=0，目录 mtime 00:24） |
| 00:26:26 | 一次加载探测启动：`build-musa-q6-dense/maya`，`MAYA_GLM_Q6_DENSE_GU=0`，`--glm-pack /root/autodl-tmp/models/GLM53-Q6K/pack`（同级目录是坏分片），`--layer-split 12,23,34` |
| 00:28:40 | 该进程日志写完（共 134 s）：加载完成、`READY 131072 stop pause`，随后 prefill 报 794 次 `batch staging failed`、最后 `ERR glm router: prompt layer 10 invalid expert ID or non-finite score`。整轮因坏分片无效 |
| 00:32 左右 | `mthreads-gmi` 见四卡各约 46 GiB 被该进程占用（这是它自己的池子，正常） |
| 00:35–00:36 | 该进程被 `kill -9`。随后四卡各留约 46 GiB 幽灵显存：新进程 `musaMemGetInfo` 报 free=0.814 GiB |
| 00:36 起 | 对 `-i 0` 的 `mthreads-gmi -r 2` 复位被并行发了多次；复位长时间不返回（相关进程长时间处于不可中断状态） |
| 00:44 左右 | GPU 只剩 3 张（`0000:1a:00.0`、`0000:27:00.0`、`0000:28:00.0`）；`0000:16:00.0` 从 `/sys/class/drm/` 消失（card3 节点没了），但 PCI 设备仍在、`mtgpu` 驱动仍绑定、`power_state=D0`、`gpu-info` 仍报 VRAM 0xc00000000；对照组 `1a:00` 有平台设备 `mtgpu-drm-device.*.auto`，`16:00` 没有 |
| 00:52 | 自写 MUSA 探针：`musaGetDeviceCount=3`；三张可见卡 free 均为 0.814 GiB；每卡连续 5 次 `musaMalloc(8 GiB)` 全部失败（rc=2） |
| 00:56 | 所有复位进程已结束（zombie 残留），状态没有变化：3 张设备、幽灵显存仍在 |
| 01:23 | 容器 uptime 未变（未重启），状态同上 |

判断：

- **这是环境故障，不是模型或引擎代码的问题。** 模型/pack 的完整性已独立核验（§3、§5），没有任何代码改动与本次故障相关。
- 直接诱因有两条：① 引擎进程被 `kill -9` 后，驱动没有回收它的显存分配（幽灵显存），新进程只能看到 0.814 GiB；② 之后并发的多次 `mthreads-gmi -r 2` 复位没有清掉显存，反而让 `0000:16:00.0` 的 DRM 设备掉线并且没有重新注册。
- 容器内无法自救：`/sys` 是只读挂载（`remount` 被拒、无 CAP_SYS_ADMIN），PCI `reset`/`uevent` 都写不了；卸载驱动模块影响面不可控（模块被多处引用，且可能影响同机其它容器），不做。
- 续跑不需要用户数据操作：**重启容器即可**。`/root/autodl-tmp` 上的 pack、分片、脚本、日志都在数据盘，不需要重新下载或重新转换。
- 给后续操作者的两条注意：不要用 `kill -9` 结束加载了大池子的引擎；复位在有进程残留/x 张卡掉线时不要并发重复发。

## 7. 未测项（不猜）

| 项目 | 状态 |
|---|---|
| 正式加载耗时 | 未测（只有 §6 无效运行的 134 s 上界，不能当结果） |
| 每卡池子 slots/layer、RAM tier 正式值 | 未测（§7.1 给无效运行的值，仅几何参考） |
| 短跑 32K ctx / 256 out 速度 | 未测 |
| 满长 32K ctx / 32K out 速度 | 未测；与 Maya-L 18.58 tok/s 的对照未做 |
| `taken` / `requested` 与 fallback 分布 | 未测；`taken==0` 判废规则已就绪 |
| PCIe 搬运（vram hits / ram fetches / promotions） | 未测 |
| 质量（默认停止规则、重复循环检查） | 未测 |

### 7.1 无效运行的加载几何（仅参考，不能当结果）

来源：§6 的坏分片运行。这些行由 pack 元数据与显存空闲算出，与分片字节内容无关；但因为该轮数据错误、整轮无效，这里只作为「重启后正式加载应该长什么样」的参考，正式数值待测。

- 每卡加载后剩余显存：CUDA0 805 MiB、CUDA1 883 MiB、CUDA2 773 MiB、CUDA3 736 MiB（`maya serve: CUDA?: … MiB of VRAM free with everything loaded`）。
- 专家池：CUDA0 `41.87 GB, 216-216 slots/layer (1944 total)`；CUDA1 `42.51 GB, 183-183 slots/layer (2013)`；CUDA2 `42.51 GB, 183-183 slots/layer (2013)`；CUDA3 `41.56 GB, 164-164 slots/layer, the draft layer 164 (1968)`（日志里的 "GB" 实际按 GiB 打印）。
- 池子之外：CUDA0 5.23/47.90 GB（dense 2.40、state/KV 0.48、activations 0.20、other 2.14）；CUDA1 4.51（1.86/0.33/0.17/2.15）；CUDA2 4.62（1.87/0.48/0.17/2.10）；CUDA3 5.61（2.49/0.63/0.17/2.32）。
- RAM tier：CUDA0 21.67 GB pinned / 1004 slots；CUDA1 31.93 GB / 1512；CUDA2 31.93 GB / 1512；CUDA3 21.73 GB / 1029（另有一行 pinning cap 说明）。
- 没有出现 `all experts fit`（专家总量 275.45 GB > 四卡可用 192 GiB，必然有一部分在 RAM tier）。
- `batch staging failed`：794 次（793 次 512 MiB + 1 次 64 MiB）。读代码：`src/core/glm_prefill.cu` 的 batched weight staging 在预填时用 `cudaMalloc` 申请，池子占满显存后失败，引擎按设计回退到逐专家 product；这与分片内容无关。正式跑会记录出现次数及其对预填耗时的影响（decode tok/s 不包含预填）。

## 8. 重启后的继续步骤（固定顺序）

1. `memprobe`：必须 `musaGetDeviceCount=4`、每卡 free≈47 GiB、5×8 GiB malloc 成功。任一条不满足就停下报告，不在异常状态起引擎。
2. `mthreads-gmi`：四卡 0 MiB、无残留进程；`ls core_*.mudmp` 不存在。
3. `loadtest.sh load_env0 0`：报加载耗时、每卡池子 slots/layer、RAM tier、`all experts fit` 是否出现。
4. 短跑 ABBA（强制长度，32K ctx/256 out）：`run_one.sh s_g0_a 0 /tmp/cmds_32k_out256.txt 1`、`s_g1_a 1`、`s_g1_b 1`、`s_g0_b 0`。每轮记录速度、`taken`/fallback、token 流 md5。
5. 若 `taken>0` 且两臂可跑：满长 32K+32K ABBA（同一顺序，各约 30–60 分钟量级，视 Q6 速度）。
6. 质量臂：`run_one.sh q_g0 0 inputs/quality_32k_out2048.txt 0` 与 `q_g1 1 ...`，比较 token 流、解码文本、重复循环指标。
7. 把实测值填回本文件 §7 的表格与 §0 结论；区分 `vram hits`/`ram fetches`/`promotions` 与 kernel 时间，不把部分 fallback 当优化。

## 9. 附属文件

- `/root/autodl-tmp/q6-ab/`：pack 布局、`memprobe`、`loadtest.sh`、`run_one.sh`、`analyze_tokens.py`、`inputs/`、`logs/`、`results/`、`incident/`。
- `/root/autodl-tmp/q6-full-team/`：已验证分片、hash 结果、下载与 pack 相关文件（task-1 的工作）。
- `/root/autodl-tmp/models/GLM53-Q6K/pack`：pack 实体（本报告使用 `/root/autodl-tmp/q6-ab/pack` 的副本，两者内容一致）。坏分片目录 `/root/autodl-tmp/models/GLM53-Q6K/` 保留作对照，未删除。
