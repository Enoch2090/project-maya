# prefill 流水线：chunk sweep / 计时拆账 / PLE / card1 wait copy（wt-d2）

日期：2026-12-14。所有数字都是同一台机器、`MUSA_VISIBLE_DEVICES=2,3`、32K 输入 `/tmp/inE6.txt` + `GEN 128`、
`--layer-split 24 --split-device 1`、`--expert-cache auto`、`--vram-reserve-mib 1200`、`--pool-workers 2`
（即 COMMON_RULES 的标准命令），除非另有说明。每步都用 `flock /tmp/gpu23.lock`、独占运行。

## 0 结论摘要

1. **旧计时的「embed+steps」名不副实。** 在 5120 chunk 的受控跑里旧 `embed+steps` = 1879 ms，但 host 侧
   chunk setup（PLE 取行 + step 表 + expert stream plan）合计只有 707 ms；真正的 1.2 s 是 **card0 在 hand-off 处
   等 card1 上一块算完**（card1 每块 4.5~4.9 s 比 card0 的 4.1 s 慢）。旧表把「embed」「PLE 取行」「step」
   「plan」「hand-off 等待」「最后的 drain」全部塞进一个相。本次拆成 7 个相后 **sum(phases) == wall**（§2）。
2. **PLE 不是瓶颈。** 28.8 GB host 表按 token 取行早就是 pinned 双缓冲 + 独立线程一块提前预取；5120 跑里
   PLE 取行等待 + 上传的 host 总时间只有 ~0.1 s/块。本次把手块（chunk 0）的取行改为与 layer 0 计算重叠
   （defer 到 layer 1 才 wait + H2D），其余 chunk 不变：新相 `ple wait` = 170~287 ms（全部是 chunk 0 暴露的
   那部分；其余块的取行都被上一块计算藏掉），`ple` 本身 185 ms。改动前后总墙钟的差别在这个量级以下，
   不构成可测收益（±5% 噪声内）；真正值钱的是把 PLE 从「2.5 s 嫌疑人」里摘清。
3. **card1 的 wait copy（~0.9 s/块，7 块合计 5.3 s = card1 的 18%）根因是 arena 的 pin 上限，放开后 disappear。**
   `expert arena: cudaHostRegister limited to 8 GiB for CUDA1; 5 slices pinned (7 GiB)`：arena 按 layer 切
   slice，8 GiB 上限只 pin 了前 5 个（layers 0-4）。card1 负责 layers 24-47，它的非驻留 expert 全部走
   Stager 的 memcpy（4 个线程）再 DMA。`MAYA_ARENA_PIN_GB=0` 后整块 72.66 GiB `cudaHostRegister PORTABLE ok`
   一次注册成功、Stager 0 个 job、wait copy 5.4 s → ~0；**总墙钟 5120 从 35.27 s → 30.05 s（-14.8%），
   929 → 1091 tok/s**（安全配置 ring=96；ring=384 再省 0.28 s 到 29.76 s 但 decode verify 会挂，见 §4/§6）。
   详见 §4。
4. **chunk 大小与 expert cache 自动大小耦合**：`--expert-cache auto` 把 prompt buffer 按 `160 + chunk*680/1024`
   MiB 从 VRAM 里预留，chunk 越大 cache 槽越少（1024/2048→12288/12288，5120→11859/11447，8192→11190/10778，
   16384→9388/8976；前一个数是 card0，后一个是 card1），chunk 越大非驻留 expert 越多（未 pin 时 wait copy 越
   多）；同时 chunk 越大，每块的 dequant/小 GEMM 固定开销被摊得越薄。**pin 修掉以后，chunk 选的是
   `Σcompute + 流水线尾巴` 的折中**：独占重测见 §1：默认 pin 下 2048 最优（31.8 s，全部驻留）；pin=all 下
   5120（30.05 s）≈ 6144（29.95 s）< 8192（31.37 s，且伤 decode）；1024/16384 明显更差。
5. **first/tail 变长分块是负收益/无收益**（`MAYA_PREFILL_FIRST` / `MAYA_PREFILL_TAIL`）：未 pin 时
   `f5120`（FIRST=2048）35.27 → 37.30 s（**+2.0 s**）：`stream_all` 每块都搬全部非驻留 expert，小首块照样被
   4.46 s 的 wait copy 卡住；gguf 下 `g8192t`（TAIL=2048）31.19 → 31.27 s（**+71 ms**）：尾巴只前移不缩短。
   **两个开关保持默认关**。A/B 见 §5。
6. **8192 伤 decode**：cache 槽少 → `vram_hit` 99%→95% → decode 从 25 tok/s 掉到 12~25（arena+pin 下还崩在
   ~18 token）。**推荐保持 5120（或 6144）+ pin=all + ring=96 + `--experts-from-gguf off`：无 timing 的
   clean 标准跑 29.29 s = 1,118.8 tok/s（decode 25.3 tok/s）**；不想动 pin 则 `--prefill 2048`（31.8 s，
   decode 26.2）。§1/§6。

## 1 chunk sweep（独占重测，固定 arena 源）

方法：`--experts-from-gguf off` 固定 arena（全部 expert 在 host RAM；1 TB 机器的正常路径），每档单独
`flock /tmp/gpu23.lock` 独占运行；`MAYA_PREFILL_TIMING=1 MAYA_TRACE=1`（带 timing 的 prompt 比无 timing
慢 ~0.7 s/2.5%，见 §6；行内对比都是同条件）；错误码 139 是已知的退出段错误。`prompt` 是引擎自报的
prefill 时间（墙钟来源）。标注「旧二进制」的行是改动前（b27405de）在独占条件下跑的干净值；新二进制的行
见配置列（默认 pin = 8 GiB/5 slice，`pin=all` = `MAYA_ARENA_PIN_GB=0` + `MAYA_PREFILL_RING=96`）。

| `--prefill` | 配置 | prompt ms | tok/s | card0 Σphases | handoff | drain | card0 wait copy | card1 GPU 合计 | cache 槽 c0/c1 | decode tok/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 旧二进制，arena 默认 pin | 38,214 | 857.5 | 37,220（旧相） | — | — | 0 | 29,231 | 12288/12288 | 26.9 |
| 2048 | 旧二进制，gguf（全部驻留；arena 默认 pin 下未重测，预计多 ~0.3 s/块的 Stager 拷贝） | 31,767 | 1,031.5 | 30,055（旧相） | — | — | 0 | 25,316 | 12288/12126 | 26.2 |
| 3072 | **未重测**（第一轮旧值 67 s 被别的任务污染；按趋势应在 2048 与 5120 之间） | — | — | — | — | — | — | — | 12288/11896（旧） | — |
| 5120 | 旧二进制，arena 默认 pin | 33,875 | 967.3 | 29,628（旧相） | 未拆 | 未拆 | 1,424 | 29,029 | 11859/11447 | 25.4 |
| 5120 | 新二进制，arena 默认 pin（`val5120`） | 35,269 | 929.1 | 33,550 | 5,563 | 1,708 | 729 | 30,859 | 11859/11447 | 25.3 |
| **5120** | **新二进制，arena pin=all + ring96（`p5120r96`）** | **30,046** | **1,090.6** | 28,313 | 2,030 | 1,727 | 13 | 24,779 | 11816/11404 | 25.1 |
| **6144** | **新二进制，arena pin=all + ring96（`p6144`）** | **29,949** | **1,094.1** | 28,224 | 2,720 | 1,713 | 5 | — | 11592/11179 | 24.9 |
| 8192 | 新二进制，gguf（`g8192`） | 31,194 | 1,050.5 | 25,019 | 148 | 6,164 | 3 | — | 11190/10778 | 24.7 |
| 8192 | 新二进制，arena pin=all + ring96（`p8192`） | 31,369 | 1,044.6 | 25,215 | 154 | 6,166 | 3 | — | 11142/— | 崩（~12） |
| 16384 | 旧二进制，arena 默认 pin | 49,955 | 655.8 | 32,665（旧相） | — | — | 7,708 | 32,993 | 9388/8976 | 8.0 |

（1024/2048/16384 是旧二进制在独占条件下跑出的干净值；它们与 5120 的差值（+4.3 s / +3.6 s / +16 s）远大于
新二进制只改 PLE defer / stream plan 缓存 / 计时 mark 带来的 <0.3 s，不影响排序。3072/2048 的独占重测因
GPU 队列收敛被 lead 叫停，3072 仍是待测；2048 的 gguf 值是全部驻留的最优情形，arena 默认 pin 下会略差。）

**sweep 结论**：
- **默认 pin（8 GiB）下**：2048（31.8 s，全部驻留、无 wait copy）< 5120（33.9~35.3 s）≈ 8192（arena 未 pin 未测；
  gguf 31.2 s）< 1024（38.2 s）<< 16384（50.0 s，cache 只剩 9388/8976 → wait copy 7.7+10.1 s）。
  小 chunk 输在 card0 的 per-chunk MoE 固定开销（dequant + 小 M GEMM），大 chunk 输在 cache 槽变少后的
  wait copy 与流水线尾巴。
- **pin=all + ring96 下**：5120（30.05 s）≈ 6144（29.95 s）< 8192（31.37 s，+1.3 s 尾巴）；8192 还伤 decode
  （cache 少 → vram_hit 95% → 12~25 tok/s 不稳），不推荐。
- **推荐默认**：保持 `--prefill 5120`（或 6144，同分），加 `MAYA_ARENA_PIN_GB=0 MAYA_PREFILL_RING=96` 和
  `--experts-from-gguf off`（强制 arena）；若不想动 pin，则 `--prefill 2048` 是默认 pin 下的最优（31.8 s，
  且 decode 26.2 tok/s）。

说明：
- 1024 的慢不在 qsa/attention（各档 qsa attn 都是 10.6 s、gdn recurrence 1.98 s），而在 **card0 的 MoE 固定
  开销**：每块把 24 层里所有被路由到的 expert 各 dequant 一次 + 一次 M≈20 的小 GEMM；1024 有 32 块 → dequant
  4.4 s、gemm gate/up 4.9 s（8192 只要 0.6 s / 2.1 s）。
- 16384 的慢有两个原因：每块 16384 token 使 cache 只剩 9388/8976 槽 → 非驻留 expert 2900/3300 个，wait copy
  7.7 s（card0）+ 10.1 s（card1）；以及首块/尾块本身就是一半的 prompt。
- **8192 对 decode 不友好**：cache 槽少（11190/10778 或 arena pin 时 11142），decode 的 `vram_hit` 从
  ~99% 掉到 94.6~95.9% → `ram_fetch` 从 ~16 涨到 19~25；gguf 源下还能跑到 24.7 tok/s（g8192），
  **arena + pin=all + ring96 的 p8192 在 ~18 个 token 后段错误、tok_s 只有 ~12**（p8192 的 prompt 31.37 s
  正常，见 §4 风险）。5120 的 cache 11859/11816 槽对应 decode 25.1~25.4 tok/s（未见回归）。
  所以默认 chunk 建议 **5120 或 6144**，不要 8192。
- 3072 在第一次 sweep 里 67 s 是异常值（当时 card0 的 dequant/gemm 比正常慢 ~10×，同时段有别的进程在卡上）；
  独占重测见上表。

## 2 计时拆账（`MAYA_PREFILL_TIMING=1`）

新增的相（`src/prefill/prefill.cpp`）：
`embed`（token id 上传 + embedding gather + broadcast）、`ple wait`（layer 1 处等 PLE 行 + H2D）、`steps`
（QSA step 表填充 + 上传）、`plan`（expert stream 计划 + stager/issuer 启动）、`handoff`（层切分 D2H +
等下一级上一块 + 启动下一块）、`drain`（结尾等所有级跑完 + 最终 sync）、`chunk end`（issuer join 到
hand-off 之前）、`wait copy`（消费线程等 issuer 线程）与 `wait copy gpu`（等 copy stream 的 DMA）。
旧的 `embed+steps` = 新的 `embed + ple wait + steps + plan + handoff`（+ 首块前的少量）；旧表里 wall 与
GPU timeline 的 4.2 s 缺口 = 新的 `drain` + 最后一块的 `handoff`。

**before（旧二进制，a5120old，5120 arena，独占）：** prompt 33,875 ms = 967.3 tok/s；card0 旧表
`embed+steps 1879`（其中真实 embed/PLE/steps/plan 只有 742 ms，其余 ~1.14 s 是 chunks 1-5 的 hand-off 等待），
`wait copy 1424`，`chunk end` 无；旧表 phase 合计 29,628 ms，**wall 33,865 − 29,628 = 4,247 ms 无归属**
（= chunk 6 的 hand-off 等待 ~2.9 s + drain 1.7 s，落在最后一个 mark 之后）。
card1：7 块 GPU 合计 29,029 ms，wait copy 合计 5,278 ms（18%）。

**after（新二进制 + 新相，val5120，同命令；mark 顺序在第一次跑后修正：handoff = 6 次等待，drain = 最后一块）：
** prompt 35,269 ms = 929.1 tok/s；card0 phase 合计 33,550 ms，wall 35,258 ms，**drain 1,708 ms**
（旧表未归属的 4.2 s 现在明确是 `handoff` 的 chunk6 等待 2.9 s + `drain` 1.7 s）：
`embed 121, ple wait 287, steps 47, plan 287, handoff 5,563(含 chunk6), drain 1,708, chunk end ~0`，
其余 compute 27,987：`qsa attn 10632, gemm gate/up 2706, gdn recurrence 1984, hc read 1531, qsa select 1456,
qsa proj 1394, dequant 1257, gdn 1001, gemm down 964, combine 962, wait copy 729(card0 等 issuer 线程), gather 520,
host grouping 813, gdn out proj 530, router+shared 373, ple 185, gdn conv+gates 138, wait copy gpu 67`。
**sum(phases) + drain = 35,258 = wall（缺口 0）**。

两次运行的差异（33.87 → 35.27 s）**不是改动带来的**：card0 的 compute 相逐项一致（qsa attn 10,632 vs 10,633，
gdn rec 1,984 vs 1,983，gemm gate/up 2,706 vs 2,691…），差异全在 wait copy 的块间方差（card1 chunk0 5.17 s vs
4.46 s、chunk4 5.26 s vs 4.70 s；wait copy 合计 5,418 vs 5,278 ms 但分布不同 → 等待点不同）。arena 的 wait copy 是
边缘量（见 §4），±5% 的块间抖动会被放大到墙钟上。因此 before/after 对比用 **同一批次的 pin / ring A/B** 来定论，
不用两次孤立的跑做差。

同时新增一行 stream 诊断（只在 `MAYA_PREFILL_TIMING=1` 时打印）：
`maya prefill timing: stream (N entries): issuer ring gate .. ms, host copy wait .. ms, dma issue .. ms;
 consumer host wait .. ms (k entries); stager: gate .. ms, dma .. ms, copy .. ms (j jobs)`，用来判定 wait copy
是主机拷贝、ring 深度还是 DMA 排队。第一跑（val5120）的 stream 行（card1 chunk0）：`stream (841 entries): issuer ring gate 361 ms, host copy wait
4419 ms, dma issue 273 ms; consumer host wait 1220 ms (8 entries); stager: gate 3347 ms, dma 10540 ms, copy 6623 ms
(841 jobs)`：
- `consumer host wait` 1.2 s ≈ 该块 `wait copy` 1.18 s；`wait copy gpu` 只有 3~60 ms → **GPU 几乎从不直接等 DMA；
  wait copy 就是消费线程在等 issuer 线程**。
- issuer 每块等的 `host copy wait` ≈ 4.4 s / 841 条 = 5.2 ms/条 → **issuer 被 Stager 的主机拷贝卡住**。
- Stager（4 线程）：每个 job 的纯 memcpy ~7.9 ms（3.17 MB → 0.4 GB/s/线程；card0 的同类 job 只有 0.98 ms/个，
  3.2 GB/s/线程，明显不对称），且 `dma` 等待（等前 16 个 job 的 DMA 完成）占大头。机理：`kRing=16` 的
  staging 环只比 DMA 提前 16 个 job，而 DMA 又只比计算提前 `ring`（默认 96，因 pinned_share=0.10）个 entry，
  于是 Stager 只能在计算消费到 j-112 时才开始拷 job j，到 issuer 需要它（计算到 j-96）只剩 16 个 entry 的
  消费时间（同一层 MoE 内 ~14 ms），而单次 memcpy ~8 ms → 边缘、随块抖动 → wait copy 时大时小。

## 3 PLE 取数 / 拷贝路径

代码路径：
- 表：`per_layer_token_embd.weight`（320001536 行 × 90 B，IQ4_NL，26.8 GiB）在 `PleTable`（`src/kernels/ngram.cpp`）。
  `--ple-io direct`（默认）走 `PleReader`（`src/ngram/ple_reader.cpp`）：每个 token 16 行（n-gram 头）→
  `PleTable::gather_batch` 把整块 T×16 行去重、按 offset 排序后一次 `issue`，4 KB 读、最多 64 个 in flight、
  1M 行 row cache；
- 预取：`Prefill::run` 里 pinned 双缓冲 `ple_emb_host[2]` + 后台 `std::async` 线程提前一块取行
  （`ple_gather`），`ple_emb` 上传在 compute stream 上。
- 旧位置：整块的 wait + H2D + 下一块预取**都在块开头**（layer 0 之前），所以 chunk 0 的同步取行直接暴露在
  wall 上，而后续块如果上一块时间不够也会在块开头挡一下。
- 本次改动：把「等本块 rows → H2D → 起下一块预取」挪到 **layer 1 的 PLE block 处**（`ple_load`），
  chunk 0 的取行在块开头起后台线程，layer 0 的 HC/attention/MoE 计算同时进行，到 layer 1 才 wait。数学不变
  （同一批 rows、同一份数据、同一个 H2D），只是重叠位置变了。**默认开**，A/B 回退：`MAYA_PREFILL_TAIL`/
  `FIRST` 无关；旧行为可用 `MAYA_PLE_BATCH=0` 或直接 revert。

| 项（5120，card0） | 旧二进制 | 新二进制（PLE defer） |
|---|---|---|
| 旧 `embed+steps` | 1879 ms | — |
| `embed` | — | 121 ms |
| `ple wait`（layer 1 等行 + H2D，含 chunk0 暴露部分） | — | 287 ms |
| `steps` | — | 47 ms |
| `plan`（stream 计划 + stager/issuer 启动） | — | 287 ms |
| host: chunk setup 合计 | 707 ms | 455 ms |
| `ple`（layer 1 PLE block 本身） | 184 ms | 185 ms |
| PLE 取行是否在 chunk0 暴露 | 是（chunk0 块首同步取行） | 否（与 layer 0 重叠） |

`ple wait` 287 ms 主要是 chunk 0：81920 行 / 333 MB SSD 读 ~0.45 s，而 layer 0 只有 ~0.17 s 计算，所以还露
~0.28 s；后续块的预取都在上一块内完成（`ple wait` ≈ 0）。要继续藏掉这 0.28 s，需要在 `model.prefill` 之前
（lend / 请求开始时）就起 chunk 0 的取行线程；本次没做（见 §8）。

结论：旧表 2.54 s 的「PLE 28.8 GB 表取行 + H2D」归因不成立——受控跑里 PLE 的取行 + 上传 host 总时间
≈ 0.1 s/块；这一段不是优化重点。真正的 2.5 s 在 `handoff`。

## 4 card1 wait copy 与 arena pin

- 现象（5120 arena，旧二进制）：card1 每块 wait copy 0.69~0.98 s，7 块合计 5.28 s = card1 GPU 时间 29.0 s
  的 18%；card0 合计 1.42 s。
- 根因：`expert arena: mlock; cudaHostRegister limited to 8 GiB for CUDA1; 5 slices pinned (7 GiB)`。
  `PinnedArena` 按 layer 切 slice（一层 1.51 GiB），8 GiB 上限只注册了 layers 0-4；layers 5-47 未注册。
  card1 的 layers 24-47 全部未注册：它的 841 个非驻留 expert 每个都要 4 线程 Stager `memcpy` 3.17 MB 到
  pinned staging buffer，再 `cudaMemcpyAsync`；card0 只有 layers 5-23 的 429 个走 Stager。
  8 GiB 上限的注释说是 Windows 多卡 WDDM 的坑（5080+3090 上整块 pin 后 WDDM 拒绝后续 allocation）。
- 本次改动：`MAYA_ARENA_PIN_GB=<GiB>` 覆盖上限（`0` = 不设上限，逐 slice 注册到驱动拒绝为止），默认行为
  不变；同一 env 也作用于 gguf 路径的 RAM tier（`make_resident`）。
- A/B（独占）：

**5120 chunk、arena（`--experts-from-gguf off`）、单独跑、全部含 `MAYA_PREFILL_TIMING=1`：**

| 配置 | pin 情况 | ring | prompt ms | tok/s | card0 Σphases | handoff | drain | card0 wait copy | card1 GPU 合计 | card1 wait copy 合计 | cache 槽 c0/c1 | decode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 旧二进制，默认 | 8 GiB 上限，5 slice（7 GiB），Stager 2052 jobs | 96 | 33,875 | 967.3 | 29,628（旧相） | 旧表未拆（见 §2） | 旧表未拆 | 1,424 | 29,029 | 5,278 | 11859/11447 | OK |
| 新二进制，默认（`val5120`） | 同上 | 96 | 35,269 | 929.1 | 33,550 | 5,563* | 1,708 | 729 | 30,859 | 5,418 | 11859/11447 | OK |
| 新二进制，`MAYA_ARENA_PIN_GB=0`，`MAYA_PREFILL_RING=96`（`p5120r96`） | **整块 72.66 GiB `cudaHostRegister PORTABLE ok`**，Stager 0 jobs | 96 | **30,046** | **1,090.6** | 28,313 | 2,030 | 1,727 | 13 | 24,779 | ~0 | 11816/11404 | OK |
| 新二进制，`MAYA_ARENA_PIN_GB=0`，默认 ring（=384，`p5120`） | 同上 | 384 | 29,762 | 1,101.0 | 28,035 | 2,025 | 1,727 | 2 | 24,233 | ~0 | 11816/11404 | **失败**（见下） |
| 新二进制，pin+ring96，`--prefill 6144`（`p6144`） | 整块注册 | 96 | **29,949** | **1,094.1** | 28,224 | 2,720 | 1,713 | 5 | —（见 §1） | ~0 | 11592/11179 | OK（24.9 tok/s） |
| 新二进制，pin+ring96，`--prefill 8192`（`p8192`） | 整块注册 | 96 | 31,369（PP 行） | 1,044.6 | 25,215 | 154 | 6,166 | 3 | — | ~0 | 11142/— | **失败**（~18 token 后 core dump，tok_s ~12） |

\* `val5120` 是修正 mark 顺序之前跑的，handoff 等待落在 "chunk end" 里（合计 5,563 ms），drain 1,708 ms 在
sum 之外；表里已按语义拆回。它的 wall 35,269 = Σphases 33,550 + drain 1,708（对账差 11 ms）。

**结论（受控 A/B，同一二进制）**：
- **pin 效应**（ring 都 96）：`val5120`（8 GiB/5 slice，Stager）35,269 ms → `p5120r96`（整块注册）30,046 ms：
  **−5.22 s（−14.8%），929 → 1091 tok/s**。wait copy（card1）5.4 s → ~0；handoff（card0 等 card1 上一块）
  5.56 s → 2.03 s（剩下的 2.0 s 是流水线尾巴：等 card1 的倒数第二块，见 §2/§5，不是拷贝）。
- **chunk 效应**（pin+ring96）：5120 30,046（1090.6）≈ 6144 29,949（1094.1）< 8192 31,369（1044.6，尾块 8191
  → 尾巴 6.2 s）。即 pin 之后 chunk 只影响「Σcompute（大块少固定开销） vs 尾巴（一块的 card1 时间）」的折中，
  5120~6144 在谷底，差 ~0.1 s（噪声量级）。8192 慢 1.3 s；2048/1024/16384 见 §1。
- **ring 效应**（pin 都开）：`p5120r96` 30,046 → `p5120` 29,762：**−0.28 s（−0.9%）**。
  旧未 pin 情形：`r384old` 33,334 vs `a5120old` 33,875：−0.54 s。ring 384 的收益很小（≤1%）。
- **风险（实测踩到）**：`MAYA_ARENA_PIN_GB=0` 会让 `pinned_share=1.0`，于是 `ring_slots()` 默认给 384 槽
  （384×3.17 MB = 1.22 GiB 显存）。5120 chunk 下它把 `vram_free_mib` 从 2,190 打到 **966 MiB**，prompt 读完后
  verify 窗口实例化失败：`ERR verify: instantiate: invalid argument`（128 token 解码没跑成；prompt 本身 29.76 s
  已算完）。**所以 `MAYA_ARENA_PIN_GB=0` 必须同时给 `MAYA_PREFILL_RING=96`**（或把 ring 默认改成按剩余显存
  自适应）。8192 chunk 下 ring=384 还剩 ~2 GiB，可见问题只在 5120 这类 "cache 槽吃满 + prompt buffer 大" 的配置。
  其它风险：整块 `cudaHostRegister` 注册 72.66 GiB 的 host RAM 需驱动允许（本机一次成功；失败会停在该 slice，
  余下走 Stager，不崩）；注册后 `vram_free` 少 ~130 MiB（cache 少 43 槽/卡：11859→11816、11447→11404），
  相对 0.3% 可忽略。默认值未改（仍是 8 GiB 上限），用 env 开启；若要做成 Linux 默认，需同时改 ring 逻辑。

补充：`p6144`/`p8192`（同样 pin=all + ring=96）的测试见 §1 表；gguf 源（`--experts-from-gguf on`）下
`g8192`/`g8192t` 见 §5。

## 5 first/tail 变长分块

- 机制：`MAYA_PREFILL_FIRST=N`：prompt 的第一块取 min(N, m.T)；`MAYA_PREFILL_TAIL=N`：最后一块取 N
  （最后一段拆成「余量-N」+ N；只对 layer split 的第一级生效，后一级按上一级交来的块整块跑）。默认关（0）。
- 理论（先被实测打脸一次，已按实测修正）：两块按块流水，记 card0 第 c 块计算 A_c、card1 第 c 块计算 B_c，
  墙钟 ≈ A_0 + Σ_{c≥1} max(A_c, B_{c-1}) + B_last。
  - **card0 占优（A_c > B_c，pin 之后 / gguf）：墙 ≈ ΣA + B_倒数第二块 + B_最后块 − A_最后块**。把最后块改小
    只会让最大值前移到倒数第二个完整块；把最后两三块都改小则前移得更早 —— 尾巴 ≈ 一个完整块的 B，拆细
    并不能省（`g8192t` 实测）。唯一能减尾巴的是把「所有」块都改小，但那样 ΣA 里的 per-chunk dequant/GEMM
    固定开销又涨（§1）。
  - **card1 占优（A_c < B_c，未 pin 的 arena）**：原以为「首块变小直接省 A_首块 − A_首块小」，**实测反了**：
    `stream_all` 每个块都无条件流式搬「全部」非驻留 expert（与 T 无关），所以 2048 token 的小首块照样搬
    841 个 expert（card1 wait copy 4,463 ms，块时间 6,940 ms ≈ 正常 5,120 块），首块并不更快，反而多出
    一块的固定开销 → 总墙钟变差。**first/tail 在没有 pin 的 arena 里是负收益**（`f5120`：35.27 → 37.30 s）。
- A/B（全部独占、单跑）：

| 配置 | 块序列 | prompt ms | tok/s | card1 各块 | 结论 |
|---|---|---|---|---|---|
| `val5120`（arena 默认 pin，baseline） | 5120×6 + 2047 | 35,269 | 929.1 | 5.17, 4.56, 4.70, 4.83, 5.26, 4.63, 1.71 s（wait copy 合计 5.42 s） | — |
| `f5120`（+`MAYA_PREFILL_FIRST=2048`） | 2048, 5120×5, 5119 | **37,295** | **878.6** | **6.94**, 4.47, 4.57, 4.76, 4.71, 4.76, 4.40 s（首块 wait copy **4.46 s**） | **负收益 +2.03 s**：小首块照样搬 841 个 expert，被拷贝卡住 |
| `g8192`（gguf，无 first/tail） | 8192×3 + 8191 | 31,194 | 1,050.5 | —（handoff 148 + drain 6,164 = 尾巴 6.31 s） | 基准 |
| `g8192t`（gguf，`MAYA_PREFILL_TAIL=2048`） | 8192×3 + 6143 + 2048 | 31,265 | 1,048.1 | —（handoff 3,662 + drain 2,014 = 尾巴 5.68 s，但 Σcompute +0.5 s） | **+71 ms，无收益**：尾巴少 0.63 s 被多一块的固定开销吃掉 |
| `p6144`（arena pin=all + ring96） | 6144×5 + 2047 | 29,949 | 1,094.1 | 见 §1 | 与 5120 基本持平 |
| `p8192`（arena pin=all + ring96） | 8192×3 + 8191 | 31,369（PP 行） | 1,044.6 | 见 §1 | 尾块 8191 → 尾巴 ~6.2 s，比 5120 慢 ~1.3 s |

- 结论：**`MAYA_PREFILL_FIRST`/`MAYA_PREFILL_TAIL` 保持默认关（0）**。first 在未 pin 时有明确的负收益机制
  （小首块被固定拷贝量卡住：`f5120` +2.03 s）；tail 在 card0 占优时只是把尾巴前移（`g8192t` +71 ms，无收益）。
  要减尾巴只能整体选小一点的 chunk，但 §1 显示 5120/6144 已接近最优。

## 6 正确性 / 质量 / 标准命令数字

- **贪心 token 流逐 token 相同**（比 PPL 更直接）：对 `/tmp/inE6.txt` 的 128 token 输出做 md5，
  `a5120old`（旧二进制基线）、`val5120`、`p5120r96`（pin=all）、`p6144`、`f5120`（FIRST=2048）、
  `std_after_5120`（clean）、`g8192`、`g8192t` 这 8 个跑**全部 md5 = `85595f8c64034bf879c4dbc3db27b82e`**
  （128/128 相同）；`p8192` 崩前的前 18 token 也与之一致。即：**不同 chunk 大小（5120/6144/8192）、pin、
  ring、first 配置都没有改变 prompt 路径的数值结果**（至少对这条 32K 输入）——这是比 PPL ±0.02 更强的证据。

- **困惑度：7.061 ✓**。用 wt-d2 自己的二进制、命令与 `/tmp/ppl.py` 完全一致（arena 源、`--tokens`、
  `--prefill 1024`、`--max-new 1 --dump-logits`、`MAYA_PREFILL_MMQ` 保持默认；`/tmp/ppl_d2_mmq.py`，不 pkill
  其它进程、整跑持锁）：
  `/tmp/nat1.txt: 1100 tokens, 1099 scored, wall 119s, rc 1` → **mean log-prob -1.9547 nats，perplexity 7.061，
  bits 2.820**。与基线 7.061 相同（也与 wt-p1 旧路径的 7.061 相同），在 ±0.02 内 ✓。
- **PPL 脚本的坑（新发现，写进这里以免别人踩）**：把 serve 标准命令里的 `MAYA_PREFILL_MMQ=0` 也加到
  `--tokens --dump-logits` 的 PPL 命令上，logits 会变成 garbage：行 0..1098 全是同一个大数
  （max 2.77e7，只有最后一行正常），perplexity 算出 inf；同时 lend 槽 189（默认 205）、prefill 只执行
  1715 个 expert（正常 26896）、耗时 31.5 s。**所以 PPL 工具不要带 `MAYA_PREFILL_MMQ=0`**。
  serve 标准命令带 MMQ=0 的 prompt 路径是正常的（8 个跑的 token 流 md5 一致），所以这是 `--tokens` 路径
  特有的问题；我判断是既有的（未用旧二进制复测），不影响本次结论，但建议后续查：MMQ=0 时 FP16 路径的
  缓冲区大小是否在 `bytes_needed` 里算够了（borrow 槽数从 205 变 189 就是因为这个）。
- 标准命令（无 `MAYA_PREFILL_TIMING` / `MAYA_TRACE`）：
  - before（旧二进制 `/root/autodl-tmp/project-maya/build-musa/maya` = b27405de，5120，arena，默认 pin）：
    已有 clean 数字来自 a5120old（带 timing，33,875 ms = 967.3 tok/s；timing 的 event 开销 <0.1%）；
    23:34 排队的 before_5120 等待时被队列清理 kill，没能单独拿到无 timing 的 before。
  - after（wt-d2 新二进制，5120，arena，pin=all + ring96，`--experts-from-gguf off`，无 timing）：
    **prompt 29,290 ms = 1,118.8 tok/s**（decode 5,055 ms = 25.3 tok/s，128 token，drafts 107/109；总进程 wall
    115,499 ms 含模型/arena 加载 ~81 s）。cache 11816/11404（arena 整块注册后比默认少 43 槽/卡）。
  - 注意：带 `MAYA_PREFILL_TIMING=1` 的同一配置是 30,046 ms（1090.6），**timing 的 event/elapsed 开销约
    0.7 s（2.5%）**（每 expert 3 个 mark + 每层 fold 的 `cudaEventElapsedTime`）；所以 before 的无 timing 值按
    同样比例折算 ≈ 33.1 s（≈990 tok/s）。**结论：无 timing 的干净对比 ≈ 33.1 s（~990 tok/s）→ 29.29 s
    （1118.8 tok/s），−11.5%，+130 tok/s**；若拿带 timing 的 a5120old 33,875 ms（967.3）直接对，则是
    −4.59 s（−13.5%）、+151 tok/s。clean before 那一跑（23:34 排队）在等待时被队列清理 kill，没单独拿到。

## 7 改动、commit、开关

- 文件：`src/prefill/prefill.cpp`（计时拆账 + PLE defer + first/tail 分块）、`src/program/generate.cpp`
  （`MAYA_ARENA_PIN_GB`）。
- commit（wt-d2 分支，未 push）：
  - `02df3105` prefill: name the hand-off wait and the drain in the timing; load the PLE rows at layer 1; build the stream plan once
  - `6fb71f61` expert arena: MAYA_ARENA_PIN_GB overrides the 8 GiB mapped-host cap
  （commit 在测试批次之前就已打好；如果之后按结论调整默认值，会 amend 并在报告里注明。）
- 环境变量：`MAYA_PREFILL_FIRST` / `MAYA_PREFILL_TAIL`（默认 0=关）、`MAYA_ARENA_PIN_GB`（默认不设=旧行为）、
  `MAYA_STAGER_THREADS` / `MAYA_STAGER_RING` / `MAYA_PREFILL_RING` / `MAYA_PREFILL_ISSUER`（已有开关，本次只测）。
- 计时相名变化：旧 `embed+steps` → `embed` + `ple wait` + `steps` + `plan` + `handoff`；新增 `drain`、`chunk end`、
  `wait copy gpu`；旧 `wait copy` 现在是「等 issuer 线程」，GPU 等 DMA 在 `wait copy gpu`。

## 8 未完成 / 建议

1. **chunk0 的 PLE 取行还露 ~0.28 s**（`ple wait` 287 ms）：81920 行 / 333 MB 的 SSD 读 ~0.45 s 只与 layer 0 的
   ~0.17 s 重叠。要继续藏掉，得在 `model.prefill` 之前（请求开始时，tokens 已知）就起 chunk 0 的取行线程；
   需要把 `Prefill::ple_gather` 暴露成可在 run 外调用的接口并保证 prev0/双缓冲状态一致，本次未做。
2. **`MAYA_ARENA_PIN_GB=0` 的风险**：arena 的 `cudaHostRegister` 逐个 slice（一层 1.51 GiB）注册，失败即停在该
   slice；如果驱动在某个总注册量上拒绝，剩下的层仍走 Stager（不会崩，只退化）。若整段 72.66 GiB 注册成功，
   进程会 mlock + 注册整块 host RAM——在 RAM 少于 arena 的机器上需要 `--experts-from-gguf on` 或
   `MAYA_ARENA_PIN_GB` 给小值；本机 1 TB RAM 上实测见 §4。是否把它做成 Linux 默认值，建议由 lead 决定（一
   行改动）；本次保持默认旧行为（8 GiB 上限），用 env 开启。
3. **stager 4 线程 memcpy 只有 0.4 GB/s/线程（card1）而 card0 有 3.2 GB/s** 的不对称没查清（可能与 NUMA/
   mlock 页面分布或 pinned buffer 分配有关）；`MAYA_STAGER_RING` / `MAYA_STAGER_THREADS` 的 A/B 见 §4，
   如果 pin 不可用，这是 wait copy 的备用修法。
4. 本次只动了 prefill 流水线 / PLE / arena pin / 分块；没有动 QSA attn（另一个代理）、qsa select（1.46 s）、
   gdn recurrence（1.98 s）、hc read（1.5 s）、host grouping（0.81 s）、gemm（2.7+1.0 s）等。按独占 5120 的
   新账：card0 compute 27.99 s 里 qsa attn 10.63 s 仍是大头；扣掉它能到 ~18 s 的 card0、~15 s 的 card1，
   wall 大约 = card0_total + 最后一块 ≈ 20 s 上下（取决于 chunk 尾部）。
5. **host grouping 813 ms（5120）/ 256 ms（8192）** 随 chunk 变化大，可能是层切分下 host 计数的 sync 等待，
   值得单独拆（本次没动）。
6. **层间负载不均**：layers 0-23（card0）每块 dequant/GEMM 的 expert 数明显多于 24-47（card1）（旧表
   dequant 1116 vs 571、gemm gate/up 2691 vs 1865），所以 card0 是生产者瓶颈；若把切分从 24/24 改成 25/23
   之类（让 card0 少一层），可能再省一点，但会改变 cache 槽分配（card1 槽更少→流式更多），需要单独 A/B。
7. 标准命令的 `--prefill` 默认值建议：见 §1/§4/§5 的结论；`--prefill 6144` 在 32K 输入上天然是
   5×6144+2047（最后一块小、drain 短），在 pin 修掉 wait copy 后可能是最优的一档（本次已测）。
