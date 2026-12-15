# Qwen3.8-Flash-Next on MUSA 全记录：移植、decode 15.2 → 40.0 tok/s、prefill 977 → 2090 tok/s（2026-12-12 至 15）

测试条件：两张 MTT S4000（物理卡 2、3，每卡 36.2 GiB 可用，1 TB 内存），MUSA 5.2 / mp_22；层切分 24/24；`--serve` 后缀查表草稿，窗口上限 `kVerifyMaxT = 8`，实际 17 个窗口、107/109 草稿接受、每窗口约 7.5 token；标准 32K 输入 `/tmp/inE6.txt` 加 128 个贪心输出 token；所有数字在 `flock /tmp/gpu23.lock` 串行下测得，除注明外用 `--experts-from-gguf on`（页缓存专家，16 个 stager）。decode 正确性看 128 token 与 `/tmp/det1.out` 逐 token 相同，质量看 PPL（`/tmp/nat1.txt`，基线 7.061 ±0.02）。

## 1. 最终数字

| 指标 | 移植后（12-12） | 阶段一末（12-14 01:00） | 阶段二末（12-15 03:30） |
| --- | --- | --- | --- |
| decode（32K 上下文） | 3.1 tok/s | 25.6 tok/s（39.05 ms/token） | **40.0-40.3 tok/s（24.96-25.02 ms/token）** |
| prefill（32768 token） | 未测 | 964-1109 tok/s | **2086-2093 tok/s（15.66-15.70 s）** |
| QSA 注意力（card0） | — | 10632 ms | **781 ms（13.6 倍）** |
| 困惑度 / 输出流 | 输出恒为 1236 | 7.061 / 同基线 | 7.066 / 同 `/tmp/det1.out` |

说明：

- 阶段二末 decode 重复 4 次为 39.97、40.04、40.06、39.99 tok/s，单次最好 40.31；prefill 重复为 2086、2087、2092、2093 tok/s。prefill 的 2000 目标已达到；decode 的 40 门槛已达到，距 42 还差约 1 ms/token（见 4.5）。
- PPL 从 7.061 到 7.066（+0.005，在 ±0.02 门内）来自 one-pass HC inject，它改变了累加顺序，误差 1.6e-5 of scale；其余改动逐位一致，或只改求和顺序并过了 128 token 流验证。
- 推荐命令加 `--experts-from-gguf on`；arena 路线需要 `MAYA_ARENA_PIN_GB=0 MAYA_PREFILL_RING=96`（5120 chunk 时 30.0 s = 1090.6 tok/s，clean 1118.8 tok/s；默认 8 GiB pin 只钉住 5 个层切片，card1 的 wait copy 5.28 s）。默认环境不再需要 `MAYA_TOPK_OLD`。

## 2. 移植（12-12 至 12-13）

### 2.1 模型与 pack

| 项 | 值 |
| --- | --- |
| 模型 | CYBER-FROST-3.8-PS（Qwen3.8-Flash-Next 微调），180B，48 层，512 专家取 10，Q5_K gate/up 加 IQ4_NL down，MTP 内嵌 |
| 文件 | 单个 GGUF 112.5 GB；pack `models/Qwen38/pack`（1.54 GB dense、1079 张量、302 个原生服务张量）；MTP pack 0.82 GB |
| 建包 | `MAYA_GGUF_PY=/usr/local/lib/python3.10/dist-packages python3 tools/iq_pack.py --gguf <GGUF> --out models/Qwen38/pack --compat-bf16`；`python3 tools/mtp_from_gguf.py --gguf <GGUF> --out models/Qwen38/drafter`（输出是独立草稿器 pack，指向主 pack 会覆盖 `dense.bin`） |
| 显存 | 四卡版 84 GB；两卡版专家缓存 35-36 GiB，加 1 TB 内存存 72.66 GB arena |

### 2.2 三个阻塞与顺带修的两处

| 现象 | 根因 | 处理 |
| --- | --- | --- |
| 窗口图实例化被拒（`invalid argument`） | MUSA 拒绝约 550 节点以上的图：11 层 546 通过，12 层 606 拒绝 | 按至多 10 层分段捕获，段 i+1 在宿主服务完段 i 末层后启动 |
| 图里第 0 层门铃永不敲响 | `route<<<1, dim3(32,8)>>>` 里 224 个线程提前退出，32 个活 lane 与 96 个退出 lane 同处 128 线程的物理 warp，`__syncthreads` 与全掩码 shuffle 等不到 | MUSA 下 block 改 `dim3(32, 1)`，每个 lane 都活着，算术不变 |
| commit 报 `begin commit capture failed` | `record_commit` 内部又开一次 `BeginCapture`，嵌套捕获被拒 | 捕获归调用方，`record_commit` 只录制；连续捕获之间加一次 `cudaStreamQuery` |
| `block_topk_reg_kernel` 所在图被拒 | 1024 线程加 33 个 key 寄存器加 32 KB 共享内存 | 默认走 `qsa_block_topk_ref`（`MAYA_TOPK_OLD` 保留为别名） |
| 词嵌入表多占一份显存 | `NativeEmbed` 在 MUSA 下多放一份显存副本 | `MAYA_EMBED_MAPPED=1` 改回读映射内存 |

12-12 的收尾状态：decode 3.1 tok/s，输出恒为 1236（数值错误与逐层握手未解决）。12-13 白天数值问题修好并开始提速，当日晚间从 5.9 tok/s 起步（168 ms/token）。

## 3. 阶段一（12-13 至 12-14 01:00）：decode 5.9 → 25.6，prefill 到 ~1107

### 3.1 五处改动：5.9 → 14.4 tok/s（69.6 ms/token）

| 改动 | 效果 |
| --- | --- |
| 没有 drafter 时窗口只放 1 个位置（原 `T = max(spec, 2)` 验证了没人写的 draft，一半专家算力白做） | 131.8 → 104.35 ms/token |
| 后缀查表不被 MTP 门禁挡（`sbuf[0] == drafts[0]` 在无 MTP 时恒不成立，15 个 draft 全被丢） | 草稿接受率 0% → 98-100% |
| `propose` 平局取有空间提案的最近一次出现（原来取最新一次，被 `cur - best_end` 卡成 1 token） | 平均窗口 1.94 → 2.53 位置（4K） |
| dense Q6_K 投影改一行一 warp、四行一块（原 llama.cpp 布局：一行一 block，128 线程拆 10 个 super-block 再跨 warp 求和） | 4K 窗口 238.5 → 169.3 ms（-29%），32K decode 5.9 → 12.5 tok/s |
| 设备侧专家计划（`resident_plan`）设为默认，替代每层两次宿主握手 | 4K 110 → 72 ms/token，9.1 → 13.8 tok/s |

### 3.2 再两处：20.0 → 25.6 tok/s（39.05 ms/token）

| 改动 | 起点 → 结果 | 手段 |
| --- | --- | --- |
| 专家 gate/up：同一权重片段在组内多个 entry 上复用一次解包（`MAYA_GU_SHARE`） | 14.1 ms/token（88 GB/s）→ 4.95 ms/token（250 GB/s），decode 20.0 → 24.5 | `expert_gemv_real_dot_bench.mu`（1.35 倍） |
| HC down 投影 K 维切 4 块加固定序 reduce（原 40 块 320 warp，喂不满卡） | 6.08 ms/token（207 GB/s）→ 3.33（378 GB/s），24.9 → 25.6 | `hc_down_bench.mu`（2.28 倍） |
| 多列 GEMV 把激活块从 L2 搬入共享内存 | +1% | — |

这一阶段同时确认：卡实测顺序读 748 GB/s（不是 316），两个 kernel 修复后所有权重流式 pass 都在 250 至 380 GB/s；其余方向经消融全部关闭（六种字节搬运、递推并行、全专家驻留只 +2.3%、launch 数、两卡流水窗口 39.30 对 39.49、加宽窗口受 MTP block 限制、请求级 `spec=`、pool 宽度、graph 段）。

两条一直沿用的规则：decode 改动用贪心输出流逐 token 比对验收，不用 teacher forcing（它走 prefill 路径，对 decode 是盲的）；消融要重复同一趟（同输入、同输出缓冲），不能跳过（跳过递推会破坏投机，量出 7.68 tok/s 的假数），有状态的 pass 先保存再恢复状态。

### 3.3 prefill 剖面（阶段一末，card0 半边 32K）

qsa attn 10632 ms（35.4%）、gemm gate/up 2548、embed+steps 2539、gdn recurrence 1984、hc read 1514、qsa select 1456、wait copy 1397、qsa proj 1395、dequant 1169、gdn 1060、combine 959、gemm down 924。结论：prompt 不是 GEMM 瓶颈（两个 GEMM 合计 11.6%），是稀疏注意力的 gather（每层每 chunk 约 3 GB 逻辑 L2 读，约 75 GB/s）；`MAYA_PROMPT_ATTN_OLD=1` 慢 20%，`MAYA_PREFILL_MMQ=1` 慢 6.7 倍。这条成为阶段二 prefill 重写的起点。

## 4. 阶段二（12-14 22:00 至 12-15 03:30）：decode 25.6 → 40.0、prefill 1107 → 2088

### 4.1 从数字异常到根因

先做 100% 时间分解（此前约 56% 的窗口时间没有归属，只列了猜测）：21 个窗口均值 241 ms，验证 236.43（98.1%），GPU 执行 222.84（92.45%），提交 4.27、捕获 5.08；T 等于 8 稳态的 GPU 内部为 dense GEMV 63.2、shared 57.6、HC 与 router 50.2、VRAM 专家 40.5、QSA 36.9、head 12.3 ms/窗口。同时修正了两处仪器错误：`wall_clock64` 实际 45.72 ns/tick（旧值 0.5612 小 81 倍），时间戳槽位回绕造出 1e13 量级的假数。

暴露出来的异常项：shared expert 每层 3.62 MB 却要 1.2 ms（3.0 GB/s），HC 与 router 13.5 GB/s，dense 110 GB/s，head 76 GB/s，预填充注意力 76 GB/s，整个窗口 41 GB/s。都远低于 748 GB/s。

`dp4a_bench` 与头文件把这类异常归到同一个原因：mp_22 的 `__MUSA_ARCH__` 是 220，头文件里 `#if __MUSA_ARCH__ > 310` 的标量循环分支不编译；带符号 `__dp4a(int)` 先做 4 次字节提取与符号扩展拼 int4，再调 `__musa_dot8_s32`，实测 3.68 lane-ops/cycle/SM（`__musa_dot8_s32` 本身 3.70）；无符号 `__dp4a(unsigned)` 直接调 `__musa_dot8_u32`，实测 46.7，与裸调 `__musa_dot8_u32` 相同；FP32 FMA 45，half2 9.5。把带符号点积改写成无符号字节点积加偏置修正（`sum(a*b) = dot8_u32(a+128, b+128) - 128*(sum a + sum b) - 4*128*128`），整数精确、逐位一致。

**GLM 先例**：同一张卡上，2026-11-19 的 R54、R57、R58、R60（commit `2380d776`）已经在 `glm_fast.cu` 里写了 `dp4a_bias` 与 `q6_idot`（注释写明 `__dp4a(int)` 构造 int4 后调 DOT8、无符号重载直接调 `__musa_dot8_u32`），并在 IQ2_S 的 `dw_rdna<22>` 与 Q6_K 的 `q6_idot` 上落地（decode +1.12% 与 +4.29%，token 流逐位相同）。本轮把这套做法扩到 Q5_K、IQ4_NL、shared expert 与输出头，并补上 Q6_K 的形状分派与 HOIST。记录见 `docs/musa/perf/ROUNDS.md`。

### 4.2 改动清单

decode 侧（25.6 → 40.0 tok/s，39.05 → 25.0 ms/token）：

| 改动 | 数字 | 机制 | commit |
| --- | --- | --- | --- |
| Q6_K dense 与输出头换原生 `__musa_dot8_u32` 加偏置恒等式 | dense 8.75 → 6.27 → 5.4 ms/token，输出头 1.46 → 1.0，32K 25.1 → 28.95 tok/s（34.54 ms/token） | 带符号 `__dp4a` 为 3.68，无符号 dot8 为 46.7；逐位一致 | `6b21e26e` |
| 专家 Q5_K gate/up 与 IQ4_NL down 同换 dot8，并 hoist 权重解包与字节和 | 专家 4.95 → 2.9 ms/token，32K 再 +6% | 同上；逐位一致 | `dedc02ac` |
| Q6_K 形状分派：n_out 大于等于 6144 用 R2，512 至 1023 用 R1，其余 R4 | out-proj 的 R1 比 R4 快 18%；4K 31.36 → 29.96 ms/token，32K 30.74 tok/s | 小矩阵 block 数（640 行时 R4 为 40 块、R1 为 160 块）与寄存器压力 | `2cbad5fa`、`239d5a1c`、`fd49f95d` |
| Q6_K HOIST：把 k 块权重载入提到激活 staging 与屏障之前 | 32K 减 1.24 ms/token（-4.6%）；q -6.2%、qkv -5.8%、gate -5.6%、out -10.3%；4K 24.78 → 23.72 ms/token | 加载延迟与屏障、激活准备重叠；逐位一致 | `ee819856` |
| shared expert：IQ4NLFastTraits（一次解码复用 8 列）、R1、gate+up 融合一次 launch、sigmoid 并进 scale rows、down 改 dot8 | 1.200 → 0.352 ms/层（3.4 倍）；down 0.728 → 0.126（5.8 倍）；单独分支 25.3 → 28.9 tok/s；4K 再 +1.6% | 原实现按 8 列重复解码同一 18 字节块，且 Q6_K 的 40 块不足 48 个 SM | `c1f9d885`、`1f0d9da6` |
| HC 与 router：`resident_plan` 改共享内存并行建表、down 的 k 外层重排、top10 缓存本地最优、HC norm 640 线程、up 编译期 T 特化、PLE 整窗批处理 | plan 4.94 → 2.71 ms/窗；down 6.70 → 4.52 ms/窗（102 → 74 µs，逐位）；top10 bench 66.9 → 60.1 µs；norm 33.8 → 22.3 µs（1 ulp）；up 减 0.56 ms/窗；hc0 norm 5.68 → 4.27 ms/窗；HC+router+plan+PLE 42.56 → 35.07 ms/窗 | shuffle 约 50 ns、barrier 约 0.18 µs、依赖 shared 读 130 至 200 ns；串行建表与归约链是延迟来源 | `19096790`、`3d50f26a`、`606e079c`、`6f479f5f` |
| QSA decode：attention 每个 KV head 的 12 个 query head 拆 2 块（HSPLIT=2）；KV 与 indexer append 批量化；head hc-mix 共享读 | attention 671 → 493 µs（1.36 倍，逐位）；append 与 hc-mix 各约 1 至 2 ms/窗 | 块数翻倍；逐 token 小 kernel 合并 | `a91e5541`、`40e2f43f`、`729fad3d`、`647e4879` |

prefill 侧（1107 → 2088 tok/s，33.5 → 15.66 s）：

| 改动 | 数字 | 机制 | commit |
| --- | --- | --- | --- |
| 预填充 QSA 注意力改 dense shared-prefix GEMM：base 2048，1024 或 2048 query 一块，向量化 tail，短 prompt 保留原 FP32 kernel | qsa attn 10632 → 781 ms（13.6 倍）；32K prefill 977 → 1372 | 实测每个 query 的 top-2051 等于 cells 0..2047 加至多 3 个 tail cell（158720 个 query 零违例）；QK 42 TF、PV 69 TF；softmax 从 local memory 改两遍读（161 → 11 至 34 ms）；短 prompt 走 FP32 以守住 PPL | `111a6d4d`、`19313601`、`29acda70`、`c98de4ca`、`c0d14baa`、`0223fc2f` |
| QSA indexer scores 改稠密 FP32 GEMM（四个 muBLAS GEMM 加 relu-sum 加 tail） | 1043 → 337 ms（总量 -844 ms）；32K 1689 → 1766 tok/s | `qsa_block_scores_tc` 被 `__HIPCC__` 编掉，warp 版每 (query, block) 重读 q 与 key，每层每 chunk 约 3 GB L2 | `4ebb5e47` |
| 预填充 hc read：mix_r 向量化（逐位）、MMQ 关闭时跳过 52 MB FP32 mixed 写回、one-pass inject | 1513 → 1052 ms；mix_r 2.12 → 1.31 ms；inject 0.87 → 0.36 ms | 336 个 half，每 half 4.8 → 3.13 ms | `fc9b41e0` |
| 扁平网格里的 int64 除法：split_q 与 gate_attn 改二维 grid，rope 改 8 行一块 | split_q 341 → 26 ms；gate_attn 约 374 → 约 70；rope 144 → 47；共减 1.2 s | 31.5M 线程每元素 3 次 64 位除模（8.9 ms/次，42 GB/s） | `6d540d98` |
| 预填充流水：整 arena pin（`MAYA_ARENA_PIN_GB=0` 加 `MAYA_PREFILL_RING=96`）、PLE 取行推迟到 layer 1、stream 计划只建一次 | 5120 chunk 35.3 → 30.0 s（1090.6 tok/s）；clean 1118.8 | 8 GiB pin 上限只钉 5 个层切片，card1 的 wait copy 5.28 s 来自 Stager；D2H 200 MiB 实测 53 GB/s（4 ms），handoff 1.27 s 是等 card1 的块 | `8e3689be`、`f9efee62`、`5bfe6d40` |

### 4.3 中间台阶（32K 标准跑）

| 节点 | decode tok/s（ms/token） | prefill tok/s |
| --- | --- | --- |
| 阶段一末（`b27405de`） | 25.1-25.6（39.05-39.8） | 977-1107 |
| Q6_K 原生 dot8（`6b21e26e`） | 28.95（34.54） | 977 |
| 形状分派 R2/R1（`2cbad5fa`、`239d5a1c`、`fd49f95d`） | 30.74（32.53） | — |
| shared expert 修复单独验证（`c1f9d885`，分支） | 25.3 → 28.9（39.55 → 34.64） | — |
| 集成主树（`4c273267`，含 dense QSA、select GEMM、pin） | 38.61（25.90） | 1923（17.04 s） |
| 阶段二 R2 收尾（`a35ffe03`） | 40.0（25.01） | 2091（15.67 s） |
| 阶段二 R3 收尾（`ff3b0999`、`6f479f5f`） | 40.0-40.3（24.96-25.02） | 2086-2093（15.66-15.70 s） |

### 4.4 被否定的方向

| 方向 | 结果 | 结论 |
| --- | --- | --- |
| HC up 的 10 种形状（转置 shared、1-barrier 列、权重常驻、row-per-warp、COLS 4/8/16/32、行分组 R2/R4、lane/行、2 行配对） | 全部不高于现实现的 85 µs | up 是 77 至 89 GB/s 的指令与归约延迟受限；再降只能换 bf16 矩阵单元或并进 mixer/专家 GEMM |
| HC 权重 int8 副本（`dp4a_bias` 恒等式） | down 快 13%（含量化核），up 更慢；净收益仅 -0.4 至 -0.6 ms/窗、加 0.4 GB 显存 | 不落地 |
| HC 的 WMMA 与厂商 bf16 GEMM | WMMA up 155 µs、down 201 µs；厂商 GEMM up 图内 69 µs（只快 19%），down 889 µs（慢 12 倍） | 不采用 |
| doorbell 改 float4 写映射内存 | bench 快 28%，引擎里 58 token 后崩、token 流变 | 回退；要省需 host pool 不读 x 的协议改动 |
| gdn recurrence 重写 | 去同步持平；预取 17.3 对 16.4 ms/层；转置加 warp shuffle 38.7 至 80 ms（2.4 至 4.6 倍慢）；小 block 46.7 至 80 ms | 不采用；每卡 12 层 GDN，约 7.87 ms/层（4.6 µs/token/层） |
| dequant 与 GEMM 双缓冲重叠 | 21360 对 19398 ms（+1962 ms） | 跨流事件代价大于藏掉的 dequant |
| 尾块拆分（3839 加 3328） | prompt 净省 106 ms，decode 在约 18 token 后段错误 | 默认关 |
| top-k 四块 radix split | ids 逐位一致，321 → 299 µs（仅 7%）；无 scratch 时 prefill 落到 reg kernel、32K 卡死 60 s | 默认走原 kernel，`MAYA_TOPK_SPLIT=1` 仅实验 |
| RGv=8 重分组（`MAYA_MIX_RG8=1`） | 4K 快 0.19 ms/token，短 prompt 的 token 会变（max|d| 0.46） | 默认关 |
| QSA tile kernel 的 WMMA 方案 | 真实 ids 1.48 倍，合成近满宽 0.22 至 0.29 倍 | WMMA `load_matrix_sync` 每 fragment 4 KB shared 流量，1.5 TB/s 封顶；只作 dense 拒绝时的回退 |
| 其它 | Q6_K K-split、attention CHUNK=128、scalar gate 三合一（慢 0.44 ms/token）、norm 1-barrier、down float4 | 均不采用 |
| 阶段一已关 | 全专家驻留（+2.3%）、两卡流水窗口（39.30 对 39.49）、加宽窗口（上限 8）、请求级 `spec=`、六种字节搬运、launch 数、pool 宽度、graph 段 | 不重复 |

### 4.5 剩余的 42 tok/s 与 prefill 余量

decode 还差约 1 ms/token（T 等于 8 的窗口 6 至 7 ms）。剩余（ms/窗）：up 10.6、norm 6.2、down 4.5、top10 4.4、gemv 3.8、plan 2.7、doorbell 2.2。窗口数已是最小值：`kVerifyMaxT = 8` 时 128 token 用 17 个窗口（16 个 8 token 窗口加首个单 token 窗口）。下一步需要换架构：用 MUSA 的 bf16 矩阵单元做 HC up/down，或把 up 并进 mixer/专家 GEMM；QSA top-k 与输出头（6.8 ms/窗，76 GB/s）也各有余量。

prefill 已达 2000 目标，剩余构成（约 15.7 s）：gemm gate/up 2.5 s、gdn recurrence 2.0 s、handoff+drain 2.4 s、qsa select 0.77 s、dequant 1.0 s、combine 0.74 s、hc read 1.05 s、qsa attn 0.78 s、qsa proj 0.46 s、gdn 1.0 s、gather 0.5 s。可再动：gdn 投影 999 ms 相对 bench 525 ms 有约 350 ms 未归因，qsa sel topk 434 ms，dequant 1.0 s。

## 5. 复现、验收与开关

构建（MUSA）：

```
cmake -S . -B build-musa -G Ninja -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_CXX_COMPILER=/usr/local/musa/bin/mcc -DCMAKE_C_COMPILER=/usr/local/musa/bin/clang \
 -DSTRATA_ENABLE_MUSA=ON -DSTRATA_PREFILL_MMQ=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF \
 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_MUSA_ARCHITECTURES=mp_22 \
 -DSTRATA_GGML_DIR=/root/autodl-tmp/llama.cpp -DSTRATA_PLE_FIXTURE_DIR=$PWD/bench/micro
ninja -C build-musa -j 48 maya
```

标准 32K 运行：

```
MUSA_VISIBLE_DEVICES=2,3 LD_LIBRARY_PATH=/usr/local/musa/lib \
MAYA_PREFILL_MMQ=0 MAYA_POOL_SPIN_US=100 \
./build-musa/maya --pack /root/autodl-tmp/models/Qwen38/pack \
 --native /root/autodl-tmp/models/Qwen38/CYBER-FROST-3.8-PS-GUFF-Q5_K_M.gguf --ple-gguf <same> \
 --prefill 5120 --max-context 73728 --expert-profile data/expert-profile-qwen.bin --expert-cache auto \
 --vram-reserve-mib 1200 --serve --layer-split 24 --split-device 1 --pool-workers 2 \
 --experts-from-gguf on < /tmp/inE6.txt
```

- 验收：stdout `STAT tok_s / ms_tok` 与 stderr `prompt 32768 tokens ... read in X ms (Y tok/s), 128 generated in Z ms`；128 token 与 `/tmp/det1.out` 逐 token 相同；PPL 7.061±0.02（`/tmp/ppl.py /tmp/nat1.txt`，不要给 `--tokens` 路径加 `MAYA_PREFILL_MMQ=0`，会拿到垃圾 logits）；32K clean 跑 2 至 3 次（run 间波动 ±25 至 50 ms）。
- 逐位与非逐位：kernel bench 逐位；改变求和顺序的改动必须过 token 流与 PPL，并给出 max|d| 量级（norm 640 为 1 ulp、inject 为 1.6e-5 of scale、dense 与 tile 为 5e-6 至 7e-6 of scale、RG8 会改短 prompt token）。
- 回退开关：decode 侧 `MAYA_MMVQ_FAST=0`、`MAYA_MMVQ_R2_MIN`、`MAYA_MMVQ_SMALL_ROW=0`、`MAYA_EXP_FAST=0`、`MAYA_HC_DOWN_OLD=1`、`MAYA_HC_UP_OLD=1`、`MAYA_HC_NORM_NT=256`、`MAYA_ROUTER_OLD=1`、`MAYA_PLAN_OLD=1`、`MAYA_DEC_PLE_BATCH=0`、`MAYA_MIX_PAR=0`、`MAYA_MIX_RG8=1`、`MAYA_HEAD_MULTI=0`；prefill 侧 `MAYA_PROMPT_ATTN_DENSE=0`、`MAYA_PROMPT_ATTN_TILE=0`、`MAYA_SEL_GEMM=0`、`MAYA_PREFILL_TAILSPLIT=1`、`MAYA_DEQ_OVERLAP=1`、`MAYA_PREFILL_FIRST`、`MAYA_PREFILL_TAIL`、`MAYA_ARENA_PIN_GB`、`MAYA_PREFILL_RING`；诊断 `MAYA_WIN_BREAKDOWN`、`MAYA_VERIFY_PROFILE=1`、`MAYA_PREFILL_TIMING=1`、`MAYA_DECODE_TIMING=1`、`MAYA_SPLIT_TIMING=1`、`MAYA_PROMPT_ATTN_DENSE_DEBUG=1`。
- 注意：`MAYA_ARENA_PIN_GB=0` 必须配 `MAYA_PREFILL_RING=96`（否则 ring 默认 384 槽，5120 chunk 下显存不够，验证实例化失败）；`--experts-from-gguf on` 与 arena 两种专家源不要在同一批里混测（页缓存被 arena 挤出会让 arena 路线的下一次跑 `ram_fetch` 飙升）；进程清理只按 comm 等于 `maya` 的 PID。

## 6. 参考

- GLM 轮次：`docs/musa/perf/ROUNDS.md` 的 R54、R57、R58、R60；`src/kernels/cuda/glm_fast.cu` 的 `dp4a_bias` 与 `q6_idot`；GLM 阶段记录见 `docs/MUSA_MAYA.md`。
- 本轮微基准源码：`research/mp22/`（23 个 `.mu`，含 `dp4a_bench`、`q6k_*`、`hc_*`、`attn_bench`、`qsa_ops_bench`、`mixer_bench`、`topk_reg_bench`、`hc_gemm_bench`、`shared_bench5` 等）。
- 平台事实与两轮方法总结：Obsidian 的 `MUSA.md` 第 4、6、8、9、16 节与 `推理性能优化方法论.md`（这两份不在 git）。
