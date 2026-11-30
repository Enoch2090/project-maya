# Q6 专家设备 plan dense 入口（task-5）

读者：引擎开发者。2026-11-28，作者 dense-moe-team（收尾 dense-moe-team-2）。
状态：**kernel 入口 + Q8_0 shared 专家 down + 计数 + 独立 scratch + core 接入（默认关闭）已完成，kernel 级验证通过；真实 Q6 整模型未验证。**
本文件替换了 18:39 之前的旧报告：旧版只到 gate/up 随机测试、未接 core，其数字由本次测量取代。

## 0. 结论

- Q6_K（type 14）门控、n_embd=4096、n_ff=2048、k=1..8 的 token 上，新的设备 plan 间接入口把 gate/up launch 从 **2.116 ms 降到 0.789 ms（2.68x）**（kernel 级，8 专家，GPU2，ABBA 中位数）。
- shared 专家存在（Q8_0）时：旧 **2.175 ms → 新 0.843 ms（2.58x）**。shared down 拆成独立 Q8_0 launch 的成本与旧 fused 相当（旧 +0.058 ms，新 +0.054 ms，两者差 −0.003 ms），所以 type 8 的 shared 可以放行。
- 正确性（kernel 级）：routed 专家 q8_1 `h`、shared down 浮点行、最终 ffn 在 16 组用例中旧/新**逐字节相同**；skip 时三条输出全部保持哨兵；CPU 贡献数值正确；计数按原因分类且 `taken>0`。
- core 已接入但**默认关闭**（`MAYA_GLM_Q6_DENSE_GU=1` 才尝试）；scratch 只给 baseline 串行 MoE，spec/dflash/d2/scr_ring/MTP_STREAM 明确 fallback。
- Maya-L（IQ3_S）上 env=1 时 `requested=336, taken=0, format=336`、其余 fallback 为 0，8 个生成 token 与 env=0 逐字节相同。这**只证明开关不改变 IQ3_S 模型行为**，不是新路径在真实模型上验证。
- 未覆盖：真实 Q6 整模型（依赖 task-1 pack + 四卡窗口）、多次/并发位置、`plan_ptr==nullptr`、真实 shared 权重（用合法随机块代替）、端到端 tok/s。

## 1. 入口做什么

旧路径（Q6_K）每个专家要先由 host 读回 plan 指针，再按专家逐次调用 dense GEMV；新入口让 device kernel **直接读 `plan_ptr[e]` 指针**，并在一次 launch 里算完 k 个专家的 gate/up，再按原公式做带限幅的 SwiGLU 和 q8_1 写回。它复用已有的 `q6_rows_rdna<2,1,1>`（8 warp/256 线程，每 warp 两行），不新增点积实现。

准入条件（全部满足才进入；否则按原因计数后走原代码，原派发语句未改）：

| 条件 | 不满足时的 fallback 计数 |
|---|---|
| 环境变量 `MAYA_GLM_Q6_DENSE_GU=1` | 不计数（开关关闭） |
| `gu_type == 14`（Q6_K） | `format` |
| `n_embd==4096 && n_ff==2048 && 1<=k<=8` | `shape` |
| `d.q6_unsafe == false`（见 §4） | `unsafe` |
| `d.q6_gu != nullptr` | `scratch` |
| `d.plan_ptr != nullptr` | `plan` |
| 无 shared 参数，或 shared 参数完整：`sh_down && sh_out && sh_hq && n_ff_sh>0 && n_ff_sh%256==0` | `shared` |
| shared down 类型 `sh_type == 8`（Q8_0） | `shared_type` |

`plan_ptr==nullptr` 的 fallback 只保留为防御：旧路径会解引用空指针，无法构造合法对照，见 §9。

## 2. 实现位置

本工作树同时带有未提交的 R51 改动（`tools/experiments/q6_dense_dispatch/preexisting.patch` 已保存，未覆盖）。下表只列 task-5 的改动。

| 文件 | 行 | 内容 |
|---|---|---|
| `include/strata/kernels/glm_fast.hpp` | 346-354 | `Q6DenseStats`、`q6_dense_gu_enabled()`、`q6_dense_stats()` |
| 同上 | 356-358 | `MoeDev::q6_gu`（独立 scratch）与 `MoeDev::q6_unsafe` |
| `src/kernels/cuda/glm_fast.cu` | 2547-2565 | `q6_plan_dense_kernel`（gate/up）、`q6_plan_post_kernel`（SwiGLU+限幅+q8_1） |
| 同上 | 7944-7997 | 计数数组/读取、准入与 fallback 分支、shared down 的独立 `mv_kernel_t<8>` launch、两个 dense kernel 的 launch |
| `src/core/glm_fast_path.cu` | 1161-1165 | `fast_setup` 分配 131072 字节 scratch（仅 env 开且形状匹配） |
| 同上 | 5046-5053 | `fast_destroy` 释放 scratch；env 开时打印进程总量计数 |
| 同上 | 6888-6892 | `md.q6_unsafe` 判定与 `md.q6_gu` 绑定 |
| 同上 | 6979-6980 | 传给 `moe_gate_up` 的 shared 参数改为 `(!sh_apart && Ly.sh_down.q) ? F->sh_out : nullptr`（`sh_apart` 时 shared 已由 glmdsa 先行算好，不重复） |
| `src/core/glm_fast_state.hpp` | 527 | `FastState::q6_gu_baseline` |

## 3. shared 专家 down（Q8_0）

- 旧路径把 shared down 放在 gate/up 同一个 launch 的多余一格 `blockIdx.y == k` 里，用 `any_row_dot(sh_type, ...)`。
- 新入口在 gate/up 之前单独 launch `mv_kernel_t<8>`（`n_in = n_ff_sh`, `n_out = n_embd`，512 个 block × 256 线程），`b.skip = d.skip`，所以 skip 时该 launch 不写任何值。
- 逐位一致的依据：`any_row_dot(8, ...)` 最终调用的就是 `row_dot<8>(row, xq, n_in, lane)`，参数与 `mv_kernel_t<8>` 里的调用完全相同（同一行起始地址、同一份 q8_1 激活、同一 warp 求和顺序），并且 `mv_out(1.0f, s, 0)` 与直接写 `s` 在 MUSA 上一致。测试按字节确认了这一点（§7）。
- 只放行 `sh_type==8`。`sh_type==14`（Q6_K）明确 fallback 到 `shared_type` 计数：真实模型的 shared 专家是 Q8_0，Q6_K shared 没有可测对象，放行等于未验证代码进入生产；将来若出现 Q6_K shared 模型再单独加。
- `sh_apart`（glm-dsa 的 shared down 已经单独算进 `sh_out`）时 core 传 `nullptr`，入口按“无 shared”处理，不会重复计算。

## 4. 独立 scratch

- `MoeDev::q6_gu` 是调用方给出的 `8 × 4096` float（131072 字节），按专家槽 `e*4096 + row` 索引，不与 `hq`、arena 或 `F->hq` 共用；不扩 `F->hq`。
- 只有 baseline 串行 MoE（`fast_moe_experts` 里那个 `md`）拿到它；`glm_window.cu`、`glm_multi.cu`、draft/prefill 等调用点的 `MoeDev` 没有这个指针，按构造走 `scratch` fallback。
- `md.q6_unsafe` 在以下情况为真，此时不绑定 scratch（走 `unsafe` fallback）：`dflash_on_`、`d2_rounds()`、`spec_pipe()`、`F->scr_depth != 1`（spec scratch 环）、环境变量 `MAYA_GLM_MTP_STREAM` 非零。
- 默认关闭时 `fast_setup` 不分配这 128 KiB。

## 5. core 接入

- 默认关闭：环境变量不设或不为 1 时，`fast_setup` 不分配 scratch，`moe_gate_up` 不计数也不进新分支。
- 打开后：按 §1 表逐条判定，命中则两个 dense kernel +（可选）shared down launch；未命中则执行原来的派发，输出应与关闭时相同。
- 进程退出时若开关打开，`fast_destroy` 打印一行 `q6 dense process totals: requested=... taken=... format=... shape=... scratch=... plan=... shared=... shared_type=... unsafe=...`，用于判断“开关开了但全部 fallback”。
- 没有改 arena、`hq` 大小、`ScrBind` 或任何异步路径。

## 6. kernel 级验证

测试源码 `tools/experiments/q6_dense_dispatch/shared_test.mu`，驱动 `run_shared.py`：用工程自己的编译命令单独编译 `glm_fast.cu.o`（不碰冻结的 `build-musa`），测试对象直接调用 `moe_gate_up` / `moe_down` / `quantize_q8_1` / `set_skip`。链接时只从 `build-musa/libstrata_kernels.a` 取本测试未重编译的其它符号。

同一个进程里对每个用例跑两遍：A 为 env=0（旧路径，shared down fused），B 为 env=1（新入口，shared down 独立 launch），然后逐字节比较：

| 用例 | 期望计数 | hq 字节差 | shared 行差 | 最终 ffn 差 |
|---|---|---:|---:|---:|
| q6 无 shared | taken | 0 | - | 0 |
| q6 无 shared，null plan（掩码 0x55） | taken | 0 | - | 0 |
| q6 无 shared，skip | taken | 0 | - | 0 |
| q6 shared8 | taken | 0 | 0 | 0 |
| q6 shared8，null plan（0x8a） | taken | 0 | 0 | 0 |
| q6 shared8，全 null plan（0xff） | taken | 0 | 0 | 0 |
| q6 shared8，skip | taken | 0 | 0 | 0 |
| q6 shared8，另一组非均匀 route weights | taken | 0 | 0 | 0 |
| q6 shared8，CPU 贡献 | taken | 0 | 0 | 0 |
| q6 shared8 + unsafe | unsafe | 0 | 0 | 0 |
| q6 shared13（Q5_K，旧路径可 dot、新入口不放行） | shared_type | 0 | 0 | 0 |
| q6 只有 sh_down | shared | 0 | - | 0 |
| q6 只有 sh_out | shared | 0 | 0 | 0 |
| q6 无 scratch | scratch | 0 | 0 | 0 |
| q6 n_ff=1024（形状不符） | shape | 0 | - | 0 |
| iq3 gu21（Q6 入口不适用） | format | 0 | 0 | 0 |

- skip 用例额外断言：两条路径的 `hq`、`sh_out`、`ffn` 全部保持 0x5a 哨兵；shared 两次 launch（独立 mv + dense gU）都不写。
- route weights 用 0.01/0.04/0.08/0.12/0.15/0.17/0.19/0.24 与另一组非均匀权重，只在 `moe_down` 里组合，逐字节一致。
- CPU 贡献：`cpu_flag=1`、`cpu_part` 随机，旧/新 ffn 逐字节一致；另验证 4095/4096 行确实被改变，且与新结果相比 `max_rel = 1.23e-07`（float 加法顺序造成的量级）。
- shared down 的算术：对 4 行（0/17/2047/4095）用 Q8_0 行 × q8_1 激活在 CPU 上独立求点积，与 device 结果在 `2e-3*(1+|ref|)` 内一致。
- 计数断言：一次 env=1 调用必须 `requested+1` 且对应原因 `+1`；env=0 调用不计数。本次运行 `requested=156 taken=149 format=1 shape=1 scratch=1 plan=0 shared=2 shared_type=1 unsafe=1`，`launch_errors=0`。`plan=0` 是未测（见 §9）。
- 两次独立运行输出一致（同一 PASS、同一计数）；二进制 SHA256 `7bf9d5c5018bedae78bf7336406625002abc374e82e55c5f4af31c0dd8907994`。

## 7. 性能（kernel 级，ABBA，物理 GPU2）

计时范围：只含 `moe_gate_up` 这一次调用（旧路径含 fused shared down；新路径含 shared down 的独立 launch），不含 `moe_down`，不是端到端 tok/s。每组 5 次预热 + 30 次 event 样本，取中位数；顺序 old/new/new/old，两次运行一致。

| 配置 | 旧入口 ms | 新入口 ms | 倍数 |
|---|---:|---:|---:|
| 无 shared（运行 1） | 2.11664 | 0.78906 | 2.682x |
| 无 shared（运行 2） | 2.11597 | 0.78913 | 2.681x |
| 有 shared（运行 1） | 2.17496 | 0.84421 | 2.576x |
| 有 shared（运行 2） | 2.17521 | 0.84303 | 2.580x |

shared down 拆出来的额外耗时（与同一配置的无 shared 版相减）：

| | 旧 fused | 新独立 launch | 差 |
|---|---:|---:|---:|
| 运行 1 | +0.0583 ms | +0.0551 ms | −0.0032 ms |
| 运行 2 | +0.0592 ms | +0.0539 ms | −0.0053 ms |

即：shared down 这次单独 launch **没有额外开销**（在噪声内还略快）。2.68x 降到 2.58x 的原因是旧路径本来也要付 shared down 的 ~0.058 ms，不是被新 launch 吃掉。

## 8. Maya-L 单卡：只有回退一致性

事实（来自 `/root/autodl-tmp/models/Maya-L/pack/native_experts.txt`、`index.txt`）：45 层里 42 个 MoE 层，routed gate/up 全部是 **IQ3_S（type 21）**，down 是 Q5_K/IQ4_XS；shared 专家的 `ffn_{gate,up,down}_shexp.weight` 是 **Q8_0（type 8）**。所以 q6 dense 入口在 Maya-L 上必然走 `format` fallback（准入第一关 `gu_type==14`）。

命令：`build-musa-q6-dense/maya --glm-pack .../Maya-L/pack --tokens <15 个 id> --max-new 8 --max-context 512 --expert-cache auto --glm-ram-resident --greedy`，单卡 `MUSA_VISIBLE_DEVICES=2`、`MAYA_GLM_SPLIT=0`、`MAYA_GLM_NO_SPEC=1`、`MAYA_GLM_NO_MTP=1`。

结果：

- **固定 CPU lane split 后**（`MAYA_GLM_CPU_PLAN=011233455`、`MAYA_GLM_CPU_RETIME=0`）env 顺序 0/1/1/0 四次运行，8 个 token 全部相同：`785 10053 18745 374 264 26844 1868 476`。
- env=1 的计数：`requested=336 taken=0 format=336 shape=0 scratch=0 plan=0 shared=0 shared_type=0 unsafe=0`（336 = 8 token × 42 个 MoE 层，即每个 decode 位置每层都尝试了、都按格式回退）。
- 不固定 CPU lane split 的 stock 运行：第一次 ABBA 曾出现首 token 不同（env=0 为 785，env=1 为 32），启动日志显示两次的 CPU lane split 实测不同（`0.208 ms/expert` → plan `011233455`，`0.167 ms/expert` → plan `012234456`）。该 split 由引擎在启动时按实测耗时选择，并在 decode 中可能再次调整（`glm_fast_path.cu:3808-3812`、`lane_retime`）。第二次 stock ABBA 四次运行的实测都落到同一 plan，四次输出全部相同。因此第一次的差异来自引擎自身的时延校准，不是这个开关；单卡做一致性测试应固定 CPU split。
- 单卡 decode 约 112 ms/token（37% VRAM 命中，每 token 约 123 个专家由 CPU lane 算）。**这是环境数字，不是性能结论。**
- GPU2 用完已释放（`mthreads-gmi` 四张卡均为 0 MiB）。

## 9. 构建与不变量

- 独立构建目录 `build-musa-q6-dense`，18:44 全新 configure（`tools/experiments/q6_dense_dispatch/configure.log`），首轮全量构建 315 个目标：库和 `maya` 都成功；`glm_model_test` / `glm_model_big_test` / `glm_pack_test` 三个诊断可执行文件在链接时报 `undefined reference to strata::prefill::Gemm`。原因在 `CMakeLists.txt:1164`：只有 `STRATA_ENABLE_HIP` 时这些测试才链 `strata_prefill`，而本次是 MUSA 全新配置；冻结的 `build-musa/build.ninja` 里同一链接规则也是这样，所以这是既有配置问题，不是 task-5 引入。`maya` 自己无条件链 `strata_prefill`（`CMakeLists.txt:728`），正常工作。
- 最终代码后的增量重建 `ninja -C build-musa-q6-dense -j32 maya` 退出码 0（`rebuild.log`/`rebuild.exit`），`build-musa-q6-dense/maya` SHA256 `e6a65cd4eb576a5b736360663d33d238b06a8e1369782a659cf9bbc0dcaee7b8`。
- 冻结基线未动：`build-musa/maya` SHA256 `b68c8ad75a90385922eec11b07fe4b0f77d313fbb1c3b549710106230908a448`（与开工前一致）。
- 未 `git commit`；未覆盖 `build-musa`；未改动其他人的文件。

## 10. 未覆盖/风险

1. **真实 Q6 整模型**：`taken>0`、端到端倍数、真实 shared 权重都没有跑。需要 task-1 的 Q6 pack 和四卡窗口；单卡放不下 240 GB 模型。
2. **并发/多位置路径**：`glm_window.cu` 的 `moe_experts_multi`、并行解码、draft/prefill 等调用点拿到的 `MoeDev` 没有 scratch，按构造 fallback；只在代码上确认，没有运行时验证。
3. **unsafe gate**（spec_pipe/d2/dflash/scr_ring/MTP_STREAM）只做了静态审阅，没有进入这些模式实测 fallback。
4. `plan_ptr==nullptr`（`plan` 计数）没有构造对照：旧路径会解引用空指针，保留为防御。
5. shared 只放行 Q8_0；Q5_K shared 的 fallback 已测，其他类型走同一分支但未逐个测。
6. gate/up 的中间 float 没有和旧 fused 入口对比（旧路径不暴露中间值），只比较了 `hq`/`ffn` 字节；shared down 的 float 行是逐字节比较的。
7. 性能是 kernel 级 launch 计时，不含 `moe_down`、不含 token 循环，不能当端到端倍数。
8. Maya-L 一节只证明回退一致，**不能写成“新路径已在真实模型验证”**。

## 11. 建议

- 保持默认关闭。
- 等 Q6 pack + 四卡窗口就绪后：在同一二进制上做整模型 A/B（env=0/1 输出 token 逐字节 + 结束时 `taken>0` + fallback 原因分布合理），再考虑默认开启；届时若 shared 权重确实是 Q8_0，入口可以直接吃到。
- 任何单卡确定性对比都固定 `MAYA_GLM_CPU_PLAN`，否则引擎的 CPU lane split 会让同一二进制的两次运行都可能不同。
- 若将来出现 Q6_K shared 的模型，再单独放行 `sh_type==14` 并补测试。

## 12. 复现

```bash
cd /root/autodl-tmp/project-maya
# kernel 级：独立编译 glm_fast.cu.o + shared_test.mu，链接后用 GPU2 运行
python3 tools/experiments/q6_dense_dispatch/run_shared.py
cat tools/experiments/q6_dense_dispatch/shared.log

# Maya-L 单卡（固定 CPU split）
bash tools/experiments/q6_dense_dispatch/run_maya_ab2.sh
cat tools/experiments/q6_dense_dispatch/maya_ab2.result
```

产物：`shared.log`、`shared.exit`、`shared_test`、`maya_ab2.result`、`maya2_*.log`、`rebuild.log`、`full-build.log` 都在 `tools/experiments/q6_dense_dispatch/`。
