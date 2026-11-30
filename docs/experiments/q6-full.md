# Q6 整模型实验记录（进行中）

读者：实验审查者和开发者。尚未完成整模型运行，不包含速度或质量结论。

## 下载核查

2026-11-28 开始时，原目录 `/root/autodl-tmp/models/GLM53-Q6K` 逻辑长度约305.9GB，实际磁盘占用约46GiB。`fill.log` 显示第2至7分片长度超过上游声明长度，仍打印 DONE_Q6K_FILL。没有发现仍运行的历史下载进程。原文件与日志未修改、未删除；不从该逻辑长度续传。

上游：https://hf-mirror.com/api/models/unsloth/GLM-5.3-Flash-GGUF/tree/main/UD-Q6_K_XL?expand=true

独立实验目录 `/root/autodl-tmp/q6-full-team`：

- `tree.json`：上游逐片 LFS SHA256、长度、提交信息。
- `revision.txt`：下载固定 a38483c8cd5df544f53d70fb281afe97369d5ab6。
- `network.sh` / `network.start` / `network.end` / `network.exit` / `network.stderr`：单次后台网络检查。
- `download.py` / `verified-urls.txt` / `download.pid` / `download.log`：aria2 分块下载，包含逐片 checksum，保留 `.aria2` 控制文件。`download.exit` 仅在下载进程退出后产生。
- `after-download.py`：通过 pidfd 等待下载进程结束，无 sleep 轮询；退出码为0后重新逐片计算SHA256和核对精确长度，通过才调用packer。结果在 `hash.log` / `hash-results.json`。

初始磁盘可用354GiB；新下载总约291.8GB，下载空间足够。转换阶段不复制完整专家文件。

## pack 计划与读取的代码

已读取 `tools/iq_pack.py`。调用 `python tools/iq_pack.py --gguf <独立目录第1片> --out /root/autodl-tmp/q6-full-team/pack --compat-bf16`，不传 `--experts-bin`，专家保留原GGUF形式。默认生成专家索引，但仅明确传入 `--experts-bin` 才生成完整专家副本。

`--compat-bf16` 对该架构由 GLM5NEXT_BF16 列表选择部分投影，解量化后nearest-even舍入到BF16；不是恢复原始全精度。具体转换张量必须读取实际 `pack/compat-bf16.json` 后补记。原专家字节不因此改变。

## 运行计划

所有分片hash通过、pack完成后申请四卡。使用现有基线路径，不开profiling，不取消预测较慢的完整32K输入+32K输出运行。测试前后通知lead；不广泛pkill、不reset、不改引擎源码。

已读取 `src/program/generate.cpp:2471–2540`：GLM的DONE依次打印实际生成数、prompt数、prompt毫秒、decode毫秒、finish、spec_hits差值、spec_steps差值、reuse、专家hits、专家lookups。速度直接计算 `1000 * generated / decode_ms`。finish与后续草稿统计独立，不能将草稿字段当stop原因。

待完成：精确输入构造、实际格式统计、转换清单、运行命令及二进制hash、GPU/RAM记录、完整DONE、输出解码与重复检查。重复输出不得作为质量合格。

## CPU测试准备

冻结基线 `maya-baseline` SHA256：b68c8ad75a90385922eec11b07fe4b0f77d313fbb1c3b549710106230908a448。仓库HEAD：b352586e7f04bd60acff6cf1151ab0bb1e8fd2d5。冻结时未提交改动保存在独立目录的 `dirty.patch`、`staged.patch`、`git-status.txt`，未重编引擎。

主对照保留历史32769-ID prompt，不删除角色或正文token，实际输入32769已满足至少32K。`prompt.ids` 为十进制逗号连接、无尾部换行，SHA256：f4052ecbe07c14a9c82c2dab064b14e25fc23c471a684069cc72ab11669f857b。来源为 `/tmp/cmds_32k_ctx32k_out2.txt` 首条GEN的完整token列表。

`run-baseline.py` 只有显式 `--execute` 才运行；收到READY后发送GEN，保持stdin，收到DONE后才发送QUIT。管道使用缓冲写入并flush，避免长GEN发生未处理的短写。启动超时3600秒、prefill超时14400秒、从首个T起decode超时172800秒、QUIT退出超时300秒。超时仅向自己启动的独立进程组发送SIGTERM。该驱动已通过Python语法编译，尚未经真实模型运行验证。

计划命令：

```
python /root/autodl-tmp/q6-full-team/run-baseline.py --execute --tag baseline-full
python /root/autodl-tmp/q6-full-team/run-baseline.py --execute --quality --tag baseline-quality
```

引擎共同参数：`--serve --glm-pack /root/autodl-tmp/q6-full-team/pack --max-context 131072 --expert-cache auto --prefill auto --kv-streaming off --layer-split auto --prompt-cache 0`。环境：`MUSA_VISIBLE_DEVICES=0,1,2,3`，`LD_LIBRARY_PATH=/usr/local/musa/lib:<原值>`。GEN共同选项 `temperature=0`。

强制长度压力测试请求32768输出，另外设置 `MAYA_GLM_LOOP_THINK=0`、`MAYA_GLM_LOOP_ANSWER=0`、`--eos-ids 99999999`。已读代码：循环判断w<=0直接返回0；EOS参数接受[0,2147483647]整数；GLM分支使用EOS列表仅作host相等比较，不作数组索引或采样logit屏蔽。没有发现serve正式ignore-eos开关。这项压力测试不代表默认产品行为，不据此判质量合格。

默认停止规则质量请求输出上限2048，保留EOS及循环保护。每次启动的最终argv、环境、prompt SHA256、数量、输出上限和超时会写入该运行目录 `command.json`。GPU前后采集 `mthreads-gmi`；STAT到达时采集 `/proc/<pid>/status` 的RSS/HWM。`analyze.py <tag>` 保存全文、首中尾样本、常用token以及4/16/32/128gram唯一比例，仍须人工阅读输出判断质量。
