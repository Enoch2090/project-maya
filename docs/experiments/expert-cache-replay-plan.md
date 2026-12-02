# 专家访问记录与选择性展开缓存 CPU 重放

2026-11-28，给引擎开发者与实验执行者。task-8完成；未编辑共享引擎、未跑GPU、未提交git。结果均为条件模型，不是实际缓存收益。

## 一、现有接口能记录什么

只读检查当前`glm_fast_path.cu`中的`glmfast::route_dump`、`Glm5Model::set_routing_dump`、`usage_file`及服务线程消费`rq`的调用位置。dense队员正在修改该文件，行号会移动，应按符号查找。来源：[当前实现](<../../src/core/glm_fast_path.cu>)。

- `--dump-routing`以`wb`新写文件；每记录是little-endian int32 layer、int32 k、k个int32专家ID、k个float权重，没有文件头。锁保证一条记录不被另一线程字节打断，但线程取得锁的顺序不等于逻辑token顺序。
- 当前搜索只发现服务线程消费`rq`时调用`route_dump`。这不足以确认prefill/window/草稿各路径全部有记录。不能仅凭旧注释声称prompt和answer均完整覆盖。
- `MAYA_GLM_ROUTE_LOG=<prefix>`按设备写`<prefix>.<device>`：layer、top-k IDs、fetch/miss/cpu mask及16个near IDs。设备归属比全局二进制dump更清楚，但仍没有request/token/phase，不能拼接成真实跨GPU token顺序。
- `MAYA_GLM_USAGE`是按layer、expert累计次数保存的文本，缺时间顺序；STRP profile只有排名。两者均不能计算真实重用距离。

因此，已有二进制dump可检查每条layer/topk及记录顺序，不能无条件还原按时间token/layer/expert的访问序列。工具不会猜token编号，也不会把缺少字段的旧dump直接用于收益重放。

## 二、独立工具与测试

[replay.py](<../../tools/experiments/expert_cache_replay/replay.py>)：CPU解析及按字节缓存重放；[test_replay.py](<../../tools/experiments/expert_cache_replay/test_replay.py>)：10项合成单测；[测试记录](<../../tools/experiments/expert_cache_replay/test-results.log>)。远程运行10项均通过。

覆盖：16字节向上对齐、重复热点、全部冷访问、容量淘汰、构建源/目标临时并存限制、冷热混合重建、两GPU独立预算、错误GPU层归属、乱序seq拒绝、旧dump完整/截断解析。

```bash
cd tools/experiments/expert_cache_replay
python3 test_replay.py
python3 replay.py --trace synthetic-trace.jsonl --manifest synthetic-manifest.json
# 只检查旧dump，不推断token/device/phase
python3 replay.py --trace /path/to/route.bin --inspect-legacy
```

示例：[合成访问](<../../tools/experiments/expert_cache_replay/synthetic-trace.jsonl>)、[容量/成本配置](<../../tools/experiments/expert_cache_replay/synthetic-manifest.json>)、[预测结果](<../../tools/experiments/expert_cache_replay/synthetic-results.json>)。

55条合成访问、GPU1权重预算64MiB：压缩策略17次miss，串行成本20.342526ms；选择性展开同为17次miss、2次构建、35次展开命中，串行成本18.526651ms。该人为热点例子只证明工具能计算不同结果，不能用作真实收益。

## 三、输入要求与分GPU容量

新trace每行一个JSON对象：

```json
{"seq":0,"request":"request-1","token":0,"phase":"decode","layer":3,"gpu":1,"experts":[0,7],"weights":[0.6,0.4]}
```

`experts`顺序就是top-k顺序，长度是k；权重必须有限、专家ID不重复且在范围内。seq必须严格递增；request、token、phase必须提供，旧dump缺少这些信息时不可填猜测值。多GPU采集推荐每GPU独立顺序号及逻辑token/phase标记，汇总时按逻辑标记形成seq；重放器不负责猜测合并。GPU层归属由manifest显式给定并逐记录校验；不根据GPU容量比例分摊访问。

manifest每层提供gpu、专家数量、每专家256值块数、alignment和四种独立成本：compressed_compute、expanded_compute、gpu_expand、h2d_compressed。每GPU提供预算。仅支持当前全IQ3_S实验范围；混合量化/down不应伪填为相同110B成本，应另测或排除并明确范围。

每槽预算为`align(blocks*110或262, alignment)+metadata_bytes_per_slot`。示例alignment=256、metadata=32B，按每槽收费，比独立描述表整体对齐略保守；没有把元数据当0。GPU展开时同时保留源C与目标E，构建准入要求C+E及两份槽元数据能容纳；记录峰值后释放C。RAM压缩原本始终保存，展开淘汰无D2H。未计已存在的非专家模型权重、KV、scratch等；传入预算必须先扣除这些。

策略一为纯压缩LRU；策略二共用同一GPU权重预算，维护压缩/展开LRU，累计实际访问达到配置`admit_after_accesses`才在本次压缩计算后构建。未命中始终走压缩计算，构建完成才可下一次命中。策略不偷看未来；累计次数不等于未来复用预测，冷热转换可能造成无收益重建。一个route内按专家顺序串行处理，未模拟生产并发保留整个top-k工作集或异步事件竞争。

## 四、成本不能混用

本工具示例使用[单专家独立实测](<iq3-gpu-expand-cost.md>)：gate/up压缩计算0.150628582ms，展开计算0.08712000025ms，GPU展开0.2034628615ms，压缩H2D0.7092913985ms。它不是8专家除8，也不是生产kernel成本。

单专家阈值4次/另付H2D15次，与8专家合批4次/14次来自不同launch。不能把8专家吞吐除8填给每专家，也不能把历史已经访问4次解释为未来保证再用4次。

工具分开累计compute/h2d/expand。串行情景三者相加；完全重叠情景按每route的`max(compute, h2d+expand)`给乐观下界，后者忽略首个miss必须等H2D、跨route竞争及转换与计算占用同一GPU，未必存在可实现的调度。它不是实际异步执行模拟器，也不输出整个多GPU模型的tok/s。逐GPU统计不能直接相加或取最大就得到整模型延迟。

首次miss的H2D对两策略都收费；从同一压缩源GPU展开不额外收E的H2D。若未来实现额外上传构建源或GPU间迁移，必须新增独立事件成本，不能塞进现有共同H2D字段。

## 五、最小真实采集设计，等待串行集成

现在不修改源码。待dense队员释放共享源码后，再由lead安排：

1. 保留现有旧dump格式兼容，新增版本化访问记录。最小字段为request/sequence ID、逻辑token position、phase（prefill/decode/draft/verify及最终是否接受）、layer、GPU、top-k IDs和权重、单调局部route序号。GPU并行下需要逻辑token标记，host写入时间只能辅助诊断。
2. 在服务线程现有`route_dump(il,K,ids,rq->w)`旁替换为扩展记录调用最方便取得IDs/weights/tier masks/dev；但这里没有可靠token/request/phase。最小插入还包括host发起该token/窗口时建立上下文，以及请求/ring记录保留对应上下文ID。不能只在消费线程全局读取“当前token”，否则异步线程可能记错。
3. 对prefill和verify/window在路由ID可用、且尚未按CPU/helper/VRAM拆分之前补同样记录；先只读逐路径确认是否经过服务线程，避免重复记录或漏掉全VRAM命中route。草稿、取消位置与实际接受token分别保存，不丢弃计算过但未接受的专家访问。
4. 采集完成用记录数量对照每phase token×实际MoE层数×top-k，报告缺失/重复/未知phase，不从层号回绕猜token。保存运行配置、分GPU层映射、权重类型/shape/对齐stride和模型hash。
5. 路由采集与无profiling定速分开；先让lead批准只使用已有dump的受限单线程普通decode试采或新格式插入方案。没有真实trace前只维护合成测试，不扩大GPU实验。

下一阶段验收：获得可解释的真实token/layer/top-k序列，完成分GPU、分phase、按真实stride和生产单专家成本重放；再决定是否实现选择性展开缓存。现有结果不证明生产净收益。
