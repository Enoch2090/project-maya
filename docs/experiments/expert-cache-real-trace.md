# 专家访问 trace 基础实现

2026-11-29。**代码已实现、未在 GPU 上验证。** GPU故障期间只编辑源码和编译，没有调用GPU程序、设备查询或reset。task-9的真实采集、开关A/B及缓存重放尚未执行，任务保持进行中。

## 改动范围

- [glm_fast_state.hpp:455–465](<../../src/core/glm_fast_state.hpp#L455-L465>)：逻辑position、phase及保存/恢复上下文的RAII结构。
- [glm_fast_path.cu:6842–6934](<../../src/core/glm_fast_path.cu#L6842-L6934>)：默认关闭的文件writer及实际路由提交点记录。
- [fast_layers:7058](<../../src/core/glm_fast_path.cu#L7058>)：从调用参数取得真实position，不从写入顺序推token。
- [fast_mtp:7426](<../../src/core/glm_fast_path.cu#L7426>)：明确NextN draft入口上下文。

只增量添加以上代码。保存改前源码，按[trace专用diff](<../../tools/experiments/expert_cache_replay/trace-path.patch>)审查：没有删除/改写原route参数，没有触碰`MAYA_GLM_Q6_DENSE_GU`、`Q6DenseStats`或`q6_gu_baseline`。独立补丁应用辅助脚本[add_trace.py](<../../tools/experiments/expert_cache_replay/add_trace.py>)不应重复运行。

## 开关与输出

环境变量`MAYA_GLM_EXPERT_TRACE=/absolute/new-file.jsonl`，首次到达路由点时读取；不设置、空值或`0`关闭。使用`fopen(...,"wx")`独占创建，不覆盖已有文件；失败向stderr说明并禁用。每条JSONL立即fflush，避免长采集仅停留在stdio缓冲。读回或写入失败停止后续记录并报警，不修改原路由选择。

预期示例（不是GPU实采结果）：

```json
{"version":1,"seq":0,"order":"route_submission","request":null,"token":123,"phase":"unknown","device":1,"layer":3,"topk":2,"experts":[7,12],"weights":[0.6,0.4],"context_complete":false,"window":0,"window_rows":0}
```

`seq`在trace开启时，由覆盖**实际gf::moe_route提交调用**的全局锁分配；锁持有到读回与写入完成。不是服务线程取锁后事后拼接旧请求的顺序。单device同stream记录反映该stream实际路由提交顺序；不同device之间只定义本次采集的总提交序号，**不宣称跨GPU专家计算的物理完成顺序**。一条route内的专家列表是top-k排名顺序，不宣称各专家在GPU上的串行执行顺序。

路由完成后从`md.plan_id/plan_w`读回，不重新计算top-k；最多8项。NaN/Inf权重写JSON null，后续解析应拒绝，不伪造有限值。当前同步采集不是性能计数器。

## 上下文已知与未知

position来自`fast_layers(p)`，`fast_mtp(p)`也显式传入；未经过这些入口时为-1。request生命周期未接入，始终null，`context_complete=false`，不得伪填request或直接输入要求完整上下文的CPU重放器。

- `fast_mtp`的NextN调用明确标`draft`。
- `fast_layers`只有现有`spec_plain_live_`明确表示无draft的主decode调优路径时标`decode`，其他路径标`unknown`。这意味着普通非调优decode仍可能是unknown，不能仅按tokens.size()==1改标decode。
- prefill与redo没有可靠上下文标记，均不猜测；尤其不按重复position认定redo，不把host锁顺序当token序号。
- 仅记录经过`fast_moe_route`的route。prefill或window绕过该入口时可能无记录，不能把“未知”解释成已覆盖全部prefill。批量window字段只辅助识别，不能据此伪造每token位置。

重启后若先跑受控单请求、已知主decode区间，可先统计该区间逐device/layer专家访问，但必须在外部保留采集范围说明；完整自动重放仍待request/phase补齐。当前基础不能声称已经获得真实decode热度。

## 扰动预期与待验收

关闭时不创建文件、不D2H、不同步流、不获取trace锁；新增静态writer存在性检查和上下文字段赋值，尚无关闭状态耗时实测。

开启时每route增加两次D2H（k个int32、k个float，k=8时总64B）、一次stream同步、一次JSON写出/fflush，并串行化不同device的route提交。字节很小但同步和I/O延迟可能显著，不能称轻量或承诺百分比。它可能改变原本依赖计时的迁移/调度，即使没有改route参数，也尚不能承诺整模型逐token输出一致。

重启且获准后才做相同prompt开关A/B，比较输出、route数量、接受率、耗时及迁移行为；速度结论必须用关trace运行。trace采集耗时只用于估计扰动，不用于性能收益。

## 静态自检

执行`ninja -C build-musa-q6-dense -j32 maya`，完成编译与maya链接；第二次执行显示`ninja: no work to do`及`TRACE_BUILD_EXIT=0`。[构建日志](<../../tools/experiments/expert_cache_replay/trace-build.log>)保留。日志存在现有unused、override、宏重复等warning，没有构建error。`git diff --check`无输出。没有修改冻结的build-musa，没有启动编译所得程序。

## 后续扩展插入点（本次未编辑）

1. [glm_prefill.cu](<../../src/core/glm_prefill.cu>)：批量路由输出点需带每行逻辑token位置、prefill phase和独立batch ID，避免把一次批量专家扫描混入decode热度。
2. [glm_dsa_mixer.cu](<../../src/core/glm_dsa_mixer.cu>)：短prompt逐token路径调用fast_token，需显式prefill上下文，不能由fast_token名称推主decode。
3. [glm_mtp.cu](<../../src/core/glm_mtp.cu>)及window验证入口：标明draft/verify/redo、同position不同attempt，以及最终是否接受。重复position不是redo的充分条件。
4. request生命周期：请求开始/结束及恢复缓存时分配稳定request ID，并把上下文传到各GPU producer；不能消费线程读取一个全局“当前request”。
5. 若要真实专家计算提交顺序而非route提交顺序，须在实际专家kernel提交点追加同route ID事件；本次字段明确写route_submission，不冒充物理GPU执行追踪。

这些需lead串行授权；本次不扩展GPU实验、不生成真实收益结论。
