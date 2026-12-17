# Probing++ V12 按需补采调用栈

[V11 开销对照](V11-DISTRIBUTED-OVERHEAD.md) · [决策入口](../agent_research/v12/__init__.py) · [训练侧控制](../agent_research/v12/lease.py) · [短时采样](../agent_research/v12/samples.py) · [实机计分](results/q34.json)

## 什么时候会触发

针对 Linux 同机双 rank 作业，先使用 V11 的分布式窗口复核，或先完成 V10.1 原有在线调查。只有缺少阶段列、六个 tick 的等待差都不小于 25 毫秒、方向一致、晚到者和等待者能对应、已有阶段投票无不确定项，才允许申请补采。对确认健康、已归因、方向不稳、矛盾、丢失成员、过期、取证造成污染、无明细授权、预算或时间不足的路径都不会强行追踪。这里只解决“明确存在慢 rank 但缺少阶段证据”的情形，不涵盖所有 unknown。

V12 在调用方显式给予的额外采集时间额度内工作，运营时应复用同一作业的 Agent。每次尝试按整个窗口预扣，不因工具失败或提前停止而退款。以单调时钟计算每次的截止时间，训练进程也会自行检查，单次硬上限配置为 600 毫秒。支持两种方式。

- **sample** 适合只需要 Python 阶段线索的作业。维持 VM 逐帧追踪关闭。每次触发在每个 rank 以约 14、37、61、87、114、142 毫秒偏移对主线程调用栈采样。最多回看 48 帧，仅保留允许列表内的函数名，不采集路径、局部变量或张量。通过 Probing 的 `@table` 批量发布。两侧停止后，只需一次 `cluster_query`。六组时间点需要逐一对齐，跨 rank 允许偏差 10 毫秒。至少三组同向支持同一缺失阶段且无相反证据，才给出线索。
- **vm** 是默认参数，适合明确需要 Probing 原生调用栈的作业。两侧短暂执行公开的 `probing.enable_tracer()`，查询 `python.backtrace` 的 Python 帧，最多五次。至少两次同向支持且无矛盾时提前停止，训练侧在 finally 执行 `probing.disable_tracer()`。启用前已经进入的函数可能不会出现在栈中，首次采样前会按等待差留出短暂时间。出现跨 rank 传输不完整时立即停止。传输完整但暂未得到 Python 帧时允许有限重采。

补充证据写在 `burst`。其中 `status=corroborated` 和 `hint` 仅说明后续采样支持某个阶段。原有的 `level`、`answer` 及归因时间范围保持不变。未得到一致线索则保留 `inconclusive`、`conflicting`、`timeout`、`incomplete` 等状态。该规则能够保留冲突，也可能在阶段切换时拒绝一个占多数的线索。采样所在的训练窗口会被标记，不能用于后续无扰动归因。

## 工程接入

训练作业和 Agent 必须显式配合。沿用 V11 的 `python.investigate_steps` 表，包含分段编号、时间、作业标识、rank、tick、阶段耗时和 `observer_ms`。训练前由作业管理进程生成唯一的 `JOB_SCOPE` 和新的 0700 私有目录 `TRACE_DIR`，传给两个训练 rank 和同机 Agent。三者需要使用相同用户和目录，能够访问相同的 Unix 域套接字。训练进程在启动前设置 `PROBING_VM_TRACER=0`，并独占追踪器，禁止并行启用其他需要该追踪器的工具。MCP 保持只读。下例的两个环境变量由作业启动器提供，未新增 Probing 全局配置。

```bash
PROBING=2 PROBING_MCP_ALLOW_WRITE=0 bash agent_research/v11/sql_job.sh torchrun --nproc-per-node=2 train.py
```

训练脚本在每个 rank 的进程内创建一个 Gate。下例使用伪代码表示作业已有的窗口生成和发布函数。

```python
from agent_research.v12 import Gate

with Gate(directory, job_scope, rank, mode="sample") as gate:
    for segment, rows in completed_windows():
        exposure = gate.seal(segment)
        for row in rows:
            row.observer_ms += exposure
        publish(rows)
```

要在每个已完成窗口发布前调用且只调用一次 seal，编号严格递增。采集时间与窗口有重叠即保守标记。训练任务继续运行，不等待 Agent 做推理。Gate 仅响应同一作业、同一采集方式、对应 rank、刚完成的段和有效截止时间。任一 rank 拒绝时释放已申请的另一侧。控制进程退出时套接字会断开，迟迟没有响应则由训练侧计时结束。这里的时间上限依赖 Python 调度和 GIL 可用性，无法承诺在进程冻结时实时执行清理。

```python
from agent_next import Live
from agent_research.v12 import OnDemand

with Live(mcp_url, expected_world_size) as live:
    agent = OnDemand(live, job_scope, directory, mode="sample",
                     window_ms=450, budget_ms=1350, cooldown_s=1.)
    result = agent.diagnose(reference=baseline_segment, segment=latest_completed)
```

一个 Live 会话一个 Agent，串行调用。参考段必须由训练侧确认正常，且早于目标段。要复用已冻结的 V10.1 在线策略，将原 `investigate(engine, source, reference_rows, plan=plan, **limits)` 调用替换成 `agent.investigate(engine, source, reference_rows, plan=plan, **limits)`，保持原有的 store、ready 等参数。示例见 [实机控制脚本](../examples/ascend/control.py)。在线路径另检查原计划是否允许明细，以及总截止时间是否仍容得下额外窗口。V10.1 的 spent_pct 保留原义，额外取证额度使用 burst.remaining_ms，未将采样时长冒充训练损失百分比。未传私有目录时不申请采集。

新增的训练侧 `python.investigate_stacks` 表仅在 sample 模式首次写入时创建。容量 1 MiB。列为 rank、job_scope、segment、capture、tick、at_ns、symbols。capture 使用本机租约的到期时间微秒值，在作业内匹配本次请求，at_ns 使用单调时钟。必须同时核验作业、段、时间、样本编号、`_rank` 标签和双侧完整性。不会跨作业重用样本。

## 实机复核与结果边界

在隔离容器中运行双 rank Ascend 910C HCCL 训练，复用既有两层 Transformer、梯度 AllReduce 和 AdamW。使用 0.2.7 Ascend wheel。Q34 与 Q35 采用同一份最终 Agent，两组各运行两个 704 步作业。作业一走 V11 窗口复核，延迟 55 毫秒，作业二走 V10.1 在线判断，互换注入 rank 并改为 73 毫秒。各作业用新的作用域、450 毫秒单次上限、3600 毫秒总额度、400 毫秒冷却。训练侧与控制侧分别限定时长。计分校验了两侧步数、HCCL、有限 loss、实际权重更新和两侧嵌入参数的最终一致性。

| 指标 | Q34 短时采样 | Q35 原生 VM |
|---|---:|---:|
| 调查事件 | 20 | 20 |
| 实际触发 | 14 | 14 |
| 健康、已查清、方向交替时跳过 | 6/6 | 6/6 |
| 阶段缺失且异常持续时给出正确线索 | 10/12 | 12/12 |
| 已恢复时不给出阶段线索 | 2/2 | 2/2 |
| 错误线索 | 0 | 0 |
| 补采 cluster_query 次数 | 14 | 32 |
| 触发后的采集时长中位数 | 142.17 ms | 164.93 ms |
| 触发后的端到端耗时中位数 | 148.08 ms | 166.20 ms |
| 受采集影响的后续窗口被识别并拒用 | 14/14 | 14/14 |

计时时取两侧较长的采集持续时间，端到端耗时包含前后成员检查及数据回读。补采查询次数没有计入日常窗口读取和成员检查。按需采样方案每次只做一次分布式回读。两个未给出线索的案例同时观察到取数和计算，保留冲突。默认原生 VM 方式保留短暂启用追踪和提前停止的能力。存在 RPC 延迟波动或更重视查询数时可选择 sample。

Q33 独立测试了超期、控制进程突然退出、调用方抛出异常三种情况。90 毫秒租约实测两侧分别在 90.72 与 89.19 毫秒左右结束，后两种情形均在约 40 毫秒结束。紧随其后的三个干净窗口均记录 0 毫秒追踪，SQL 诊断恢复为 quiet。Q36 在最终版本上重新运行全部三项 VM 停采测试，均通过。限时 90 毫秒时两侧实测 90.28 和 89.14 毫秒。三次后续窗口均记录为零。

前期探索保留在 Q29 至 Q32。Q29 在 Ascend 910C 主机 上探查原生栈，关闭 VM 时八次查询都失败，启用后八次均有结果。Q30 因采集跨段导致受影响窗口拒读并中断，未计入成功作业。Q31 增加等待与污染处理，六次持续异常给出四条正确线索。Q32 使用 550 毫秒上限、两种调用路径，共有 12 个持续异常，8 个得到正确线索，剩余包括 3 次超时。早期结果提示原生栈受负载和采样时机影响。不同批次的统计不合并。

这些实验有真实的训练、通信与栈采集，阶段延迟由测试程序主动注入，缺失信息由训练侧主动遮蔽。取数、计算和提交阶段用可识别的 Python 函数名包裹，分类来自规则，未验证任意用户函数名、跨主机训练、无 Python 帧的原生阻塞或自发生产故障。两种采集方式按批次运行，不能据此证明某种方式的泛化准确率更高。本轮只衡量触发、取证与停采，采集持续时间不等同于额外训练步时，未重新证明训练吞吐收益。


## 公开示例

[双卡示例](../examples/ascend/run.sh) 使用合成字节语料进行受控注入。历史实机数据来自上述实验，仓库仅附汇总。示例不能复原原始负载和时延分布。
