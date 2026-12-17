# Probing-Agent · 分布式训练自主调查

**当前研究版本 V13** · [采样与原生接口](docs/V13-NATIVE.md) · [V12 快照](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v12) · [固定 Baseline 1.2.2](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/baseline-1.2.2) · [V11 快照](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v11) · [采集端 Probing-New](https://github.com/banzhijiangshan/Probing-New)

训练慢了，AllReduce 等待最久的进程可能只是最早到达的进程。这个 Agent 使用 Probing 的分布式 SQL 对齐各 rank 的训练过程，判断谁晚到、慢在哪个阶段、还缺什么证据，以及何时应该停止。证据不足时，可以只定位到 rank，或保留未决结果。

## 直接使用 Probing 的原生观测

V13 按实际注册的表选择固定 SQL 和已安装技能。只读诊断可以直接连接 MCP，支持查看逐 rank 采样开销。先在仓库根目录运行以下命令，将 `--expected` 改为调度器的实际进程数。

```bash
export PROBING_MCP_URL=http://127.0.0.1:18216/mcp
python3 -m agent_research.v13 --url "$PROBING_MCP_URL" --expected 2 --catalog
python3 -m agent_research.v13 --url "$PROBING_MCP_URL" --expected 2 --question '采样开销'
```

服务启动前设置 `AGENT_NATIVE=1` 可在 Web 训练诊断中查看原生证据。调整采样需要训练端单独授权，默认关闭。已有证据不足时，Agent 先测量每个 rank 的开销，再决定是否临时调整步采样率和层采样率。执行后核对两个 rank 的真实采样与恢复状态。详见[全部接口、预算与测试边界](docs/V13-NATIVE.md)和[可运行双卡示例](examples/ascend/adaptive.py)。

## 三种证据，三种结论

准备 Python 3.10+，建议使用 Linux 和 Python 3.12。以下示例给 V12 三组模拟的 SQL 回包，使用真实的复核和停止逻辑。无需模型、NPU 或在线服务，示例不开启栈采集。

```bash
git clone https://github.com/banzhijiangshan/Probing-Agent.git
cd Probing-Agent
python3 -m examples.decisions
```

[通用诊断](#快速开始) · [连接训练作业](#直接连接-probing) · [运行交互页面](#服务交互页面与-mcp) · [版本分支](#版本与代码来源)

| 同一段取数延迟 | 返回 | 可以下的结论 |
| --- | --- | --- |
| 阶段信息完整 | `verified / supported` | rank 1 取数晚，rank 0 等待 |
| 取数列缺失 | `rank / source_missing` | 只能确认晚到方。本次没有授权追踪，`burst.status=disabled` |
| 观测窗口受采集影响 | `unknown / observer_exposure` | 该段不能支撑无扰动归因 |

## 选择入口

| 需求 | 运行入口 | 依赖 |
| --- | --- | --- |
| 健康检查、常见故障、Markdown 或 JSON 报告 | `python3 -m agent`，阶段诊断加 `--diagnose` | 独立包，可直接连 Probing 或读快照 |
| 慢性、间歇性和多故障 | `python3 -m agent_next` | 多时间尺度调查，复用冻结版，支持正常参考与历史窗口 |
| 自主决定调查顺序 | [V10.1 Investigator](agent_research/v10/branch.py) | 每个作业独立保存路径历史和预算 |
| 一次读取多段已完成观测 | [V11 review](agent_research/v11/review.py) | 单次分布式 SQL，最多 16 段，含可信参考段 |
| 原生观测与按开销调采样 | [V13](agent_research/v13/) | 只读 MCP 直连，训练侧 `Worker` 可选 |
| 需要时短时取栈 | [V12 OnDemand](agent_research/v12/__init__.py) | 在 V11 复核或 V10.1 在线决策后按条件申请训练侧 Gate |
| 交互调查、会话 API、外部智能体接入 | `python3 -m server serve` 和 `python3 -m server mcp` | 复用基础调查逻辑，可选模型服务，支持在线与回放 |

`main` 同时保留上述入口。**默认 CLI 和 Web 使用基础调查逻辑，V12 栈采集和 V13 调采样通过 Python API 显式接入。** 研究版阶段归因针对同一主机、两个同步 rank，通用诊断覆盖更广。权重、Benchmark 和 Web 都不是独立 Agent 连接 Probing 的前置条件。

## 研究问题与实现

当故障会沿同步操作传播、证据会过期、工具可能同时失效，并且追加观测会影响训练时，如何在时限和扰动预算内选择最有用的下一步，并把结论限制在证据能支持的范围？

1. **区分故障源与受影响方**。按作业、段、tick 对齐两端数据，结合阶段差和等待差识别传播方向。取数、计算与提交可联合归因。跨尺度检查间歇性慢步与持续趋势，独立反向证据会阻止单一归因。
2. **按证据价值选路**。比较实时读取、先留存再取摘要等路径，考虑能分开的候选原因、剩余时间、证据寿命、预计代价和失败后的备选动作。根据已尝试工具的结果更新持续失效、随机失效和方向反转的分数，保留两路共同失效的可能性。未尝试的工具没有成败标签。
3. **区分缺证与不可判定**。核对预期成员、心跳、查询完整性、作业标识、时间和采集影响。保留阶段缺失、矛盾、预算或时限不足、当前权限下无法区分等原因。在线决策可查看 `resolution`、候选与动作记录。只有相应验证条件满足时才给出确定归因。
4. **按需控制采集成本**。日常优先查询已发布数据，合并明确指定的历史窗口。只有缺阶段、方向稳定、相互印证且有授权和预算时才短时采样。两端配对、预扣额度、冷却、断连停采和窗口污染标记共同限制开销。后续采样写入 `burst.hint`，不会回填为过去的唯一根因。

## 在真实的双卡训练上使用 V12

先部署 [Probing-New](https://github.com/banzhijiangshan/Probing-New)。以下示例需要隔离的 Linux 容器、两张已分配且空闲的 Ascend 逻辑设备、可用的 torch_npu 和 HCCL。容器内排除其他训练任务，留出本地服务端口。**示例会启动真实训练和受控延迟注入**，使用合成字节语料。请勿在生产训练上执行注入脚本。

```bash
bash examples/ascend/run.sh paired0
bash examples/ascend/run.sh paired1
```

`paired0` 调用 V11 复核后按需补采，`paired1` 先走 V10.1 在线选路。每次运行 10 个案例，输出 `CASE` 诊断、`PROOF` 训练记录及独立临时目录。两个模式的注入 rank 与延迟也有差异，不能直接把结果差异归于策略。

接入自己的训练时，按[表定义](examples/investigate_steps.py)在两个 rank 发布 `python.investigate_steps`。每段每端 6 个 tick，参考段需确认正常。每次启动使用新 `JOB_SCOPE`，创建同用户私有的 0700 套接字目录。启动前设 `PROBING_VM_TRACER=0`，每个 rank 使用同一模式的 `Gate`，在发布前调用 `seal(segment)` 并计入 `observer_ms`。同作业串行复用同一个 Agent，避免重置预算。详见[训练侧示例](examples/ascend/train.py)、[控制侧示例](examples/ascend/control.py)和[完整接入说明](docs/V12-ON-DEMAND.md)。

```python
import os
from agent_next import Live
from agent_research.v12 import OnDemand

with Live(os.environ["PROBING_MCP_URL"], 2) as live:
    agent = OnDemand(live, os.environ["JOB_SCOPE"], os.environ["TRACE_DIR"],
                     mode="sample", window_ms=450, budget_ms=1350, cooldown_s=1.0)
    print(agent.diagnose(reference=1, segment=2))
```

按需采样可选 `sample` 或默认的 `vm`。前者按时间点采主线程的允许列表函数名，后者临时启用原生追踪并查询 `python.backtrace`。单次配置上限 600 ms，清理受 Python 调度影响。两侧及控制器要能访问同一组 Unix 套接字。只做 SQL 复核时可省略目录，不启用 Gate。常规 `training/record.py` 的表与这套研究表用途不同。

## 已有实验能说明什么

| 实验 | 观察结果 | 结论范围 |
| --- | --- | --- |
| [V9.2 机制估计](docs/V92-MECHANISM-AND-CONFLICTS.md) | 两个小型分类器对不同窗口的失效模式打分，参数随代码提供 | 分数未经生产概率校准。V9.2 自身保持原选路 |
| [V10.1 对照](docs/V10-DECISIONS-AND-AUDIT.md) | 48 个受控双卡任务中，混合策略验证正确 42 个，原概率滤波 40 个，留存优先 33 个 | 相同估算预算。与原滤波差距小，不能推断普遍优于其他算法 |
| [V11 批量查询](docs/V11-DISTRIBUTED-OVERHEAD.md) | 4 次扇出合为 1 次。关闭常驻 VM 时查询中位数从 29.491 降至 8.953 ms。另有 32/32 个受控判定与逐窗路径一致 | 证明这组查询提速，训练步时还受追踪和作业波动影响 |
| [V12 按需取证](docs/V12-ON-DEMAND.md) | 两种模式各 20 例，各触发 14 次。持续缺证时 `sample` 与 `vm` 分别给出 10/12 和 12/12 条正确线索，额外扇出共 14 和 32 次 | 受控延迟、主动遮蔽、单机 HCCL。采样时长不等于额外步时，尚未验证跨机或自然故障的总体收益 |

V10.1 的有限枚举与等覆盖对照可用 `python3 -m runs.q24.audit` 和 `python3 -m runs.q25.risk` 核对。完整的 23,040 窗口离线重放使用 `python3 -m runs.q25.replay`，可与[存档结果](runs/q25/results.json)比较。它使用模拟耗时。V11 和 V12 的表格来自历史实机记录，公开仓库包含汇总和验证代码。

## 快速开始

在仓库根目录执行。Python 3.10 或更高版本，建议 Linux 与 Python 3.12。规则模式仅依赖标准库，无需 NPU、模型权重、Probing 服务或外部 API。

```bash
python3 -m agent --diagnose --snapshot examples/slow_loader.jsonl --expected 2 --format md
```

示例让 rank 1 的取数时间从 2 ms 增至 87 ms。rank 0 在集合通信中多等了 85 ms。报告应指向 **rank 1 的取数阶段**，同时指出没有心跳观测。默认输出 JSON，加 `--archive <目录>` 可以保存案例。退出码 3 表示拒绝归因或观测不足等非确定结果。

## 直接连接 Probing

1. 按 [Probing-New 的安装和启动说明](https://github.com/banzhijiangshan/Probing-New) 在训练环境启动 MCP。保持 `PROBING_MCP_ALLOW_WRITE=0`。以下命令假设服务在本机或已转发至本机。把 `--expected` 设为调度器给出的真实进程数。
2. 先运行默认健康检查，核对成员并调用 `health_overview`。这一步不依赖训练侧自定义表，健康技能只反映其覆盖的进程和信号。
3. 需要定位训练阶段时，在每个 rank 注册[训练记录器](training/record.py)，再执行 `--diagnose`。如服务设置了鉴权，通过环境变量 `PROBING_MCP_TOKEN` 提供令牌。

```bash
export PROBING_MCP_URL=http://127.0.0.1:18216/mcp
python3 -m agent --expected 2 --format md
python3 -m agent --diagnose --expected 2 --budget 6 --stall-seconds 30 \
    --question "哪个 rank 导致其他进程等待？" --format md
```

[接入示例](agent/README.md) 说明了 `python.training_steps` 与 `python.training_pulse` 的字段来源。Agent 也会按需检查分配器、Flight Recorder、已有 profiler 热点和双 rank 时序表。使用 `--table python.console_steps` 可在已有兼容表上进行双 rank 准备时间与等待时间调查。缺表、过期或返回不完整会影响可下结论的范围。

## 诊断能力

| 方向 | 可以报告什么 | 证据边界 |
| --- | --- | --- |
| 训练阶段 | 取数慢、计算慢、提交前延迟、通信前晚到 | 比较同一迭代的各 rank 时间，分开报告晚到者和等待者 |
| 通信 | 集合通信占比偏高、阻塞、同序号操作不一致 | 共同等待不能单独证明网络故障。精确核对依赖进程组、序号和状态 |
| 显存 | OOM 记录、余量不足、持续增长 | 持续增长是排查保留对象或泄漏的线索，需要固定输入再验证 |
| 挂起 | 心跳仍更新但阶段持续没有进展 | 失联、缺样或过期时保留缺证原因 |
| 结论 | 正常窗口、多个发现、证据不足、排查建议 | 只读调查，输出人工处置建议。不会重启作业或执行模型生成的任意 SQL |

## 服务、交互页面与 MCP

服务使用私有 Unix 套接字，HTTP API 和网页共用一个进程。第一个终端启动规则服务，第二个终端在相同目录调用它。

```bash
AGENT_RULE_ONLY=1 python3 -m server serve
```

```bash
python3 -m server health
python3 -m server investigate --source replay --capture 2 --trial 3 --profile O04 --mode rule
python3 -m server sessions
curl --unix-socket server/state/api.sock http://localhost/
```

若服务运行在远程服务器，在**自己的电脑上**用下面的命令转发，把用户、主机和套接字绝对路径换成实际值。在浏览器中打开 `http://127.0.0.1:18783/`，选择回放与规则模式，可以逐步查询、继续调查、取消、查看证据和报告。可用 `AGENT_STATE` 指定私有目录，客户端与服务端需一致。

```bash
ssh -N -L 127.0.0.1:18783:/absolute/path/to/Probing-Agent/server/state/api.sock user@host
```

两层 MCP 的用途不同。Probing 的 HTTP `/mcp` 面向采集数据。这里的 `python3 -m server mcp` 通过标准输入输出对外提供 [11 个调查工具](server/tools.json)，复用已启动的服务。外部客户端可参考 [MCP 配置](server/mcp.example.json) 和 [OpenAPI](server/openapi.json)。服务支持 `create`、`step`、`run`、`report`、`cancel`、`watch` 等命令，详见 `python3 -m server --help`。在线双 rank 时序会话需给服务设置 `PROBING_MCP_URL` 和 `PROBING_TIMING_TABLE`，表格式见 [SQL 模板](agent/tools/sql.py)。

如果已经通过 Recorder 接入训练，在启动服务前设置 `PROBING_MCP_URL`、`AGENT_EXPECTED_RANKS` 和可选的 `AGENT_STALL_SECONDS`。用 `python3 -m server investigate --source training --mode rule` 发起训练诊断。`--source live` 和 `watch` 面向双 rank 准备与等待时间表。`AGENT_LIVE_LABEL` 可指定页面上的作业名称，回放标签由每份快照自己的后端决定。

## 模型与权重

- 默认 `rule`。`agent/models/` 是推理适配器，支持 Qwen、vLLM、OpenAI 兼容接口和本地模型套接字。模型参与动作提议或证据复核，输出经过验证器检查。
- 已有推理服务可用 `--backend vllm --model-url http://127.0.0.1:8000/v1 --model <服务中的模型名>`。OpenAI 兼容接口使用 `--backend openai`。密钥分别从 `VLLM_API_KEY` 或 `OPENAI_API_KEY` 读取。只向获准接收训练诊断信息的端点发送请求。
- 本地加载用 `--backend qwen --model /path/to/model --device npu`，另需匹配的 PyTorch、Transformers 和 torch_npu。服务端可配置 `AGENT_MODEL` 或 `AGENT_MODEL_SOCKET`，此时不要开启 `AGENT_RULE_ONLY`。模型文件保存在服务器受控存储，仓库忽略根目录的 `models/`。Benchmark 容器可通过 `PROBING_MODEL_ROOT` 指定多个模型目录的父目录。
- 无需微调大语言模型即可运行公开示例。权重、认证信息、原始作业日志与第三方训练语料不随代码发布。

## 测试与 Benchmark

```bash
python3 scripts/test.py
out=$(python3 -m benchmark.evaluation.bench --modes rule --seeds 11 --blocks 1 | awk '/^DONE /{sub(/^DONE /,""); print}')
python3 -m benchmark.evaluation.grade "$out"
cat "$out/report.md"
```

[Benchmark](benchmark/README.md) 附带三组双 rank 计时记录与受控注入标签。快速命令使用一组中的四个任务，覆盖七种观测条件，得到 28 条可复核轨迹。评分器核对轨迹、预算和完整性后读取标签，分别报告覆盖率、回答中的错误率、拒答和成本。`Verified 28` 表示轨迹通过核验，不代表全部诊断正确。历史完整归档未公开，依赖这三份归档的 `test_legacy` 会跳过。

[独立 Agent](agent/) · [训练记录器](training/) · [服务端](server/) · [交互页面](web/) · [实验环境](benchmark/) · [模型工作进程](scripts/)

### 发布前核对

在禁网的 Linux Python 3.12 容器中分别导出并运行全部八个分支。主分支自动测试通过 303 项，跳过 1 项旧归档测试。另通过会话契约、手动继续、取消和 MCP 四项集成检查。独立安装两个 CLI 后在项目外执行回放，均定位到 rank 1 取数慢。V10.1 完整回放与存档汇总一致。发布检查未重跑硬件训练，以上实机数字取自历史实验。

## 版本与代码来源

分支由保留的版本化源码目录按里程碑重建，提交日期为整理日期。各分支保留当时的核心算法，并共享发布时整理的基础包与测试入口。原始服务器没有可还原的逐次 Git 提交记录。

| 分支 | 入口 | 重点 |
| --- | --- | --- |
| [main](https://github.com/banzhijiangshan/Probing-Agent/tree/main) | [V13](agent_research/v13/) | 原生能力发现、开销实测与受限采样窗口 |
| [codex/v12](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v12) | [V12](agent_research/v12/) | 证据不足时限时补采 Python 栈，隔离观测影响 |
| [codex/v11](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v11) | [V11](agent_research/v11/) | 合并分布式 SQL，复核已封存窗口，支持关闭常驻 VM 追踪 |
| [codex/v10.1](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v10.1) | [V10.1](agent_research/v10/) | 按机制不确定性规划首查、留存失败回退与可判定性审计 |
| [codex/v9.2](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v9.2) | [V9.2](agent_research/v92/) | 持续、随机和反转失效的估计，矛盾证据复核 |
| [codex/v8](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v8) | [V8](agent_research/v8/) | 在线可靠性跟踪、常驻 SQL 和跨窗口观测 |
| [codex/v6](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v6) | [V6](agent_research/v6/) | 带时限和扰动预算的主动调查、有限留存、后续复核 |
| [codex/agent-next](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/agent-next) | [Agent Next 0.1.0](agent_next/) | 多时间尺度、间歇性卡顿、慢性显存增长与联合归因 |
| [codex/baseline-1.2.2](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/baseline-1.2.2) | [Baseline 1.2.2](agent/) | 独立诊断、只读 MCP、服务端与回放评测 |
