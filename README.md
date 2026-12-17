# Probing-Agent · V11

面向双 rank 作业，将一个参考段和最多 15 个已完成事件合为一次分布式查询。对缺失成员、过期、跨作业和受观测影响的数据拒绝归因。详见 [SQL 用法和开销实测](docs/V11-DISTRIBUTED-OVERHEAD.md) 与[训练侧表定义](examples/investigate_steps.py)。

[Probing-New](https://github.com/banzhijiangshan/Probing-New) 负责采集和查询。独立入口 `python3 -m agent` 运行冻结的基础策略。研究版使用对应版本的 Python 模块，需按该版本的数据契约接入。本页快速开始命令克隆默认分支，复现此快照时请在克隆后执行 `git switch codex/v11`。

## 快速开始

在仓库根目录执行。Python 3.10 或更高版本，建议 Linux 与 Python 3.12。规则模式仅依赖标准库，无需 NPU、模型权重、Probing 服务或外部 API。

```bash
git clone https://github.com/banzhijiangshan/Probing-Agent.git
cd Probing-Agent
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

## 版本与代码来源

分支由保留的版本化源码目录按里程碑重建，提交日期为整理日期。各分支保留当时的核心算法，并共享发布时整理的基础包与测试入口。原始服务器没有可还原的逐次 Git 提交记录。

| 分支 | 入口 | 重点 |
| --- | --- | --- |
| [codex/v11](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v11) | [V11](agent_research/v11/) | 合并分布式 SQL，复核已封存窗口，支持关闭常驻 VM 追踪 |
| [codex/v10.1](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v10.1) | [V10.1](agent_research/v10/) | 按机制不确定性规划首查、留存失败回退与可判定性审计 |
| [codex/v9.2](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v9.2) | [V9.2](agent_research/v92/) | 持续、随机和反转失效的估计，矛盾证据复核 |
| [codex/v8](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v8) | [V8](agent_research/v8/) | 在线可靠性跟踪、常驻 SQL 和跨窗口观测 |
| [codex/v6](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/v6) | [V6](agent_research/v6/) | 带时限和扰动预算的主动调查、有限留存、后续复核 |
| [codex/agent-next](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/agent-next) | [Agent Next 0.1.0](agent_next/) | 多时间尺度、间歇性卡顿、慢性显存增长与联合归因 |
| [codex/baseline-1.2.2](https://github.com/banzhijiangshan/Probing-Agent/tree/codex/baseline-1.2.2) | [Baseline 1.2.2](agent/) | 独立诊断、只读 MCP、服务端与回放评测 |
