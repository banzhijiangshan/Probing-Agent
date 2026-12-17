# V13 · 用 Probing 已有观测决定是否补采

[Probing-New](https://github.com/banzhijiangshan/Probing-New) 负责训练进程内的采集和分布式查询。Agent 先检查已有证据。只读调查不需要安装训练端控制器。调整采样需要作业所有者在训练进程显式安装 `Worker`。两个入口都保留只读 MCP。

## 直接连接

在仓库根目录使用 Python 3.10+。将 `--expected` 设为调度器给出的进程数，避免只对已登记进程查询成功就误判完整。鉴权用 `PROBING_MCP_TOKEN`。

```bash
export PROBING_MCP_URL=http://127.0.0.1:18216/mcp
python3 -m agent_research.v13 --url "$PROBING_MCP_URL" --expected 2 --catalog
python3 -m agent_research.v13 --url "$PROBING_MCP_URL" --expected 2 --question '采样开销'
python3 -m agent_research.v13 --url "$PROBING_MCP_URL" --expected 2 --question '定位计算瓶颈' --budget 6
```

服务启动前设置 `AGENT_NATIVE=1`、`AGENT_EXPECTED_RANKS` 与 `PROBING_MCP_URL`，在 Web 选择训练诊断，或通过 `/sessions` 创建 `source=training` 会话。默认入口保留原行为。可选 `--model-socket` 提供模型，规则路径无需权重。无论模型输出什么，只有固定投影和已审批的技能能被调用。`native` 记录实际使用的表或技能、是否缺证、多时间尺度复核、动作数和 MCP 工具调用数。一个技能可能执行多条 SQL，动作预算不等于 RPC 次数。`result` 保留基础核验结论，补充线索在页面、JSON 和导出的报告中单独展示。

## 能力和接口对照

参照 [MCP 及 HTTP 契约](https://github.com/banzhijiangshan/Probing-New/blob/main/probing/server/API.md)、[表目录](https://github.com/banzhijiangshan/Probing-New/blob/main/probing/core/resources/tables.yaml)、[技能目录](https://github.com/banzhijiangshan/Probing-New/tree/main/python/probing/bundled_skills)。实现见 [native.py](../agent_research/v13/native.py) 和 [固定观测投影](../agent/tools/signals.py)。

| 诊断需要 | Probing 已有能力 | Agent 使用方式与边界 |
| --- | --- | --- |
| 可用性 | `tools/list`、`list_cluster_nodes`、`query`、`describe_tables` | 先发现本地已注册表，跳过明确缺失的数据源。查物理类型，兼容旧端时回退到 `information_schema.columns`。文档存在不代表正在采集。发现失败时保留原固定查询 |
| 作业级证据 | `cluster_query`、`_rank`、`world_size`、心跳、部分回复标志 | 核对预期成员、身份、丢批和截断。自定义 `training_steps`、`training_pulse`、`console_steps` 用于已有的阶段、趋势和多故障分析。缺表不会凭空填入正常值 |
| 技能 | `list_skills`、`plan_skill`、`run_skill` | 按问题和初判选一个技能，审查已安装的计划。允许固定清单中的 SQL 和 UI 步，最多 12 步。检查每一步的集群元数据和质量，局部结果只作线索 |
| 作业、通信和慢卡 | `health_overview`、`job_health`、`slow_rank`、`persistent_straggler`、`comm_bottleneck`、`nccl_culprit_victim` | 根据已注册表选择。NCCL 代理证据要求存在 `nccl.proxy_ops`。等待长不能直接推出故障源 |
| 显存和计算 | `python.cuda_memory`、`python.torch_trace`、`gpu_pressure`、`memory_leak`、`module_bottleneck` | Ascend 复用兼容显存表。已有 profiler 通过 `profile_capture` 和 `profile_hotspot` 取已完成、未截断的热点，技能给出优化线索 |
| HCCL | `hccl.collectives`、`python.comm_collective` | 仅读取 `row_source='api'` 的 host 耗时。原生行为空且预算允许时回退到 Python API 耗时，记录单位和来源。设备任务、MC2 stream 与上下文需要额外关联，未自动推断网络故障 |
| 挂起和取数 | `python.trace_event`、`torch_nccl_flight_record`、`torch_nccl_pg_status` | 只关联近期、已闭合的取数、检查点和训练 span，读取已有的进程组快照。在途记录和健康快照使用不同证据等级 |
| 成本 | `python.torch_step_timing`、`python.torch_trace`、原生自适应与按优化器临时窗口 | 只读成本查询按 rank 取最近最多 80 步，当前最多 12 个 rank。缺少独立训练步水位时标注 `freshness=unverified`，不能据此调采样 |
| 深入取证 | `python.backtrace`、[V12 Gate](V12-ON-DEMAND.md) | 调栈和调采样分别授权。缺取数或提交证据时可按 V12 的时间预算短时取栈。默认关闭 |
| 保留给人工或独立流程 | `training_hang`、`watchdog_timeout` 的主动 API 步、`sre_triage`、`crash_triage`、火焰图、pprof、REPL、变量、文件、`set_config`、`eval_python` | 不自动触发全套排障、堆扫描、读文件或任意代码执行。`set_config` 只修改接收请求的进程，不能作为多 rank 同步协议。HTTP 与 MCP 提供相同信息时避免重复轮询 |

## 作业侧控制

[双 rank 可运行示例](../examples/ascend/adaptive.py) 需要包含 `optimizer_probe` 和 `sampling_window` 的 Probing-New 版本。卡必须空闲。去掉 `--npu` 可用 CPU/Gloo 复核控制流程。

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PROBING=2 PROBING_PORT=18216 PROBING_ADVERTISE_ADDR=127.0.0.1
export PROBING_CLUSTER_REPORT_INTERVAL_SEC=1 PROBING_MCP_ALLOW_WRITE=0
export PROBING_TORCH_PROFILING=0.05 PROBING_VM_TRACER=0
torchrun --standalone --nproc-per-node=2 examples/ascend/adaptive.py --npu --native --steps 30
```

1. 每次启动创建同机、同用户、权限 0700 的新作业目录和唯一 scope。每个 rank 安装一个 `Worker(root, scope, rank, optimizer, limits=limits)`。单作业串行复用一个 `Adaptive(live, scope, root, sampling=True, trace=False, limits=limits)`。它继承 V12 的 `diagnose` 与 `investigate`，支持 V11 的已封窗复核和 V10.1 在线计划。
2. 每个 rank 用 `worker.seal(segment)` 封窗。返回的潜在观测暴露时间与可选 `Gate.seal` 相加，写入原有 `investigate_steps.observer_ms`。字段单位是毫秒，表示暴露时段，不能解释为训练损失。每个参考段和待诊断段各 6 个 tick，已接触补采的窗口不能被当成干净参考。
3. 控制端调用 `controller.diagnose(reference, segment)`，仅在方向稳定、缺少有效阶段证据、时间和成本允许时申请下一段补采。能用已记录的同名模块比较时直接返回。`burst.status=sample` 或 `backoff` 表示发出请求，仍须核实执行。
4. 每端在训练已有的同步边界之前调用 `worker.prepare(segment+1)`，随后各自在更新当前步号后，用 `with worker.step():` 包裹一次完整的前向、反向和优化器更新。不要在采样与否的分支里跳过训练。库不会注入分布式 barrier，示例为对齐实验使用了显式同步。每个窗口外的步可直接执行原训练函数。
5. 两端再次封窗后调用 `controller.followup()`。核对令牌、覆盖步数、采样率、影子步、两侧实际命中、步坐标偏移和恢复状态。训练 span 结束可能使计时表比前向记录大一步，按实测偏移 0 或 1 对齐。新窗口仅作新证据，不能反向修改上一事件的结论。

## 预算与退出条件

- [成本策略](../agent_research/v13/policy.py)按相同采样率、相同步号分别计算各 rank 的非采样步与命中步中位数相对影子步中位数的增幅。摊销估计为 `(1−rate) × dispatch + rate × sampled`。以最贵的 rank 决定能否增加采样，预测时将负增幅按零计算。缺少 5 个影子步、16 个非采样步或 3 个命中步时不增加采样。控制端有封窗水位，低采样率可将单次投影从 80 步扩至 400 步。
- `Limits` 默认预算 5%，每次最多 20 步，累计 60 步，授权有效 1500 ms，冷却 1 秒。第一次最高 10%，有足够复核数据、实际开销合格且仍无成对模块证据时，同一目标再次申请最高 20%。层率不超过作业设置和 `layer_cap`。固定开销超限时停止，摊销超限且步率允许时短时降低步率和层率。原生 `PROBING_TORCH_ADAPTIVE_RATE=1` 开启时不接管。
- [训练端](../agent_research/v13/rates.py)和[控制端](../agent_research/v13/control.py)分别限制步数。预留预算不因部分执行而返还。每步前核对期限，已开始的步允许完成。每步退出恢复，人工热更新优先。两端的准备回执无法保证故障时的原子提交，单边缺失或执行不一致时拒收结果。失配或复核超限后至少再等 80 步。
- 20 步常不足以稳定估算补采后成本，此时 `post_overhead=null`，不会据此继续提速。示例显式采用 30 步和 4000 ms。影子步估计无法捕捉等待控制端、模型推理、RPC、日志等全部开销。要评价完整作业的吞吐损失，应单独做等负载配对实验。

## 实测记录

在隔离容器中完成两轮 30 步双 rank 910C/HCCL 训练。使用小型网络、真实反向传播和梯度 AllReduce，在 rank 1 的前向注入 55 ms 等待，隐藏待诊断段的计算计时。两轮均识别出 rank 1 晚到、rank 0 等待，采样率由 5% 暂调到 10%，第 123、133、143 步命中，复核后恢复到 5%。

| 运行 | 每端影子 / 非采样 / 命中 | rank 0 摊销估计 | rank 1 摊销估计 |
| --- | --- | --- | --- |
| 初次 30 步 | 6 / 21 / 3 | 0.30% | 0.20% |
| 更新示例的分段计时后复测 | 6 / 21 / 3 | 0.44% | 0.08% |

复测时 `Block` 三个配对前向的差值约为 55.10、54.83、55.22 ms。`module_bottleneck` 给出了该模块线索。CPU/Gloo 双进程另测过开销查询、模块、显存和空表降级。ARM 实验使用原 0.2.7 Ascend wheel 的 Rust 库配合本次 Python 采样代码，列类型走兼容查询。新版 Rust MCP 修复另用本机构建测试，未在 ARM 上重编该库。这些数据验证控制与证据对齐，不能证明真实大模型或多机训练的吞吐收益。
