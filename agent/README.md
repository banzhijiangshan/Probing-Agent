# 独立诊断 Agent 1.2.2

在仓库根目录运行 `python3 -m agent --help`。仅需 CLI 时可在虚拟环境执行 `python3 -m pip install ./agent`，再用 `probing-investigate --help`。包不依赖 Benchmark、服务端或模型。在线模式访问已有的 Probing MCP。详见[仓库首页](../README.md)。

## 把训练阶段接入诊断

训练进程安装 Probing，将仓库根目录加入训练进程的 `PYTHONPATH`。在训练循环内按实际阶段记录，示意代码中的取数、前后向、梯度同步与更新函数由作业提供。

```python
import torch
import torch.distributed as dist
from training.record import Recorder

rec = Recorder(dist.get_rank(), torch.npu)
try:
    for step in range(num_steps):
        rec.begin(step)
        with rec.stage("fetch"):
            batch = next(batches)
        with rec.stage("compute"):
            forward_backward(batch)
        with rec.stage("dispatch"):
            prepare_bucket()
        with rec.stage("collective"):
            reduce_gradients()
        optimizer.step()
        rec.finish()
finally:
    rec.close()
```

每个 rank 使用同一迭代编号。阶段时钟记录主机区间，记录器不主动插入设备同步。异步提交耗时不能当成设备执行时间。若框架在反向中已经做梯度同步，请在已有通信边界埋点，避免重复 AllReduce。`fetch`、`compute` 和 `collective` 要成对记录，`dispatch` 可以省略。每步完成后写入 `python.training_steps`，心跳另写入 `python.training_pulse`。

## 查询和报告

```bash
python3 -m agent --url http://127.0.0.1:18216/mcp --expected 2 --diagnose --format md
python3 -m agent --diagnose --snapshot examples/slow_loader.jsonl --window 1 --expected 2
```

默认健康模式使用 [Probing 技能](skills/health.py)，`--diagnose` 使用[固定 SQL](tools/signals.py)与[诊断规划](planner/investigator.py)。快照每行是包含 `at` 和 `observations` 的 JSON 对象，可选 `ranks` 与 `partial` 位于观测内。`result.verified` 为核验后的类别，报告同时给出缺失来源、证据、耗费与建议。
