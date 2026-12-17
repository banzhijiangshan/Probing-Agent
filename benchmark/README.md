# 调查回放与评测

公开数据为受控延迟注入的双 rank 作业。`datasets/captures` 有两组 Gloo 和一组 HCCL。每组 20 个任务，每个任务每个 rank 5 步，包含取数、计算、提交前和健康四种情况。`timings.json` 是计时，`truth.json` 由离线评分器读取。回放时只向 Agent 提供该轮获准看到的字段，文件本身对仓库读者可见。

| 条件 | 初始与后续观测 |
| --- | --- |
| O00 | 完整初始信息 |
| O01 | 仅粗粒度等待，细节可查 |
| O02 | 目标 rank 不可达 |
| O03 | 提交阶段被遮蔽 |
| O04 | 阶段和提交查询超时 |
| O05 | 观测过期 |
| O06 | 部分返回，采样不可用 |

```bash
python3 -m benchmark.evaluation.bench --modes rule --seeds 11 --blocks 1
# 将输出的 DONE 后路径作为参数
python3 -m benchmark.evaluation.grade benchmark/results/bench-<运行编号>
```

默认选最后一组记录。`--blocks 5` 使用该组全部 20 个任务。`--captures`、`--profiles`、`--budgets` 和 `--seeds` 可显式指定。详见 [配置](config.json) 和 [动作成本](observation_masks/__init__.py)。`manifest.json` 描述输入，`trace.jsonl` 记录决策，`requests.jsonl` 记录推理请求，`metrics.json` 和 `report.md` 为评分结果。开启模型时请按敏感日志管理输出。

[故障注入](fault_injection/) 和 [在线评测](evaluation/) 另含实验驱动。它们需要相应的训练进程、模型、语料和隔离工作目录。`fault_injection/collect.py` 需要将同目录的 `lib` 放入 `PYTHONPATH`。Qwen 驱动使用容器内的 `/qwen` 与自行准备的 `data/q3/wiki.parquet`。`peer_compare.py` 需独立提供其指定版本的 LM Resiliency C3 源文件，仅比较受影响 rank 选择。旧实验的私有日志不随仓库发布。

回放基准检验调查和评分过程。V 系列的在线选路、缺证和采集开销需用相应版本的单独实验验证。
