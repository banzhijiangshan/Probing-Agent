# Agent Next 0.1.0

依赖冻结的 `probing-investigator==1.2.2`。可从仓库根目录运行，单独安装用 `python3 -m pip install ./agent ./agent_next`。运行时先得到第一轮诊断，再用近期步骤、历史趋势和可选的正常参考复核慢性显存增长、间歇性延迟及多个并发异常。

```bash
python3 -m agent_next --snapshot examples/multiscale.jsonl
python3 -m agent_next --url http://127.0.0.1:18216/mcp --expected 2 --stall 30 --budget 6
```

快照首行包含 `reference`，值为正常步数组或 `null`。后续每行包含预期成员数 `n`、时刻 `at` 和 `observations`。在线可加 `--reference <正常步数组文件>` 或 `--model-socket <路径>`。历史不足、与当前窗口冲突或过期会限制判断。

使用 [Recorder](../agent/README.md) 接入训练。在 Python 中可直接 `from agent_next import Investigator, Live`。详见[入口](investigator.py)和[趋势检测](scale.py)。
