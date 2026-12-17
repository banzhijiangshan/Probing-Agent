"""Local read-only troubleshooting guidance."""
NEXT={"fetch":"检查取数队列、存储延迟与预取等待。","compute":"对齐相同步骤的算子耗时与设备利用率。",
      "dispatch":"检查反向结束到通信提交之间的主机调度与同步。","healthy":"继续观察后续窗口，保留当前基线。",
      "abstain":"检查成员、时间窗口和缺失的观测源，再补查计时或采样。"}

NEXT.update(review="逐条核对健康概览中的发现，并检查其它进程。",
            clear="继续跟踪训练进度，本次只检查了主进程。")

def lookup(verdict):
    return NEXT.get(verdict,"对齐晚到方的取数、计算与提交前耗时，逐步检查。")
