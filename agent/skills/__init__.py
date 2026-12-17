"""Built-in diagnostic contracts. Implementations of data sources are injected."""
from ..tools.registry import Profile,register
from ..verifier.sufficiency import health,stages,timing

register("health",Profile({"overview":1}, ("review","clear","abstain"),
       "只评估目标主进程健康概览，不能代表集群整体。",health))
register("live",Profile({"prep":1,"wait":1}, ("late0","late1","mixed","healthy","abstain"),
       "实时三步窗口，数组每行依次为 rank 0 和 rank 1。",timing))
register("replay",Profile({"peer":1,"phases":2,"submit":1,"sample":3},
       ("fetch","compute","dispatch","healthy","abstain"),
       "双进程训练，可能正常或 rank 1 的某个阶段额外延迟约 80 ms。",stages))
