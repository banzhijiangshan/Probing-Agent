"""Declarative action spaces. Third-party observers register an action space and assessor."""
from dataclasses import dataclass
from typing import Callable

TOOLS={"peer":"Rank 1 准备总时间和通信时间","phases":"Rank 1 取数与计算分项计时",
       "submit":"Rank 1 提交前等待时间","sample":"Rank 1 各阶段采样命中数，每次约 2 ms",
       "prep":"两个 rank 的准备时间","wait":"两个 rank 的通信含等待时间"}
NAMES={"fetch":"Rank 1 取数慢","compute":"Rank 1 计算慢","dispatch":"Rank 1 提交前等待慢",
       "late0":"Rank 0 晚到","late1":"Rank 1 晚到","mixed":"不同步骤的晚到方不同",
       "healthy":"窗口内无明显异常","abstain":"证据不足，暂不归因"}

TOOLS["overview"]="通过 Probing 运行主进程健康概览"
NAMES["review"]="健康概览有发现，需要人工复核"
NAMES["clear"]="主进程健康概览未报告异常"

@dataclass(frozen=True)
class Profile:
    costs: dict
    ends: tuple
    description: str
    assess: Callable


PROFILES={}


def register(name,profile,*,tools=None,answers=None):
    """Register at startup. Do not replace names already bound by other profiles."""
    tools,answers=tools or {},answers or {}
    if (set(tools)&set(TOOLS) or set(answers)&set(NAMES) or len(profile.costs)+len(profile.ends)>26
        or set(profile.costs)-set(TOOLS)-set(tools) or set(profile.ends)-set(NAMES)-set(answers)):
        raise ValueError("missing, duplicate or too many options")
    if name in PROFILES or set(profile.costs)&set(profile.ends) or "abstain" not in profile.ends:
        raise ValueError("invalid profile")
    if any(type(c)!=int or c<1 for c in profile.costs.values()):
        raise ValueError("invalid costs")
    TOOLS.update(tools)
    NAMES.update(answers)
    PROFILES[name]=profile

