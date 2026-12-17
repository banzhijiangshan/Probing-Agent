import os
from .. import CONF,CAPTURES
from agent.agent import begin,start
from agent.tools.probing import Probing
from benchmark.environments import Episode
from benchmark.observation_masks import MASKS
from benchmark.datasets import windows


def target():
    return Probing(os.environ["PROBING_MCP_URL"],CONF["expected"],
                   os.getenv("PROBING_TIMING_TABLE","python.console_steps"))


def replay(c,budget):
    if (type(c["capture"])!=int or c["capture"] not in range(len(CONF["captures"]))
        or type(c["trial"])!=int or c["trial"] not in range(1,21) or c["profile"] not in MASKS):
        raise ValueError("invalid capture, trial or profile")
    folder=CAPTURES/CONF["captures"][c["capture"]]
    return Episode(windows(folder)[c["trial"]],c["profile"],budget)


def create(source="replay",capture=None,trial=1,profile="O01",**kwargs):
    if source=="live":
        return start(target(),**kwargs)
    if source!="replay":
        raise ValueError("source")
    case=dict(capture=len(CONF["captures"])-1 if capture is None else capture,trial=trial,profile=profile)
    ep=replay(case,kwargs.get("budget",6))
    return begin(ep.initial,source=source,**kwargs) | {"case":case}


def executor(s):
    if s["source"]=="live":
        return lambda a:target().read(a,s["initial"]["first"])
    ep=replay(s["case"],s["budget"])
    if ep.initial!=s["initial"]:
        raise ValueError("initial evidence changed")
    for e in s["events"]:
        if "observation" in e and ep.step(e["action"])!=e["observation"]:
            raise ValueError("history changed")
    if ep.remaining!=s["remaining"]:
        raise ValueError("corrupt budget")
    return ep.step



