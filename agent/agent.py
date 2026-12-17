"""Decision engine. Observers and models are injected by callers."""
import time
from . import skills
from .core.state import begin as initialize
from .core.budget import charge
from .core.decision import finish
from .memory.working import refresh,record
from .planner.planner import menu
from .planner.action_selector import choose
from .planner.stopping import terminal,expired
from .tools.executor import execute
from .remediation import proposal


def begin(initial,**kwargs):
    return refresh(initialize(initial,**kwargs))


def start(observer,**kwargs):
    r=execute(observer.read)
    s=begin(r.get("data",{}),source=observer.profile,**kwargs)
    s["probe"]=r
    if r["status"]!="ok":
        finish(s,"abstain","incomplete_membership_or_samples")
        s["result"]["missing"]={"initial":r["status"]}
    return s


def step(s,observe,infer=None,manual=None):
    if s["status"]!="active":
        raise ValueError("episode closed")
    if expired(s):
        finish(s,"abstain","stale")
        return s
    available,ends=menu(s)
    start_time=time.monotonic()
    action,event=choose(s,available,ends,infer,manual)
    event.update(turn=len(s["events"])+1,cost=0,remaining=s["remaining"],action=action)
    if action in available:
        obs=execute(observe,action)
        event.update(observation=obs,cost=available[action],remaining=charge(s,available[action]))
    event["ms"]=round(1000*(time.monotonic()-start_time))
    record(s,event)
    if expired(s):
        finish(s,"abstain","stale")
    elif action not in available:
        finish(s,action or "abstain",terminal(action,s))
    return s


class DiagnosisAgent:
    def __init__(self,observer,model=None):
        self.observer=observer
        self.model=model

    def diagnose(self,**kwargs):
        from .planner.investigator import investigate
        from .tools.signals import LiveSignals
        from .tools.probing import Probing
        if isinstance(self.observer,Probing):
            with LiveSignals(self.observer.url,self.observer.expected) as live:
                return investigate(live,model=self.model,**kwargs)
        return investigate(self.observer,model=self.model,**kwargs)

    def investigate(self,**kwargs):
        s=start(self.observer,**kwargs)
        def read(action):
            return self.observer.read(action,s["initial"].get("first"))
        while s["status"]=="active":
            step(s,read,self.model)
        if s["mode"] == "baseline":
            from .reporter.explain import explain
            s["basis"] = explain(s)
        s["proposal"]=proposal(s["result"])
        return s
