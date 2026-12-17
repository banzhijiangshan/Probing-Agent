from copy import deepcopy
from ..observation_masks import COST

def decide(initial,probes):
    """Conservative reference rule. No elimination-only verdict."""
    alert=initial["allreduce_ms_rounded"]>=40
    evidence={a:v["data"] for a,v in probes.items() if v["status"]=="ok"}
    peer=evidence.get("peer")
    if not alert:
        if peer and max(peer["prep_ms"],peer["ar_ms"])<10:
            return "healthy"
        return "abstain"
    if peer and (peer["prep_ms"]<40 or peer["ar_ms"]>=20):
        return "abstain"
    support=set()
    for action in ("phases","submit"):
        for key,ms in evidence.get(action,{}).items():
            if ms>=40:
                support.add(key.removesuffix("_ms"))
    if "sample" in evidence:
        support.update(k for k,hits in evidence["sample"]["hits"].items() if hits>=12)
    return next(iter(support)) if len(support)==1 else "abstain"


def reference(initial,step,budget,policy="adaptive"):
    seen=deepcopy(initial.get("visible",{}))
    choice=decide(initial,seen)
    if initial.get("visible") or policy=="initial":
        return choice
    if policy=="fixed":
        order=["peer","phases","submit","sample"]
    elif policy=="sample_first":
        order=["sample","peer","phases","submit"]
    elif policy=="adaptive":
        order=["peer"] if initial["allreduce_ms_rounded"]==0 else ["phases","submit","sample","peer"]
    else:
        raise ValueError(policy)
    for action in order:
        if policy=="adaptive" and action=="submit" and seen.get("phases",{}).get("status")=="timeout":
            continue
        if COST[action]>budget:
            continue
        seen[action]=step(action)
        budget-=COST[action]
        choice=decide(initial,seen)
        if choice!="abstain":
            break
    return choice

