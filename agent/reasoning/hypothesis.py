"""Keep direct positive and negative evidence separate from a final verdict."""
from dataclasses import dataclass,asdict


@dataclass
class Hypothesis:
    name: str
    status: str
    observations: list
    against: list


def update(candidates, supported, observations):
    out=[]
    for name in candidates:
        if name=="abstain":
            continue
        positive,negative=[],[]
        if name in ("fetch","compute","dispatch"):
            for action in ("phases","submit"):
                value=observations.get(action,{}).get(name+"_ms")
                if value is not None:
                    (positive if value>=40 else negative).append(action)
            hits=observations.get("sample",{}).get("hits",{}).get(name)
            if hits is not None and hits>=12:
                positive.append("sample")
        elif name==supported:
            positive=list(observations)
        if positive and negative:
            status="conflict"
        elif name==supported:
            status="supported"
        elif positive:
            status="candidate"
        elif negative:
            status="counterevidence"
        else:
            status="unresolved"
        out.append(asdict(Hypothesis(name,status,positive,negative)))
    return out
