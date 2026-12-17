import json
from ..datasets import TRIALS
from ..observation_masks import STAGES

def labels(folder):
    truth=json.loads((folder/"truth.json").read_text())
    if sorted((r["trial"],r["tick"]) for r in truth)!=[(i,t) for i in TRIALS for t in range(5)]:
        raise ValueError("incomplete injection log")
    result={}
    for r in truth:
        label=r["cause"]
        if result.setdefault(r["trial"],label)!=label or (r["extra_mm"]>0)!=(label=="compute"):
            raise ValueError("inconsistent injection log")
    for i in range(1,21,4):
        if set(result[t] for t in range(i,i+4))!={*STAGES,"healthy"}:
            raise ValueError("unbalanced block")
    return result



