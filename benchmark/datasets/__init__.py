from statistics import median
from math import isfinite
from ..observation_masks import STAGES
import json
TRIALS=range(1,21)

def summarize(rows):
    if sorted((r["rank"],r["tick"]) for r in rows)!=[(i,j) for i in (0,1) for j in range(5)]:
        raise ValueError("expected five synchronized steps from each rank")
    def med(rank,field):
        values=[r[field] for r in rows if r["rank"]==rank]
        if any(not isfinite(v) or v<0 for v in values):
            raise ValueError("invalid measurement")
        return round(median(values),3)
    shared=med(0,"ar_ms")
    rank1=[r for r in rows if r["rank"]==1]
    data={k:med(1,k+"_ms") for k in STAGES}
    data["ar"]=med(1,"ar_ms")
    data["prep"]=round(median(sum(r[k+"_ms"] for k in STAGES) for r in rank1),3)
    hits={k:med(1,k+"_hits") for k in STAGES}
    return dict(rank0_ms=shared,rank1=data,hits=hits)


def windows(folder):
    rows=json.loads((folder/"timings.json").read_text())
    if len(rows)!=200:
        raise ValueError("expected exactly 200 records")
    return {i:summarize([r for r in rows if r["trial"]==i]) for i in TRIALS}



