from ..reasoning.evidence import valid,evidence
from .consistency import late_rank,phase_signals


def timing(s):
    if not s["initial"] or "rank0_collective_ms" not in s["initial"]:
        return "abstain"
    wait=valid(s).get("wait")
    if wait and [row[0] for row in wait]!=s["initial"]["rank0_collective_ms"]:
        return "abstain"
    return late_rank(evidence(s))


def stages(s):
    data=valid(s)
    peer=data.get("peer")
    signals=phase_signals(data)
    if s["initial"]["allreduce_ms_rounded"]<40:
        if not signals and peer and max(peer["prep_ms"],peer["ar_ms"])<10:
            return "healthy"
        return "abstain"
    if peer and (peer["prep_ms"]<40 or peer["ar_ms"]>=20):
        return "abstain"
    if len(signals)!=1:
        return "abstain"
    name=next(iter(signals))
    for action in ("phases","submit"):
        if data.get(action,{}).get(name+"_ms",40)<40:
            return "abstain"
    return name


def health(s):
    info=valid(s).get("overview")
    if not info:
        return "abstain"
    if info["findings"] or str(info["status"]).lower() in ("warning","warn","critical","error"):
        return "review"
    return "clear" if str(info["status"]).lower() in ("ok","pass","healthy") else "abstain"

