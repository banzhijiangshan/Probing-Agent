from ..memory.knowledge import lookup
from ..reasoning.reasoner import support
from ..reasoning.evidence import evidence
from ..tools.registry import NAMES

def finish(s,answer,reason):
    supported="abstain" if reason in ("stale","incomplete_membership_or_samples") else support(s)
    accepted=answer==supported and answer!="abstain"
    verdict=answer if accepted else "abstain"
    if answer!=supported and answer!="abstain":
        reason="unsupported"
    s.update(status="done",result=dict(raw=answer,verified=verdict,support=supported,
             reason=reason,title=NAMES[verdict],cost=s["budget"]-s["remaining"],
             used=[a for a,r in evidence(s).items() if r["status"]=="ok"],
             missing={a:r["status"] for a,r in evidence(s).items() if r["status"]!="ok"},
             advice=lookup(verdict)))



    if reason in ("stale","incomplete_membership_or_samples"):
        s["analysis"]["uncertainty"]="missing_evidence"
        for h in s["analysis"]["hypotheses"]:
            h.update(status="unresolved",observations=[],against=[])
    if reason=="stale":
        s["result"].update(used=[],missing={"window":"stale"})

