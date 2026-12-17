from ..tools.registry import PROFILES
from .evidence import valid,availability
from .hypothesis import update
from ..verifier.uncertainty import uncertainty
from ..core.budget import affordable


def support(state):
    return PROFILES[state["source"]].assess(state)


def reason(state):
    profile=PROFILES[state["source"]]
    statuses=availability(state,profile.costs)
    seen=[k for k,v in statuses.items() if v!="unqueried"]
    options=affordable(profile.costs,seen,state["remaining"])
    verdict=support(state)
    hypotheses=update(profile.ends,verdict,valid(state))
    category=uncertainty(verdict,statuses,options)
    if any(h["status"]=="conflict" for h in hypotheses):
        category="conflict"
    return dict(hypotheses=hypotheses,evidence_status=statuses,uncertainty=category)

