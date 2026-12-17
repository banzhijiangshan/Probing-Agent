"""Opt in to the measured activation constraint without changing the frozen planner."""
from copy import copy
from time import monotonic
from .v3 import Policy


def bind(policy,readiness,step_ms,start,clock=monotonic):
    """Bind one decision window. Use start just before the first symptom read."""
    if not isinstance(policy,Policy):
        raise TypeError('expected a V3 policy')
    bound=copy(policy)
    def chance(action,history):
        p=policy.chance(action,history)
        if action!='sample':return p
        ticket=readiness.predict(step_ms,(clock()-start)*1000)
        # Both source availability and timely activation are necessary. Do not
        # multiply the rates: a late activation may already be a recorded failure.
        return min(p,ticket['p'])
    bound.chance=chance
    return bound
