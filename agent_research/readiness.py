"""Predict whether a follow-up sample can still start on the targeted segment."""
from collections import deque
from .evidence import valid


class Readiness:
    def __init__(self,grace_steps=4):
        if type(grace_steps)!=int or grace_steps<1:
            raise ValueError('expected positive grace period')
        self.grace_steps=grace_steps
        self.history={k:deque(maxlen=24) for k in ('early','close','late','global')}

    def predict(self,step_ms,elapsed_ms):
        if not valid(step_ms) or not step_ms or not valid(elapsed_ms):raise ValueError('invalid time')
        fraction=elapsed_ms/(self.grace_steps*step_ms)
        band='early' if fraction<.65 else 'close' if fraction<1. else 'late'
        def estimate(k):
            # One unit of prior mass, centered at the smoothed pilot result.
            return (sum(self.history[k])+10.5/11)/(1+len(self.history[k]))
        return dict(band=band,elapsed_ms=elapsed_ms,step_ms=step_ms,
                    p=estimate(band),pooled=estimate('global'),static=10.5/11)

    def record(self,ticket,status):
        if status not in ('ok','unavailable','error','timeout'):
            raise ValueError('only record attempted samples')
        self.history[ticket['band']].append(status=='ok')
        self.history['global'].append(status=='ok')
