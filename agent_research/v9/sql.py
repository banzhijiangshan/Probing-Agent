"""Update history once, after checking the whole delivery including the anchor."""
from ..v8.sql import Resident, investigate as _read

class _Pending:
    """Delegate execution to the immutable V8 implementation, defer learning."""
    def __init__(self,agent):
        self.scope=agent.scope
        self.times=agent.times
        self.pin_times=agent.pin_times
        self.deferred=agent.deferred
        self.price=agent.price

    def observe(self,events):
        pass

def investigate(engine,source,reference,*,plan,store=None,**limits):
    if source.segment<=engine.last_segment:
        raise ValueError('replayed or out-of-order segment')
    if plan['revision']!=engine.revision or plan['job']!=engine.scope:
        raise ValueError('stale plan or wrong job')
    d=_read(_Pending(engine),source,reference,plan=plan,store=store,**limits)
    # A successful pin is insufficient if the live anchor was lost or invalid.
    events=[]
    for e in d['events']:
        if e['status']=='ok' and (d['reason'] in ('invalid_evidence','observer_exposure','deadline')
                or d['missing'] or (e['action']=='retain' and not d['retention']['used'])):
            continue
        events.append(e)
    engine.observe(events)
    engine.last_segment=source.segment
    return d
