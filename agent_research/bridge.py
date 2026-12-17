"""Expose an immutable cut of Agent Next's validated steps through the read contract."""
from statistics import median
from agent.config import CONF
from agent.verifier.completeness import Incomplete
from agent_next.scale import align
from .evidence import STAGES, valid


def window(observer, *, sample_period_ms=None):
    """Read once. Initial acquisition is outside the simulated investigation budget."""
    if observer.expected!=2:
        raise Incomplete('requires a two-rank observer')
    observer.check()
    frames=align(observer.read('steps'),2)[-5:]
    observer.check()
    now=observer.now()
    if len(frames)!=5 or any(not -1<=now-row['captured']<=CONF['window_s']
                            for step in frames for row in step.values()):
        raise Incomplete('requires five fresh steps on both ranks')

    def med(rank,field):
        return round(median(g[rank][field] for g in frames),3)
    wait=40*int((med(0,'ar_ms')+20)//40)
    initial=dict(rank=0,steps=5,resolution_ms=40,allreduce_ms_rounded=wait)
    prep=median(sum(g[1][k+'_ms'] for k in STAGES) for g in frames)
    data=dict(peer=dict(prep_ms=round(prep,3),ar_ms=med(1,'ar_ms')),
              phases=dict(fetch_ms=med(1,'fetch_ms'),compute_ms=med(1,'compute_ms')),
              submit=dict(dispatch_ms=med(1,'dispatch_ms')))
    if sample_period_ms==2 and all(valid(g[1].get(k+'_hits')) for g in frames for k in STAGES):
        data['sample']=dict(period_ms=2,hits={k:med(1,k+'_hits') for k in STAGES})

    def read(action):
        from copy import deepcopy
        if action not in data:
            return dict(status='unavailable')
        return dict(status='ok',rank=1,data=deepcopy(data[action]))
    return initial,read
