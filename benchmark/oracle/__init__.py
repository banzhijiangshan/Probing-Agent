"""Privileged, offline analysis. No access from the policy."""
from itertools import combinations
from ..observation_masks import COST,STAGES,observe
from ..environments import Episode


def enumerate_paths(seen,budget):
    yield ()
    for a,price in COST.items():
        if price<=budget and a not in seen:
            for tail in enumerate_paths(list(seen)+[a],budget-price):
                yield (a,)+tail


def signature(name,obs):
    # Equivalent evidence classes prevent treating small timing differences as labels.
    if obs['status']!='ok':
        return (obs['status'],)
    v=obs['data']
    if name=='peer':
        return ('ok',v['prep_ms']>=40,v['ar_ms']<20,max(v['prep_ms'],v['ar_ms'])<10)
    if name=='sample':
        return ('ok',)+tuple(k for k in STAGES if v['hits'][k]>=12)
    return ('ok',)+tuple(k for k in STAGES if v.get(k+'_ms',0)>=40)


def proves(initial,seen,label):
    slow=initial['allreduce_ms_rounded']>=40
    on=set()
    off=set()
    peer=None
    for a,x in seen.items():
        sig=signature(a,x)
        if sig[0]!='ok':
            continue
        if a=='peer':
            peer=sig[1:]
        else:
            on.update(sig[1:])
            if a!='sample':
                off.update(k for k in STAGES if k+'_ms' in x['data'] and k not in sig[1:])
    if label=='healthy':
        return not slow and not on and bool(peer and peer[2])
    return slow and on=={label} and label not in off and (peer is None or all(peer[:2]))


def analyze(summary,mask,label,budget,prefix=()):
    # Enumerate every legal continuation from the actual, charged prefix.
    ep=Episode(summary,mask,budget)
    seen=dict(ep.initial.get('visible',{}))
    for a in prefix:
        seen[a]=ep.step(a)
    _,all_obs=observe(summary,mask)
    paths=list(enumerate_paths(seen,ep.remaining))
    witnesses=[]
    for path in paths:
        if proves(ep.initial,{**seen,**{a:all_obs[a] for a in path}},label):
            witnesses.append((sum(COST[a] for a in path),path))
    best=min(witnesses,default=(None,()))
    if best[0] is not None:
        reason='supported' if best[0]==0 else 'reachable'
    elif proves(ep.initial,{**seen,**all_obs},label):
        reason='budget'
    else:
        reason='no_positive_proof'
    return dict(paths=len(paths),min_extra=best[0],witness=best[1],reason=reason)


def pairwise(data,truth,mask,budget):
    # Only compare different causes with an identical initial view.
    rows=[]
    for i,j in combinations(data,2):
        if truth[i]==truth[j]:
            continue
        left,x=observe(data[i],mask)
        right,y=observe(data[j],mask)
        if left!=right:
            continue
        distinct=[a for a in COST if signature(a,x[a])!=signature(a,y[a])]
        cheapest=min((COST[a] for a in distinct),default=None)
        rows.append(dict(i=i,j=j,actions=distinct,minimum=cheapest,
            distinguishable=cheapest is not None and cheapest<=budget,
            reason='indistinguishable' if not distinct else 'budget' if cheapest>budget else 'reachable'))
    return rows
