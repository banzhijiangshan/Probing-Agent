"""Retain measured stages on partial reads and allow independent confirmation."""
from time import monotonic
from .v2.session import investigate as collect
from .v2.verify import check,pair
from .evidence import COST,FIELDS


def aligned(first,rows,fields,k):
    def index(x):
        return {(r['segment'],r['tick'],r['rank'],r['captured']):r for r in x}
    if not fields or set(index(first))!=set(index(rows)):
        return []
    votes={}
    for s in fields:
        v=pair(rows,s+'_ms')
        if v[k]-v[1-k]>=25:
            votes[s]=v[k]-v[1-k]
    if not votes:
        return []
    observed={(r['tick'],r['rank']):r for r in rows}
    waits={(r['tick'],r['rank']):r['ar_ms'] for r in first}
    count=0
    for i in range(6):
        delta=waits[i,1-k]-waits[i,k]
        excess=[observed[i,k][s+'_ms']-observed[i,1-k][s+'_ms'] for s in votes]
        if delta>=25 and min(excess)>=25 and abs(sum(excess)-delta)<=max(10,.15*delta):
            count+=1
    return list(votes) if count>=5 else []


def investigate(planner,first,reference,read,budget=6,deadline_ms=5000,*,require_independent=False):
    start=monotonic()
    seen={}
    def record(a):
        result=read(a)
        if result[0]=='ok':seen[a]=result[1]
        return result
    run=collect(planner,first,reference,record,budget,deadline_ms)
    d=run['answer']
    k=d['late']
    run['complete']=run['reason'] in ('supported','quiet','shared_wait')
    if k is None or run['reason'] not in ('incomplete','supported'):
        return run
    if require_independent:
        # A profile for sources with known measurement-integrity problems.
        # Never silently treat a single observation source as corroborated.
        base=check(first,reference)
        run.update(answer=base,reason='uncorroborated',complete=False)
        for a in ('phases','submit','sample'):
            if a in seen: continue
            if any(e['action']==a for e in run['events']) or run['remaining']<COST[a]:
                return run
            if (monotonic()-start)*1000>=deadline_ms:
                run['reason']='deadline'
                return run
            run['cost']+=COST[a]
            run['remaining']-=COST[a]
            try:
                status,_=record(a)
            except (OSError,RuntimeError,ValueError,KeyError):
                status='unavailable'
            if (monotonic()-start)*1000>=deadline_ms:status='deadline'
            run['events'].append(dict(action=a,status=status,remaining=run['remaining'],purpose='verify'))
            if status!='ok':return run
        try:
            timers=[dict(r) for r in first]
            for a in ('phases','submit'):
                index={(r['segment'],r['tick'],r['rank'],r['captured']):r for r in seen[a]}
                if len(index)!=12 or len(seen[a])!=12: return run
                for x in timers:
                    obs=index[x['segment'],x['tick'],x['rank'],x['captured']]
                    for s in FIELDS[a]:x[s+'_ms']=obs[s+'_ms']
            result=check(first,reference,timers=timers,samples=seen['sample'])
            run.update(answer=result,reason=result['reason'],complete=result['reason']=='supported')
        except (ValueError,KeyError,TypeError,IndexError):
            run['reason']='invalid'
    elif run['reason']=='incomplete':
        for a in ('phases','submit'):
            if a in seen:
                stages=aligned(first,seen[a],FIELDS[a],k)
                if stages:
                    run['reason']='aligned_partial'
                    d.update(stages=stages+d['stages'],reason='aligned_partial')
    return run
