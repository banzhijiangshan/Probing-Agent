"""Adjudicate a single interior reversal without re-labelling it as noise."""
from ..v9.sql import Resident as Source, investigate as primary
from ..v5.evidence import index, STAGES
from ..v6.evidence import ScopedEvent
from ..v2.verify import pair

class Resident(Source):
    anchor=None

    def read(self,kind):
        self.anchor=super().read(kind)
        return self.anchor

def split(gaps,snapshot):
    """Directions relative to the window majority, not absolute rank IDs."""
    if len(gaps)!=6 or set(snapshot)!=set(STAGES):
        return None
    steps=[]
    for t,g in enumerate(gaps):
        sign=1 if g>0 else -1
        diffs={s:sign*snapshot[s]['delta_ms'][t] for s in STAGES}
        stages=[s for s,x in diffs.items() if x>=25]
        if (abs(g)<25 or not stages or any(abs(x)>10 and s not in stages for s,x in diffs.items())
                or abs(sum(diffs[s] for s in stages)-abs(g))>max(10.,.15*abs(g))):
            return None
        steps.append((sign,stages))
    return steps

def contradictions(d,rows,reference):
    """Catch a sixth strong residual even in an otherwise accepted window."""
    idx=index(rows,d['segment'])
    ref=min(pair(reference,'ar_ms'))
    shared='collective' in d['answer']['stages']
    bad=[]
    for t in range(6):
        a,b=[idx[k,t]['ar_ms'] for k in (0,1)]
        common=min(a,b)-ref
        conflict=(common>=18 if not shared else common<10)
        if d['answer']['late'] is None:
            conflict|=abs(a-b)>=25
        else:
            g=d['wait_gap_ms'][t]
            explained=sum(d['snapshot'][s]['delta_ms'][t] for s in STAGES if s in d['answer']['stages'])
            conflict|=max(abs(g),abs(explained))>=25 and abs(g-explained)>max(10.,.15*abs(g))
        if conflict:bad.append(t)
    return bad

def investigate(engine,source,reference,*,plan,ready=None,**limits):
    d=primary(engine,source,reference,plan=plan,**limits)
    rows=getattr(source,'anchor',None)
    if rows and d['level']=='verified':
        bad=contradictions(d,rows,reference)
        if bad:
            d.update(conflict=dict(status='unexplained',ticks=bad,primary=d['reason']),
                     level='unknown',reason='conflicting_steps',answer=dict(late=None,waiter=None,stages=[]))
        return d
    if d['reason'] not in ('unstable','mixed_direction','conflict') or d['missing']:
        return d
    c=d['conflict']=dict(status='unresolved',primary=d['reason'])
    steps=split(d['wait_gap_ms'],d['snapshot'])
    if not rows or not steps:return d
    turns=[i for i,(sign,_) in enumerate(steps) if sign<0]
    if len(turns)!=1 or turns[0] in (0,5) or any(s!=steps[0][1] for _,s in steps):
        return d
    x=index(rows,source.segment)
    a,b=pair(rows,'ar_ms')
    k=int(a>b)
    base=min(pair(reference,'ar_ms'))
    def common_wait(obs):
        return any(min(obs[i,t]['ar_ms'] for i in (0,1))-base>=18 for t in range(6))
    if common_wait(x):return d
    stages=steps[0][1]
    c.update(status='unconfirmed',dominant=dict(late=k,stages=stages),
             exception=dict(tick=turns[0],late=1-k,stages=stages))
    if ready is None:return d
    cost=engine.price('fused')*100/(16*limits['step_ms'])
    if cost+d['spent_pct']>limits['max_loss']:
        c.update(status='budget')
        return d
    end=limits['deadline_ms']
    seg=source.segment+1
    try:
        if not ready(seg,max(0.,end-source.elapsed())) or source.elapsed()>=end:
            c.update(status='unavailable')
            return d
        tail=Source(source.client,source.scope,seg,age=source.age)
        c.update(segment=seg,status='invalid')
        d['spent_pct']+=cost
        d['requests']+=1
        engine.last_segment=seg
        observed=tail.read('fused')
        if tail.elapsed()>=limits['timer_ms']:
            c.update(status='expired')
            return d
        y=index(observed,seg)
        if any(min(y[i,t]['captured'] for t in range(6))<max(x[i,t]['captured'] for t in range(6))
               for i in (0,1)):return d
        event=ScopedEvent(seg,reference)
        event.add(observed,STAGES)
        c.update(status='disagrees',wait_gap_ms=event.gap,snapshot=event.snapshot,late=event.base['late'])
        if (event.base['late']==k and not common_wait(y)
                and split(event.gap,event.snapshot)==[(1,stages)]*6):
            c.update(status='confirmed')
    except TimeoutError:
        c.update(status='timeout')
    except (ValueError,TypeError,IndexError,KeyError,OverflowError,RuntimeError,OSError):
        c.update(status='invalid')
    finally:
        d['elapsed_ms']=source.elapsed()
        d['over_time']=d['elapsed_ms']>=end
        if d['over_time']:c.update(status='deadline')
    if c['status']=='confirmed':
        d.update(level='verified',reason='confirmed_dominant',
                 answer=dict(late=k,waiter=1-k,stages=stages,scope='dominant_only',
                             exception=c['exception'],reason='confirmed_dominant'))
    return d
