"""Plan bounded follow-up on an MCP window. No task metadata or fault labels."""
from time import monotonic
from ..evidence import STAGES,COST,FIELDS
from .verify import check,pair


def investigate(planner,first,reference,read,budget=6,deadline_ms=5000):
    if type(budget)!=int or budget<0 or not 0<deadline_ms<=60000:
        raise ValueError('invalid budget or deadline')
    start=monotonic()
    base=check(first,reference)
    flags=dict(peer=True)
    pending=list(STAGES)
    events=[]
    left=budget
    def finish(answer,reason):
        return dict(answer=answer,reason=reason,events=events,cost=budget-left,remaining=left)
    if base['late'] is None:
        return finish(base,base['reason'])
    # Cover all unmeasured stages before claiming a complete multi-stage answer.
    timers={}
    sampled=None
    while pending:
        pick,menu=planner.choose(flags,pending,left)
        if not pick: break
        if 1000*(monotonic()-start)>=deadline_ms:
            return finish(base,'deadline')
        left-=COST[pick]
        try:
            status,rows=read(pick)
        except (TimeoutError,OSError):
            status,rows='timeout',[]
        except (RuntimeError,ValueError,KeyError):
            status,rows='invalid',[]
        events.append(dict(action=pick,utility=menu,status=status,remaining=left))
        if 1000*(monotonic()-start)>=deadline_ms:
            return finish(base,'deadline')
        flags[pick]=True if status=='ok' else status
        if status!='ok': continue
        try:
            if pick=='sample':
                sampled=rows
            else:
                for field in FIELDS[pick]:
                    pair(rows,field+'_ms')
                if {(r['segment'],r['tick'],r['rank'],r['captured']) for r in rows}!={
                      (r['segment'],r['tick'],r['rank'],r['captured']) for r in first}:
                    return finish(base,'wrong_cut')
                for r in rows:
                    timers.setdefault((r['rank'],r['tick']),{}).update(
                        {k+'_ms':r[k+'_ms'] for k in FIELDS[pick]})
        except (TypeError,KeyError,ValueError,OverflowError):
            return finish(base,'invalid')
        pending=[s for s in pending if s not in FIELDS[pick]]
    if pending:
        return finish(base,'incomplete')
    timer_rows=None
    if timers:
        combined=[dict(x,**timers[x['rank'],x['tick']]) for x in first]
        if all(flags.get(a) is True for a in ('phases','submit')):
            timer_rows=combined
    decision=check(first,reference,timers=timer_rows,samples=sampled)
    if sampled is not None and timers and timer_rows is None and decision['reason']=='supported':
        k=base['late']
        for a in ('phases','submit'):
            if flags.get(a) is True:
                for s in FIELDS[a]:
                    v=pair(combined,s+'_ms')
                    if (v[k]-v[1-k]>=25)!=(s in decision['stages']):
                        return finish(base,'conflict')
    return finish(decision,decision['reason'])
