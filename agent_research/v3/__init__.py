"""Run only read callbacks, charging every attempted action."""
from time import monotonic
from .policy import Policy,TOOLS
from ..v21 import aligned
from ..v2.verify import check,pair
from ..evidence import COST,FIELDS,valid


def investigate(policy,first,reference,read,budget=6,*,max_loss=3.,deadline_ms=2500,clock=monotonic):
    if type(budget)!=int or budget<0 or not valid(max_loss) or not valid(deadline_ms):
        raise ValueError('invalid limits')
    start=clock()
    events=[]
    seen={}
    observed={}
    left=budget
    loss=0.
    base=check(first,reference)
    k=base['late']
    def done(reason,answer=None):
        return dict(reason=reason,answer=answer or base,events=events,
                    cost=budget-left,remaining=left,estimated_loss=loss)
    if k is None:
        return done(base['reason'])
    by_id=lambda r:(r['rank'],r['tick'],r['segment'],r['captured'])
    try:
        cut={by_id(r):dict(r) for r in first}
        if len(cut)!=12:return done('invalid')
        while len(seen)<len(TOOLS):
            ms=deadline_ms-(clock()-start)*1000
            a,menu=policy.plan(seen,observed,left,ms,max_loss-loss)
            if not a:return done('limits_or_low_value')
            if (clock()-start)*1000+policy.ms[a]>deadline_ms:return done('deadline')
            left-=COST[a]
            loss+=policy.loss[a]
            try: status,rows=read(a)
            except TimeoutError: status,rows='timeout',[]
            except (OSError,RuntimeError,KeyError,ValueError): status,rows='error',[]
            events.append(dict(action=a,menu=menu,status=status,remaining=left))
            if (clock()-start)*1000>=deadline_ms:return done('deadline')
            seen[a]=status=='ok'
            if status!='ok':continue
            if a=='sample':
                d=check(first,reference,samples=rows)
                if d['reason']=='supported':
                    if any((s in d['stages'])!=present for s,present in observed.items()):
                        return done('conflict')
                    return done('sampled',d)
                if d['reason']=='conflict':return done('conflict')
                # Failed recurrence says nothing about the original cut.
                continue
            if len(rows)!=12 or set(map(by_id,rows))!=set(cut):return done('wrong_cut')
            for s in FIELDS[a]:
                v=pair(rows,s+'_ms')
                observed[s]=v[k]-v[1-k]>=25
                for r in rows:cut[by_id(r)][s+'_ms']=r[s+'_ms']
            # A second delayed phase must not be concealed by a loose median test.
            if len(observed)==3:
                d=check(first,reference,timers=list(cut.values()))
                return done(d['reason'],d)
            direct=aligned(first,rows,FIELDS[a],k)
            if direct:
                return done('aligned_partial',dict(base,stages=direct+base['stages'],reason='aligned_partial'))
        return done('insufficient')
    except (ValueError,KeyError,TypeError,OverflowError,IndexError):
        return done('invalid')
