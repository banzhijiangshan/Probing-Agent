"""Time-aware read-only investigation with a cancellable sampling reservation."""
from statistics import median
from .planner import Planner
from ..evidence import STAGES,valid
from ..v2.verify import check,pair
from ..v21 import aligned


def timer_evidence(first,ref,rows,base):
    """Return verified direct evidence and the subset of usable fields."""
    def key(x):
        return x['rank'],x['tick'],x['segment'],x['captured']
    if len(rows)!=12 or {key(x):x['ar_ms'] for x in first}!={key(x):x['ar_ms'] for x in rows}:
        raise ValueError('mismatched cut')
    known={}
    k=base['late']
    for s in STAGES:
        if all(valid(x.get(s+'_ms')) for x in rows):
            v=pair(rows,s+'_ms')
            known[s]=v[k]-v[1-k]>=25
    if len(known)==3:
        d=check(first,ref,timers=rows)
        if d['reason']=='supported':
            return d,known,'verified'
    elif known:
        proof=aligned(first,rows,list(known),k)
        if proof:
            return dict(base,reason='aligned_partial',stages=proof+base['stages']),known,'partial'
    return None,known,None


class Investigator(Planner):
    def run(self,first,reference,read,*,elapsed,arm_ms=200.,timer_ms=180.,
            deadline_ms=2300.,max_loss=2.5,grace_steps=4):
        limits=(arm_ms,timer_ms,deadline_ms,max_loss)
        if not all(map(valid,limits)) or type(grace_steps)!=int or grace_steps<=0:
            raise ValueError('invalid limits')
        base=check(first,reference)
        menu,forecast,events={},{},[]
        plan=None
        reserved=False
        def request(a):
            t=elapsed()
            try:
                status,rows=read(a)
            except TimeoutError:
                status,rows='timeout',[]
            except (RuntimeError,OSError,KeyError,ValueError,AssertionError):
                status,rows='error',[]
            end=elapsed()
            if a not in ('arm','cancel') and end>=deadline_ms:status='deadline'
            if a=='timers' and end>=timer_ms:status='expired'
            events.append(dict(action=a,status=status,at=t,ms=end-t,usable=False))
            return status,rows
        def stop(reason,level=None,answer=None):
            nonlocal reserved
            if reserved:
                request('cancel')
                reserved=False
            self.observe(events)
            return dict(plan=plan,menu=menu,forecast=forecast,events=events,reason=reason,
                        answer=answer or base,level=level or ('rank' if base['late'] is not None else 'unknown'))
        if elapsed()>=deadline_ms:
            return stop('deadline','unknown',dict(reason='deadline',stages=[],late=None,waiter=None))
        if base['late'] is None:
            return stop(base['reason'],'verified' if base['reason'] in ('quiet','shared_wait') else 'unknown')
        try:
            pair(first,'wall_ms')
            step=median(max(x['wall_ms'] for x in first if x['tick']==i) for i in range(6))
            if step<=0:raise ValueError('invalid step')
        except (KeyError,ValueError,TypeError,OverflowError):
            return stop('invalid_window')
        now=elapsed()
        menu,forecast=self.menu(now,step,grace_steps*step,limits)
        plan=self.choose(menu)
        if not plan:
            if now>=deadline_ms:return stop('deadline')
            if min(forecast['timer_loss'],forecast['full_loss'])>max_loss:return stop('loss_limit')
            return stop('no_feasible_gain')
        known={}
        def arm():
            if elapsed()+self.arm_ms>=forecast['arm_by']:return False
            status,_=request('arm')
            return status=='ok'
        try:
            if plan in ('reserve_first','sample'):
                reserved=arm()
            if plan!='sample' and elapsed()<forecast['timer_by']:
                status,rows=request('timers')
                if status=='ok' or (status=='partial' and rows):
                    d,known,level=timer_evidence(first,reference,rows,base)
                    if d is not None:
                        events[-1]['usable']=True
                        return stop(d['reason'],level,d)
            if elapsed()>=deadline_ms:return stop('deadline')
            if plan=='timers':return stop('timers_insufficient')
            if plan=='timers_first':reserved=arm()
            if not reserved:return stop('admission_closed')
            if max(elapsed(),10*step)+median(self.latency)>=deadline_ms:
                return stop('deadline')
            status,rows=request('collect')
            if status!='ok':return stop(status)
            reserved=False
            d=check(first,reference,samples=rows)
            if d['reason']!='supported':return stop(d['reason'])
            if any((s in d['stages'])!=v for s,v in known.items()):
                return stop('conflict')
            events[-1]['usable']=True
            # A recurrent delay of equal magnitude may come from a different stage.
            return stop('recurring_only','provisional',d)
        except (KeyError,TypeError,IndexError,ValueError,OverflowError):
            return stop('invalid_evidence')
        finally:
            if reserved:request('cancel')
