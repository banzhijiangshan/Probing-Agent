"""Finite action orderings for evidence with two different expiration times."""
from collections import deque
from statistics import mean,median
from ..evidence import valid


class Planner:
    def __init__(self,profile,policy='dynamic'):
        if policy not in ('dynamic','timers_first','reserve_first'):
            raise ValueError('unknown ordering')
        self.policy=policy
        self.loss=profile['loss']
        self.prior=profile['sample_prior']
        self.latency=deque(profile['durations']['timers'],maxlen=24)
        self.arm_ms=median(profile['durations']['arm'])
        if (not self.latency or any(not valid(v) for v in (*self.latency,self.arm_ms,self.prior))
            or self.prior>1 or any(not valid(self.loss[a]) for a in ('inspect','reserve','audit'))):
            raise ValueError('invalid cost profile')
        self.timers=deque(maxlen=16)
        self.recurrence=deque(maxlen=16)

    def observe(self,events):
        # A lease expiration updates elapsed time, not the intrinsic availability
        # of the timer source. A cancellation is not a failed measurement.
        for e in events:
            if e['action']=='timers':
                if e['status'] in ('ok','partial','expired') and e['ms']>0:
                    self.latency.append(e['ms'])
                if e['status']!='expired':
                    self.timers.append(int(e['usable']))
            elif e['action']=='collect':
                self.recurrence.append(int(e['usable']))

    def menu(self,now,step,guard,limits):
        arm_ms,timer_ms,deadline_ms,max_loss=limits
        # Upper-quartile paired increases in elapsed time over a 16-step interval.
        def loss(name):
            return 100*self.loss[name]/(16*step)
        q=loss('inspect')
        c=loss('reserve')
        s=max(q+c,loss('audit'))
        # Charge up to the observed full path even if we expect to cancel.
        timer_end=min(timer_ms,deadline_ms)
        admission=min(arm_ms,guard)
        p=(3+sum(self.timers))/(4+len(self.timers))
        hit=(3*self.prior+sum(self.recurrence))/(3+len(self.recurrence))
        finish=max(now,10*step)+median(self.latency)
        sample_ok=(now+self.arm_ms<admission and finish<deadline_ms and s<=max_loss)
        timer_ok=(now<timer_end and q<=max_loss)
        menu={}
        def evaluate(name,can_time,can_sample,reserve):
            benefit=cost=delay=proof=fallback=0.
            for t in self.latency:
                wait=(t if can_time else 0.)+(self.arm_ms if reserve else 0.)
                direct=p if can_time and now+wait<timer_end else 0.
                timely=reserve or now+wait+self.arm_ms<admission
                extra=(1-direct) if can_sample and timely else 0.
                proof+=direct
                fallback+=extra*hit
                benefit+=direct+.60*extra*hit
                delay+=wait+extra*max(0.,finish-now-wait)
                cost+=extra*s+(1-extra)*((q+c) if reserve else q)
            n=len(self.latency)
            value=(benefit-.00012*delay-.035*cost)/n
            menu[name]=dict(value=round(value,6),direct=proof/n,provisional=fallback/n,
                            predicted_loss=cost/n,predicted_ms=delay/n)
        if timer_ok and now+min(self.latency)<timer_end:
            evaluate('timers',True,False,False)
            if sample_ok:
                evaluate('timers_first',True,True,False)
                evaluate('reserve_first',True,True,True)
        if sample_ok:
            evaluate('sample',False,True,True)
        return menu,dict(arm_by=admission,timer_by=timer_end,finish=finish,
                         full_loss=s,timer_loss=q,p_timer=p,p_recur=hit)

    def choose(self,menu):
        if self.policy!='dynamic':
            return next((k for k in (self.policy,'timers','sample') if k in menu),None)
        return max((k for k,v in menu.items() if v['value']>0),
                   key=lambda k:menu[k]['value'],default=None)
