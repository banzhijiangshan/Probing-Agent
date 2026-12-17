"""Select the first evidence path and whether to pre-publish the backup."""
from collections import deque
from statistics import median
from math import isfinite
from ..v6 import Investigator as Prior

class Investigator(Prior):
    """Job-local planner. Only completed observations change the route belief."""
    def __init__(self, profile, *, scope, history=True, publish='auto'):
        super().__init__(profile,scope=scope)
        if publish not in ('auto','always','lazy'):
            raise ValueError('publish')
        self.use_history,self.publish=history,publish
        self.round=0
        self.last={}
        self.eager=True
        self.pending_ms=0.
        self.work={'early':deque([.18]*3,16),'poll':deque([.075]*3,16),'late':deque([.27]*3,16)}
        self.deferred=deque([],maxlen=16)

    def chance(self,route):
        # Rapid response within bursts, decay to the prior if the path was not retried.
        prior=.94 if route=='live' else .90
        if not self.use_history or route not in self.last:
            return prior
        epoch,ok=self.last[route]
        return prior+(.98*int(ok)+.06*int(not ok)-prior)*.50**(self.round-epoch)

    def plan(self,*,timer_ms,step_ms,deadline_ms,max_loss,**unused):
        if not all(isfinite(x) and x>0 for x in (timer_ms,step_ms,deadline_ms,max_loss)):
            raise ValueError('invalid limits')
        window=min(timer_ms,deadline_ms)
        direct=median(self.times['fused'])
        # The producer can service a late request only at a subsequent safe point.
        self.pending_ms=step_ms
        # Compare training-thread milliseconds, not calls. Polling alone is not free.
        early,poll,late=(median(self.work[k]) for k in ('early','poll','late'))
        reserve=self.chance('slot')-self.chance('live')>.08
        q=1. if reserve else 1.-self.chance('live')
        expected=poll*(1.-q)+late*q
        self.eager=(self.publish=='always' or (self.publish=='auto' and
            (window<=direct+2*step_ms or expected>=early)))
        return dict(eager=self.eager,live=self.chance('live'),slot=self.chance('slot'),
                    pending_ms=0. if self.eager else self.pending_ms,early_ms=early,expected_lazy_ms=expected)

    def charge_publication(self,*,eager,saved,per_rank_ms):
        if len(per_rank_ms)!=2 or not all(isfinite(v) and v>=0 for v in per_rank_ms):
            raise ValueError('publication times')
        self.work['early' if eager else 'late' if saved else 'poll'].append(max(per_rank_ms))

    def observe(self,events):
        self.round+=1
        for event in events:
            a,s=event['action'],event['status']
            if a in ('fused','phases','submit','retain') and s in ('ok','partial','unavailable','timeout'):
                self.last['slot' if a=='retain' else 'live']=(self.round,s in ('ok','partial'))

    def run(self,*args,**kwargs):
        # Deferred pins include a safe-point wait. Keep them out of the early-pin
        # predictor, otherwise a previous long wait can veto a fresh short lease.
        early=self.pin_times
        if not self.eager:
            self.pin_times=deque(self.deferred or [self.pending_ms],maxlen=16)
        try:
            d=super().run(*args,**kwargs)
            if not self.eager:
                self.deferred=self.pin_times
        finally:
            self.pin_times=early
        self.observe(d['events'])
        return d

    def propose(self,event,left,seen,now,ttl,end,budget,scale):
        default,menu,frontier=super().propose(event,left,seen,now,ttl,end,budget,scale)
        if event.first is not None:
            return default,menu,frontier
        # Compare complete paths, including a possible fallback. A failed live
        # projection makes another projection on the same channel less useful.
        choices={}
        for a in ('fused','retain'):
            m=menu.get(a)
            if not m or m['blocked']:
                continue
            pin=a=='retain'
            delay=m['delay_ms']+(self.pending_ms if pin and not self.eager else 0)
            p=self.chance('slot' if pin else 'live')
            if not pin and any(not s for s in seen.values()):
                p*=.2
            choices[a]=(p,delay,m['cost'])
        for a,(p,delay,cost) in choices.items():
            alt=choices.get('retain' if a=='fused' else 'fused')
            hit=p
            if alt and cost+alt[2]<=budget and now+delay+alt[1]<min(ttl,end):
                hit+=(1-p)*alt[0]
                cost+=(1-p)*alt[2]
                delay+=(1-p)*alt[1]
            menu[a]['route_score']=hit-.08*cost-.0005*delay
        pick=max(choices,key=lambda a:menu[a]['route_score'],default=default)
        return pick,menu,frontier
