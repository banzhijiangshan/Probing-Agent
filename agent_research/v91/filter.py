"""A two-window prediction can challenge the long history, never edit it."""
from ..v8.reliability import Reliability
from ..v9.switching import outcomes

class Guard(Reliability):
    def __init__(self):
        super().__init__()
        self.gap=self.doubt=0
        self.track=[]
        self.stable=0.
        self.total=0

    def observe(self,events):
        seen=outcomes(events)
        before=super().forecast()
        super().observe([dict(action=('fused','retain')[i],status='ok' if v else 'timeout')
                         for i,v in seen.items()])
        self.doubt=max(0,self.doubt-1)
        if not seen:
            self.track=[]
            self.gap+=1
            if self.gap>=10:
                # Preserve lifetime count separately from the fresh filter's warmup.
                observed=self.total
                self.__init__()
                self.total=observed
                self.gap=10
            return
        self.gap=0
        self.total+=1
        if len(seen)==2 and len(set(seen.values()))==1:
            self.track=[]
            return
        k=next(iter(seen))
        winner=k if seen[k] else 1-k
        missed=not all(seen.values())
        self.track=(self.track+[(winner,missed)])[-2:]
        self.stable=before['weights']['persistent']
        if missed and before[('live','slot')[1-winner]]>.75:
            self.doubt=2

    def forecast(self):
        p=super().forecast()
        p['observed_windows']=self.total
        p['challenger']=False
        if self.gap or (self.doubt and p['regime']!='random'):
            p['regime']='uncertain'
        if len(self.track)>=2:
            x,y=self.track[-2:]
            # In both constant and alternating segments the next preferred
            # route matches the one from two windows back. A success alone
            # cannot disambiguate joint availability, so require a miss.
            target=('live','slot')[x[0]]
            alt=('slot','live')[x[0]]
            if self.n>=5 and self.stable<.6 and (x[1] or y[1]) and p[target]<p[alt]+.08:
                p['challenger']=True
                w=.18
                p[target]=(1-w)*p[target]+w*.85
                p[alt]=(1-w)*p[alt]+w*.25
                p['joint_down']=(1-w)*p['joint_down']+w*.01
        return dict(p,censored=self.gap,recheck=self.doubt)
