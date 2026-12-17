"""Opt-in V9.2 with unchanged route decisions and scoped rechecks."""
from ..v91 import Investigator as Previous
from .conflict import Resident,investigate
from ..v9.switching import outcomes
from .mechanism import load_weights,report

class Investigator(Previous):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.history=[]
        self.failure_ttl=0
        self.weights=load_weights()

    def observe(self,events):
        events=list(events)
        super().observe(events)
        seen=outcomes(events)
        if self.model.gap>=10 or seen=={0:1,1:1}:
            self.history=[]
            self.failure_ttl=0
        else:
            self.history=(self.history+[seen])[-12:]
            self.failure_ttl=32 if 0 in seen.values() else max(0,self.failure_ttl-1)

    def plan(self,**limits):
        p=super().plan(**limits)
        return dict(p,prediction=report(p['prediction'],self.history,self.weights,self.failure_ttl>0))
