"""Adaptive reliability with a resident-SQL investigation option."""
from ..v7.coordinated import Coordinated
from .reliability import Reliability

class Investigator(Coordinated):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.model=Reliability()

    def observe(self,events):
        self.model.observe(events)

    def chance(self,route):
        if not self.use_history:
            return .66
        return self.model.forecast()[route]

    def plan(self,**limits):
        plan=super().plan(**limits)
        return dict(plan,prediction=self.model.forecast())
