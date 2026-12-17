"""V9 uses the V8 tools, verifier and budgets with a job-local transition filter."""
from ..v8 import Investigator as Previous
from .switching import Filter

class Investigator(Previous):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.model=Filter()
        self.last_segment=0
        self.revision=0

    def observe(self,events):
        super().observe(events)
        self.revision+=1

    def plan(self,**limits):
        return dict(super().plan(**limits),job=self.scope,revision=self.revision)
