"""V7.1. Forecast using the same selector, and commit only the publication mode."""
from . import Investigator
from ..v6.evidence import ScopedEvent
from ..v6.policy import DIRECT
from statistics import median

class Coordinated(Investigator):
    def plan(self, *, selector=None, **limits):
        baseline=super().plan(**limits)
        policy=selector or self
        # Quote a prepared backup first. No event fields, current returns or labels.
        self.eager=True
        ttl,end=limits['timer_ms'],limits['deadline_ms']
        scale=100/(16*limits['step_ms'])
        pick,menu,_=policy.propose(ScopedEvent(1,[]),set(DIRECT),{},0.,ttl,end,
                                   limits['max_loss'],scale)
        backup=menu.get('retain')
        first=menu.get(pick)
        # A skipped slot is safe only if the paid first action precludes a second
        # path even on failure. For this mode remove the store at execution too.
        short=min(ttl,end)<=median(policy.times['fused'])+2*self.pending_ms
        single=(not short and pick=='fused' and backup is not None and
                first['cost']+backup['cost']>limits['max_loss'])
        # The first read can still expire between planning and execution.
        # If no affordable fallback exists, keep one full route under the cap.
        if single:
            mode='single'
        elif pick=='retain' or short or baseline['expected_lazy_ms']>=baseline['early_ms']:
            mode='early'
        else:
            mode='late'
        self.eager=mode=='early'
        return dict(baseline,eager=self.eager,mode=mode,forecast=pick,
                    pending_ms=self.pending_ms if mode=='late' else 0.,
                    current_only=limits.get('followup_weight',.25)==0)
