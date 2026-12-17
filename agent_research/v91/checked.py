"""Read-only consistency check for reporting. Never selects or issues a tool."""
from . import Investigator as Planner
from ..v9.sql import Resident, investigate

def validate(prediction, recent):
    """The model may still plan while evidence about the regime is ambiguous."""
    regime=prediction['regime']
    reason=None
    if regime in ('persistent','reversal'):
        if len(recent)<2:
            reason='insufficient_directional_feedback'
        elif (recent[-2][0]==recent[-1][0])!=(regime=='persistent'):
            reason='recent_contradiction'
    return dict(prediction,raw_regime=regime,regime='uncertain' if reason else regime,
                regime_check=reason)

class Investigator(Planner):
    def plan(self,**limits):
        plan=super().plan(**limits)
        plan['prediction']=validate(plan['prediction'],self.model.track)
        return plan
