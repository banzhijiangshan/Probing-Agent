"""Cross-check V9.2.1 against the frozen filter before asserting regularity."""
from .robust import Investigator as Previous,Resident,investigate

def check(p,ready):
    label=p['regime']
    score=p['mechanism_scores']
    prior=p['weights']['random']
    if label in ('persistent','reversal'):
        # A run of successes on the chosen path is weak evidence against random loss.
        if ((p['prior_regime']=='random' and score[label]<.75)
                or (prior>.45 and score[label]<.66)):
            return 'uncertain'
    elif (ready and label=='uncertain' and p['prior_regime']=='random'
          and prior>=.70 and score['random']>=.52):
        return 'random'
    return label

class Investigator(Previous):
    def plan(self,**limits):
        plan=super().plan(**limits)
        p=plan['prediction']
        hist=self.history
        ready=(self.failure_ttl and sum(bool(x) for x in hist[-7:])>=4 and hist[-1]
               and (len(hist[-1])==1 or len(set(hist[-1].values()))==2))
        p.update(unchecked_regime=p['regime'],regime=check(p,ready))
        return plan
