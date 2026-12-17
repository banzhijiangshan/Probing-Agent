"""V9.2.1. Blend a clean and a noise-trained estimator. Routing stays frozen."""
import json
from pathlib import Path
from . import Investigator as Previous,Resident,investigate
from .mechanism import infer

class Investigator(Previous):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.noisy=json.loads(Path(__file__).with_name('robust.json').read_text())
        if len(self.noisy)!=2:raise ValueError('invalid calibration')

    def plan(self,**limits):
        plan=super().plan(**limits)
        pred=plan['prediction']
        hist=self.history
        robust=infer(hist,self.noisy,pred)
        scores={k:.65*robust[k]+.35*base for k,base in pred['mechanism_scores'].items()}
        # Compensate for the loss of random-mode recall on short streaks.
        scores['random']*=1.15
        mass=sum(scores.values())
        scores={k:v/mass for k,v in scores.items()}
        label=max(scores,key=scores.get)
        ready=(self.failure_ttl and sum(bool(x) for x in hist[-7:])>=4
               and hist[-1] and (len(hist[-1])==1 or len(set(hist[-1].values()))==2))
        pred.update(clean_regime=pred['regime'],mechanism_scores=scores,
                    regime=label if ready and scores[label]>=.58 else 'uncertain')
        return plan
