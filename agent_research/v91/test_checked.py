from pathlib import Path
import unittest,json
from .checked import Investigator,validate
from . import Investigator as Planner

class Checks(unittest.TestCase):
    def test_contradiction(self):
        for regime in ('persistent','reversal'):
            p=dict(regime=regime)
            self.assertEqual(validate(p,[])['regime'],'uncertain')
            for i in (0,1):
                for j in (0,1):
                    r=validate(p,[(i,True),(j,False)])
                    self.assertEqual(r['regime']==regime,(i==j)==(regime=='persistent'))
                    self.assertEqual(r['raw_regime'],regime)
        for k in ('random','uncertain'):
            self.assertEqual(validate(dict(regime=k),[])['regime'],k)

    def test_same_actions(self):
        import random
        rng=random.Random(6)
        opts=dict(max_loss=.75,step_ms=60.,deadline_ms=1600.,timer_ms=600.,followup_weight=0.)
        p=json.loads(Path('runs/q9/profile.json').read_text())
        a,b=Planner(p,scope='a'),Investigator(p,scope='a')
        for _ in range(100):
            x,y=a.plan(**opts),b.plan(**opts)
            u,v=x.pop('prediction'),y.pop('prediction')
            self.assertEqual(x,y)
            self.assertEqual(v['raw_regime'],u['regime'])
            self.assertEqual(u['weights'],v['weights'])
            events=[dict(action=x['forecast'],status=rng.choice(['ok','ok','timeout','expired']))]
            a.observe(events)
            b.observe(events)
