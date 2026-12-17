from . import test_robust
from .checked import Investigator,check

class Checked(test_robust.Robust):
    def setUp(self):
        super().setUp()
        self.agent=Investigator(self.profile,scope='job')

    def test_doubt(self):
        p=dict(regime='persistent',prior_regime='random',weights=dict(random=.74),
               mechanism_scores=dict(persistent=.64,random=.30,reversal=.06))
        self.assertEqual(check(p,True),'uncertain')
        p.update(regime='reversal',mechanism_scores=dict(reversal=.82,random=.15,persistent=.03))
        self.assertEqual(check(p,True),'reversal')

    def test_missing_cannot_agree(self):
        p=dict(regime='uncertain',prior_regime='random',weights=dict(random=.72),
               mechanism_scores=dict(persistent=.42,random=.53,reversal=.05))
        self.assertEqual(check(p,False),'uncertain')
        self.assertEqual(check(p,True),'random')
        p['weights']['random']=.65
        self.assertEqual(check(p,True),'uncertain')
