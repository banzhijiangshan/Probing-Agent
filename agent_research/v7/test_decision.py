import json,unittest
from pathlib import Path
from . import Investigator
from ..v6.evidence import ScopedEvent
from ..v6.policy import DIRECT
class Decisions(unittest.TestCase):
    def setUp(self):
        self.profile=json.loads(Path('runs/q9/profile.json').read_text())
        self.a=Investigator(self.profile,scope='test')
    def plan(self,ttl=700):
        return self.a.plan(timer_ms=ttl,deadline_ms=2300,step_ms=60,max_loss=1.5)
    def pick(self,budget=1.5,ttl=700):
        return self.a.propose(ScopedEvent(2,[]),set(DIRECT),{},0.,ttl,2300.,budget,100/960)[0]
    def test_expiry(self):
        self.assertTrue(self.plan(5)['eager'])
        self.assertEqual(self.pick(ttl=5),'retain')
    def test_burst(self):
        self.assertFalse(self.plan()['eager'])
        self.assertEqual(self.pick(),'fused')
        self.a.observe([dict(action='fused',status='timeout')])
        self.assertTrue(self.plan()['eager'])
        self.assertEqual(self.pick(.75),'retain')
        self.a.observe([dict(action='retain',status='unavailable')])
        self.assertEqual(self.pick(.75),'fused')
    def test_forget(self):
        self.a.observe([dict(action='fused',status='timeout')])
        for _ in range(8):self.a.observe([])
        self.assertFalse(self.plan()['eager'])
    def test_limits(self):
        self.assertIsNone(self.pick(.01))
        with self.assertRaises(ValueError):self.plan(float('nan'))
    def test_nohistory(self):
        self.a.use_history=False
        self.a.observe([dict(action='fused',status='timeout')])
        self.assertFalse(self.plan()['eager'])
    def test_operating_modes(self):
        self.a.publish='always'
        self.assertTrue(self.plan()['eager'])
        self.a.publish='lazy'
        self.assertFalse(self.plan(5)['eager'])

    def test_charge(self):
        for _ in range(5):
            self.a.charge_publication(eager=False,saved=False,per_rank_ms=[.3,.4])
        self.assertTrue(self.plan()['eager'])
        with self.assertRaises(ValueError):
            self.a.charge_publication(eager=True,saved=True,per_rank_ms=[1,float('nan')])
    def test_no_stale_delay(self):
        self.a.deferred.extend([99.]*12)
        self.assertTrue(self.plan(5)['eager'])
        self.assertEqual(self.pick(ttl=5),'retain')
