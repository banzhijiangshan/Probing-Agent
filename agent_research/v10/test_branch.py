import unittest
from unittest.mock import Mock
from ..v8.test_resident import Stub
from .branch import Investigator,investigate,Resident
from pathlib import Path
import json

class Branch(unittest.TestCase):
    def setUp(self):
        self.cfg=dict(max_loss=.75,timer_ms=600.,deadline_ms=1600.,step_ms=60.,followup_weight=0.)
        self.agent=Investigator(json.loads(Path('runs/q9/profile.json').read_text()),scope='job')
        self.stub=Stub()
        self.ref=[dict(r,segment=1,ar_ms=1.) for r in self.stub.rows]
        self.slot=Mock(scope='job')
        self.slot.pin.return_value=('unavailable',0)
        self.src=Resident(self.stub,'job',2)

    def run_case(self):
        plan=self.agent.plan(**self.cfg)
        self.assertEqual(plan['forecast'],'retain')
        return investigate(self.agent,self.src,self.ref,plan=plan,store=self.slot,**self.cfg)

    def test_refund(self):
        d=self.run_case()
        self.assertEqual(d['level'],'verified')
        self.assertEqual([e['action'] for e in d['events']],['retain','fused'])
        self.assertAlmostEqual(d['spent_pct'],(2.874+3.906)/9.6)
        self.assertEqual(d['requests'],1)
        self.assertEqual(self.agent.revision,1)
        self.assertEqual(self.agent.history,[{0:1,1:0}])
        self.slot.pin.assert_called_once()
        self.slot.release.assert_called_once()

    def test_exhausted_credit(self):
        self.cfg.update(max_loss=.68)
        self.agent.routing='retain'
        d=self.run_case()
        self.assertEqual(d['level'],'rank')
        self.assertEqual(d['resolution']['stop'],'budget')
        self.assertEqual(d['events'][1]['action'],'summary')
        self.assertAlmostEqual(d['spent_pct'],2*2.874/9.6)

    def test_no_release_after_pin_success(self):
        self.slot.pin.return_value=('ok',32)
        self.slot.recover.return_value=self.stub.rows
        d=self.run_case()
        self.assertEqual(d['level'],'verified')
        self.assertTrue(d['retention']['used'])
        self.assertAlmostEqual(d['spent_pct'],2*2.874/9.6)
        self.slot.pin.assert_called_once()
        self.slot.release.assert_called_once()

    def test_budget_still_binds(self):
        self.cfg['max_loss']=.59
        p=self.agent.plan(**self.cfg)
        self.assertEqual(p['forecast'],'fused')
        self.assertEqual(p['mode'],'single')

    def test_same_deadline(self):
        def stall(*args):
            self.src.start-=2
            return 'unavailable',0
        self.slot.pin.side_effect=stall
        d=self.run_case()
        self.assertEqual(d['resolution']['stop'],'time')
        self.assertEqual(d['requests'],0)
        self.assertTrue(d['over_time'])

    def test_bad_reference(self):
        self.ref[0]['rank']=7
        d=self.run_case()
        self.assertEqual(d['resolution']['stop'],'invalid')
        self.slot.pin.assert_not_called()
