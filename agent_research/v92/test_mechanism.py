import unittest
from . import Investigator
from ..v91 import Investigator as Original
from .mechanism import features
import json
from pathlib import Path

class Mechanism(unittest.TestCase):
    def setUp(self):
        self.profile=json.loads(Path('runs/q9/profile.json').read_text())
        self.agent=Investigator(self.profile,scope='job')
        self.opts=dict(max_loss=.75,step_ms=60.,timer_ms=600.,deadline_ms=1600.,followup_weight=0.)

    def test_no_diagnosis_without_failure(self):
        for _ in range(30):
            self.agent.observe([dict(action='fused',status='ok')])
        self.assertEqual(self.agent.plan(**self.opts)['prediction']['regime'],'uncertain')

    def test_no_routing_change(self):
        old=Original(self.profile,scope='job')
        for i in range(48):
            a,b=[x.plan(**self.opts) for x in (self.agent,old)]
            p,q=a.pop('prediction'),b.pop('prediction')
            self.assertEqual(a,b)
            self.assertEqual(p['prior_regime'],q['regime'])
            self.assertAlmostEqual(sum(p['mechanism_scores'].values()),1.)
            for k in q.keys()-{'regime'}:self.assertEqual(p[k],q[k])
            events=[dict(action=a['forecast'],status=('ok','timeout','partial','unavailable','ok')[i%5])]
            for x in (self.agent,old):x.observe(events)

    def test_censor_and_reset(self):
        for i in range(10):self.agent.observe([dict(action='fused',status='timeout')])
        self.assertEqual(self.agent.plan(**self.opts)['prediction']['regime'],'persistent')
        self.agent.observe([dict(action='fused',status=s) for s in ['ok','timeout']])
        self.assertEqual(self.agent.plan(**self.opts)['prediction']['regime'],'uncertain')
        for _ in range(10):self.agent.observe([])
        self.assertFalse(self.agent.history)

    def test_symmetric(self):
        self.assertEqual(features([{0:1},{1:0},{0:0,1:1},{}]),features([{1:1},{0:0},{0:1,1:0},{}]))

    def test_expire_after_successes(self):
        self.agent.observe([dict(action='fused',status='timeout')])
        for _ in range(32):self.agent.observe([dict(action='retain',status='ok')])
        self.assertEqual(self.agent.plan(**self.opts)['prediction']['regime'],'uncertain')
        self.agent.observe([dict(action=k,status='ok') for k in ('fused','retain')])
        self.assertFalse(self.agent.history)

    def test_joint_outage(self):
        for _ in range(8):
            self.agent.observe([dict(action=k,status='timeout') for k in ('fused','retain')])
        self.assertEqual(self.agent.plan(**self.opts)['prediction']['regime'],'uncertain')

    def test_bad_shape(self):
        self.agent.weights[0][0][0].pop()
        with self.assertRaises(ValueError):self.agent.plan(**self.opts)
