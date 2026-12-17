from .coordinated import Coordinated
from pathlib import Path
import json
import unittest

class Check(unittest.TestCase):
    def setUp(self):
        self.a=Coordinated(json.loads(Path('runs/q9/profile.json').read_text()),scope='x')
    def plan(self,ttl=600,budget=1.5,weight=0):
        return self.a.plan(timer_ms=ttl,deadline_ms=1600.,max_loss=budget,step_ms=60.,
                           followup_weight=weight)
    def test_modes(self):
        self.assertEqual(self.plan()['mode'],'late')
        self.assertEqual(self.plan(5)['mode'],'early')
        self.assertEqual(self.plan(budget=.75)['mode'],'single')
    def test_forecast(self):
        self.a.observe([dict(action='fused',status='timeout')])
        self.assertEqual(self.plan(budget=.75)['mode'],'early')
        self.assertEqual(self.plan()['forecast'],'retain')
    def test_horizon(self):
        self.assertTrue(self.plan()['current_only'])
        self.assertFalse(self.plan(weight=.2)['current_only'])
    def test_zero_room(self):
        self.assertIsNone(self.plan(budget=.01)['forecast'])
