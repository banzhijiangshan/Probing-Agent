import json
import unittest
from pathlib import Path

from . import Investigator
from .switching import Filter

def reveal(action,ok):
    return dict(action=action,status='ok' if ok else 'timeout')

class Learning(unittest.TestCase):
    def test_alternates_after_streak(self):
        m=Filter()
        for _ in range(18):
            m.observe([reveal('fused',False),reveal('retain',True)])
        self.assertEqual(m.forecast()['regime'],'persistent')
        for j in range(10):
            m.observe([reveal('fused',j%2==0),reveal('retain',j%2!=0)])
        self.assertEqual(m.forecast()['regime'],'reversal')
        self.assertGreater(m.forecast()['live'],m.forecast()['slot'])
        # A genuine change in the phase of the alternation
        for _ in range(5):
            m.observe([reveal('fused',True),reveal('retain',False)])
        self.assertGreater(m.forecast()['live'],m.forecast()['slot'])
        self.assertNotEqual(m.forecast()['regime'],'reversal')

    def test_random_means_neutral(self):
        import random
        rng=random.Random(191)
        m=Filter()
        n=0
        for i in range(250):
            x=rng.randrange(3)
            m.observe([reveal('fused',x!=1),reveal('retain',x!=2)])
            p=m.forecast()
            if p['regime']=='random':
                if abs(p['live']-p['slot'])<.05 and not p['surprise']:
                    self.assertTrue(p['neutral'])
                    self.assertAlmostEqual(p['live'],p['slot'])
                n+=1
        self.assertGreater(n,120)

    def test_random_does_not_mask_recurring_outage(self):
        m=Filter()
        import random
        rng=random.Random(991)
        for _ in range(120):
            m.observe([reveal('fused',rng.random()<.66)])
        for _ in range(2):
            m.observe([reveal('fused',False)])
        f=m.forecast()
        self.assertTrue(f['surprise'])
        self.assertGreater(f['slot'],f['live'])
        m.observe([])
        self.assertTrue(m.forecast()['neutral'])
        m.observe([reveal('fused',False)])
        self.assertFalse(m.repeated)

    def test_direction_recovery(self):
        m=Filter()
        for _ in range(12):
            m.observe([reveal('fused',True)])
        m.observe([reveal('fused',False)])
        f=m.forecast()
        self.assertTrue(f['surprise'])
        self.assertGreater(f['slot'],f['live'])

    def test_joint_outage_and_recovery(self):
        m=Filter()
        for _ in range(10):
            m.observe([reveal('fused',False),reveal('retain',False)])
        f=m.forecast()
        self.assertGreater(f['joint_down'],.5)
        for _ in range(5):
            m.observe([reveal('fused',False),reveal('retain',True)])
        f=m.forecast()
        self.assertGreater(f['slot'],f['live'])

    def test_no_repeated_votes_or_permanent_bias(self):
        a,b=Filter(),Filter()
        for _ in range(21):
            a.observe([reveal('fused',False)])
            b.observe([reveal('fused',False)]*2+[reveal('submit',False)])
        self.assertEqual(a.forecast(),b.forecast())
        for status in ('partial','expired','capacity','invalid'):
            a.observe([dict(action='fused',status=status)])
            b.observe([reveal('submit',True),reveal('fused',False)])
        self.assertEqual(a.forecast(),b.forecast())
        self.assertEqual(a.forecast()['regime'],'uncertain')
        self.assertAlmostEqual(a.forecast()['live'],a.forecast()['slot'])
        self.assertEqual(a.forecast()['observed_windows'],21)

    def test_no_shared_state(self):
        p=json.loads(Path('runs/q9/profile.json').read_text())
        a,b=(Investigator(p,scope=s) for s in ('A','B'))
        a.observe([reveal('fused',False)])
        self.assertLess(a.chance('live'),a.chance('slot'))
        self.assertAlmostEqual(b.chance('live'),b.chance('slot'))
        self.assertAlmostEqual(sum(a.model.forecast()['weights'].values()),1.)
