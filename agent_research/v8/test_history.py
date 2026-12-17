import unittest
from .reliability import Reliability

def outcome(a,b=None):
    events=[]
    for action,value in zip(('fused','retain'),(a,b)):
        if value is not None:events.append(dict(action=action,status='ok' if value else 'timeout'))
    return events

class Learning(unittest.TestCase):
    def test_persistent(self):
        r=Reliability()
        for _ in range(12):r.observe(outcome(0,1))
        self.assertEqual(r.forecast()['regime'],'persistent')
        self.assertGreater(r.forecast()['slot'],r.forecast()['live'])
    def test_switch(self):
        r=Reliability()
        for _ in range(15):r.observe(outcome(0))
        for i in range(30):r.observe(outcome(i%2,1-i%2))
        self.assertEqual(r.forecast()['regime'],'reversal')
        self.assertGreater(r.forecast()['slot'],r.forecast()['live'])
    def test_censored(self):
        r=Reliability()
        r.observe([dict(action='fused',status='expired'),dict(action='summary',status='timeout')])
        self.assertEqual(r.n,0)
        self.assertEqual(r.forecast()['regime'],'uncertain')
        r.observe(outcome(0)+outcome(1))
        self.assertEqual(r.n,0)
        r.observe(outcome(1)*3)
        self.assertEqual(r.n,1)
    def test_random(self):
        import random
        rng=random.Random(2026)
        r=Reliability()
        n=0
        for i in range(300):
            r.observe(outcome(*rng.choice([(1,1),(0,1),(1,0)])))
            n+=r.forecast()['regime']=='random'
        self.assertGreater(n,150)
    def test_bounded(self):
        r=Reliability()
        for _ in range(100):r.observe(outcome(0,0))
        self.assertAlmostEqual(sum(r.weights),1.)
        with self.assertRaises(ValueError):Reliability(-1)
