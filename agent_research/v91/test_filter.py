import unittest

from .filter import Guard

def result(i,ok):
    return dict(action=('fused','retain')[i],status='ok' if ok else 'unavailable')

class GuardTests(unittest.TestCase):
    def test_flip_then_persistent(self):
        g=Guard()
        for i in range(22):
            g.observe([result(i%2,True),result(1-i%2,False)])
        self.assertEqual(g.forecast()['regime'],'reversal')
        for _ in range(5):
            g.observe([result(0,False),result(1,True)])
        p=g.forecast()
        self.assertGreater(p['slot'],p['live'])
        self.assertNotEqual(p['regime'],'reversal')

    def test_censor_and_reset(self):
        g=Guard()
        for _ in range(12):g.observe([result(1,False)])
        for status in ['partial','expired','capacity']:
            g.observe([dict(action='fused',status=status)])
        self.assertEqual(g.n,12)
        self.assertEqual(g.forecast()['regime'],'uncertain')
        for _ in range(10):g.observe([])
        p=g.forecast()
        self.assertAlmostEqual(p['live'],p['slot'])
        g.observe([result(1,False)])
        self.assertEqual(g.forecast()['regime'],'uncertain')

    def test_conflicts_and_duplicate_calls(self):
        a,b=Guard(),Guard()
        for _ in range(5):
            a.observe([result(0,False),result(0,True)])
            b.observe([])
        self.assertEqual(a.forecast(),b.forecast())
        a.observe([result(0,False)]*4)
        b.observe([result(0,False)])
        self.assertEqual(a.forecast(),b.forecast())

    def test_joint_and_random(self):
        import random
        rng=random.Random(2777)
        g=Guard()
        for _ in range(8):g.observe([result(0,False),result(1,False)])
        self.assertGreater(g.forecast()['joint_down'],.5)
        counts=0
        for _ in range(160):
            state=rng.randrange(3)
            g.observe([result(0,state!=1),result(1,state!=2)])
            p=g.forecast()
            self.assertAlmostEqual(sum(p['weights'].values()),1.)
            self.assertGreaterEqual(p['joint_down'],0.)
            self.assertLessEqual(p['joint_down'],1-min(p['live'],p['slot'])+1e-10)
            counts+=p['regime']=='random'
        self.assertGreater(counts,70)
    def test_short_challenge_is_reversible(self):
        import itertools
        used=False
        for seq in itertools.product((0,1),repeat=6):
            g=Guard()
            for ok in seq:g.observe([result(0,ok)])
            p=g.forecast()
            if p['challenger']:
                used=True
                self.assertEqual(p,g.forecast())
                g.observe([result(0,True),result(1,True)])
                self.assertFalse(g.forecast()['challenger'])
        self.assertTrue(used)
