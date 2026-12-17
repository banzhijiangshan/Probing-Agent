"""Validate the comparison protocol with toy outcomes before drawing holdouts."""
import unittest
from .compare import ARMS,draw,score,matched,quality
from .oracle import classify,enumerate_paths


class Comparisons(unittest.TestCase):
    def test_case_matching(self):
        data = draw(37)
        self.assertEqual(data,draw(37))
        rows = []
        for i,arm in enumerate(data['arms']):
            self.assertEqual(set(arm),{'policy','limits'})
            d = dict(answer=dict(stages=[],late=None),level='unknown',elapsed_ms=9.)
            rows.append(dict(i=i,arm=arm,decision=d,wall=1.,sampled=0,exposure=[0,0]))
        out = score(data,rows)
        self.assertEqual(len(out['stats']),len(ARMS)-1)
        self.assertEqual(len(out['matched']),6)
        self.assertIsNone(out['stats']['adaptive']['risk'])
        self.assertTrue(all(x['coverage']==0 for x in out['matched'].values()))
        with self.assertRaises(ValueError):score(data,rows[:-1])
        rows[0]['arm'] = rows[1]['arm']
        with self.assertRaises(ValueError):score(data,rows)

    def test_ties(self):
        a = dict(issued=True,margin=.3,correct=True)
        b = dict(a,correct=False)
        result = matched(dict(one=[a,b],two=[dict(b,issued=False),a]))
        self.assertEqual(result['risk'],{'one':.5,'two':0.})
        self.assertEqual(result['coverage'],.5)

    def test_oracle(self):
        def w(v):
            return dict(live=dict(cost=2,duration=5,signature=v,fallback='same'),
                        retain=dict(cost=3,duration=6,pin=1,signature=v,fallback='same'))
        worlds = [w('A'),w('B'),w('B')]
        tools = ['live','retain']
        results = classify(worlds,tools,2,10,3)
        self.assertEqual(results[(0,1)],'loss_limit')
        self.assertEqual(results[(1,2)],'indistinguishable')
        self.assertEqual(classify(worlds,tools,4,10,1)[0,1],'time_limit')
        self.assertEqual(enumerate_paths(worlds,tools,3,10,3)[0,1],(3,('retain',)))
        self.assertFalse(enumerate_paths(worlds,tools,3,10,3,measured=('retain',)))
        self.assertEqual(enumerate_paths(worlds,tools,3,10,7)[0,1],(2,('live',)))
