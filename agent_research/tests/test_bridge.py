import unittest
from agent.tools.signals import Snapshot
from agent.verifier.completeness import Incomplete
from agent_research import Investigator
from agent_research.bridge import window


def snap():
    rows=[dict(rank=k,iteration=t,captured=100+t,fetch_ms=k*80,compute_ms=1,
               dispatch_ms=0,ar_ms=80*(1-k)) for k in (0,1) for t in range(5)]
    return Snapshot(dict(steps=rows),2,105)


class BridgeTests(unittest.TestCase):
    def test_admission(self):
        s=snap()
        initial,read=window(s)
        self.assertEqual(initial,dict(rank=0,steps=5,allreduce_ms_rounded=80,resolution_ms=40))
        self.assertEqual(read('sample'),dict(status='unavailable'))
        s.data['steps'][-1]['compute_ms']=800
        self.assertEqual(read('phases')['data']['compute_ms'],1)
        a=Investigator().run(initial,read)['answer']
        self.assertEqual((a['late_rank'],a['unique']),(1,'fetch'))

    def test_invalid_window(self):
        for error in ('partial','expired','missing','clock','membership','rank'):
            s=snap()
            if error=='partial': s.data['partial']=True
            if error=='expired': s.at=1000
            if error=='missing': s.data['steps'].pop()
            if error=='clock': s.data['steps'][0]['captured']=999
            if error=='membership': s.data['ranks']=[0]
            if error=='rank': s.expected=3
            with self.subTest(error=error),self.assertRaises(Incomplete):
                window(s)

    def test_release_only_declared_sample(self):
        s=snap()
        for row in s.data['steps']:
            row.update(fetch_hits=40,compute_hits=0,dispatch_hits=0)
        self.assertEqual(window(s)[1]('sample')['status'],'unavailable')
        self.assertEqual(window(s,sample_period_ms=2)[1]('sample')['data']['hits']['fetch'],40)
