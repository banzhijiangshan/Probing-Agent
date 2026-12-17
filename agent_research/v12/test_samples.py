import time
import unittest
from agent.verifier.completeness import Incomplete
from .samples import collect, read


class TestFrames(unittest.TestCase):
    def setUp(self):
        self.end = time.monotonic()+.5
        now = time.monotonic_ns()
        self.rows = [dict(_rank=r, rank=r, job_scope='job', segment=6, capture=int(self.end*1e6),
                          tick=t, at_ns=now+t*15000000, symbols=('read_batch','all_reduce')[r])
                     for t in range(6) for r in (0,1)]

    def call(self,method,**args):
        self.assertEqual(method,'cluster_query')
        self.assertIn('python.investigate_stacks',args['sql'])
        return dict(dataframe=dict(rows=self.rows),meta=dict(nodes_queried=2,partial=False))

    def read(self):
        return read(self,'job',6,self.end-.6,self.end)

    def test_aligned_pairs(self):
        data = self.read()
        self.assertEqual(data[0],({'read_batch'},{'all_reduce'}))
        self.assertEqual(len(data),6)

    def test_reject(self):
        for k,v in [('job_scope','old'),('segment',1),('capture',0),('tick',3),('rank',1),
                    ('at_ns',0),('symbols','leaked')]:
            old=self.rows[0][k]
            self.rows[0][k]=v
            with self.assertRaises(Incomplete,msg=k):
                self.read()
            self.rows[0][k]=old

    def test_skew(self):
        self.rows[0]['at_ns']-=11000000
        with self.assertRaises(Incomplete):
            self.read()
