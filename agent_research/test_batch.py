import unittest
from agent_research.v2.test_verify import window
from agent_research.v3 import Policy
from agent_research.v3.test_policy import profile
from agent_research.batch import from_batch

class BatchTests(unittest.TestCase):
    def run_x(self,x):
        self.calls=[]
        def read(name):
            self.calls.append(name)
            return 'ok',window(3,1,['fetch'])
        return from_batch(Policy(profile(),[]),x,window(1),read,max_loss=3)
    def test_once(self):
        d=self.run_x(window(2,1,['fetch']))
        self.assertEqual((d['answer']['stages'],self.calls),(['fetch'],[]))
    def test_partial(self):
        x=window(2,1,['fetch'])
        for r in x:r['fetch_ms']=-1.
        d=self.run_x(x)
        self.assertEqual(self.calls,['sample'])
        self.assertEqual(d['answer']['stages'],['fetch'])
    def test_missing_but_explained(self):
        x=window(2,1,['dispatch'])
        for r in x:r['fetch_ms']=-1.
        d=self.run_x(x)
        self.assertFalse(self.calls)
        self.assertEqual(d['answer']['stages'],['dispatch'])
