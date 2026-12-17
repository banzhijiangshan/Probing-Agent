import unittest
from agent_research.v3.test_policy import profile,rows
from agent_research.v3 import Policy
from agent_research.readiness import Readiness
from agent_research.timing import bind

class GateTests(unittest.TestCase):
    def test_trace_updates_are_explicit(self):
        prior=Policy(profile(),[rows(['sample'])]*32)
        r=Readiness(2)
        for _ in range(10):
            r.record(r.predict(10,30),'unavailable')
        t=[0.]
        ctx=bind(prior,r,10,0,clock=lambda:t[0])
        self.assertEqual(ctx.plan({},{},3,2500,3)[0],'sample')
        t[0]=.031
        self.assertNotEqual(ctx.plan({},{},3,2500,3)[0],'sample')
        self.assertEqual(prior.plan({},{},3,2500,3)[0],'sample')
    def test_no_samples_in_profile(self):
        p=Policy(profile(),[rows(['phases','submit'])]*50)
        ctx=bind(p,Readiness(),10,0,clock=lambda:0)
        self.assertLess(ctx.chance('sample',{}),.05)
