import unittest
from agent_research.v2.test_verify import window
from agent_research.v2.plan import Planner, Availability
from agent_research.v21 import investigate

class ConfirmationTests(unittest.TestCase):
    def run_case(self,stages,malformed=False,**kw):
        p=Planner(Availability([{'peer','submit','phases'}]*60+[{'peer','sample'}]*20))
        x=window(2,1,stages,40)
        def read(a):
            if a!='submit': return 'timeout',[]
            return 'ok',window(2,1,stages,40) if not malformed else window(2,1,['dispatch'],40)
        return investigate(p,x,window(1),read,6,**kw)

    def test_retains_direct_evidence(self):
        s=self.run_case(['dispatch'])
        self.assertEqual(s['answer']['stages'],['dispatch','collective'])
        self.assertEqual(s['reason'],'aligned_partial')
        self.assertFalse(s['complete'])

    def test_unexplained_residual(self):
        s=self.run_case(['fetch','dispatch'])
        self.assertEqual(s['answer']['stages'],['collective'])
        self.assertFalse(s['complete'])
        self.assertNotIn('dispatch',self.run_case(['fetch'])['answer']['stages'])

    def test_require_second_source(self):
        s=self.run_case(['dispatch'],require_independent=True)
        self.assertNotIn('dispatch',s['answer']['stages'])
        self.assertLessEqual(s['cost'],6)

    def test_conflict(self):
        x=window(2,0,['fetch'])
        p=Planner(Availability([{'peer','submit','phases'}]*120))
        def read(a):
            return ('ok',window(3,0,['fetch'])) if a=='sample' else ('ok',window(2,0,['compute']))
        r=investigate(p,x,window(1),read,6,require_independent=True)
        self.assertEqual(r['answer']['stages'],[])
        self.assertEqual(r['reason'],'conflict')
        self.assertEqual(r['cost'],6)
