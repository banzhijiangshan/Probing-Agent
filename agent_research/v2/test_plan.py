import unittest
from agent_research.v2.plan import Planner, Availability
from agent_research.evidence import STAGES

class PlanTests(unittest.TestCase):
    def test_preserve_last_chance(self):
        p=Planner(Availability([{'phases','submit'}]*100))
        a,menu=p.choose({'phases':False,'sample':False},STAGES,1)
        self.assertEqual(a,'submit')
        self.assertGreater(menu[a][0],0)
        self.assertEqual(menu['peer'][0],0)
        self.assertEqual(p.choose({'phases':False,'sample':False},STAGES,0)[0],None)

    def test_source_update(self):
        p=Availability([{'phases','submit'},set()]*100)
        self.assertLess(p.p('submit',{'phases':False}),.05)
        self.assertGreater(p.p('submit',{'phases':True}),.95)
        self.assertAlmostEqual(p.p('submit',{}),.5)
        with self.assertRaises(ValueError): Availability([{'label'}])

    def test_conditioning_changes_decision(self):
        p=Planner(Availability([{'phases','submit','peer'}, {'sample','peer'}]*80))
        self.assertEqual(p.choose({'phases':False,'peer':True},['dispatch'],3)[0],'sample')
        self.assertEqual(p.choose({'phases':True,'peer':True},['dispatch'],3)[0],'submit')
        self.assertEqual(p.choose({},[],1)[0],'peer')
