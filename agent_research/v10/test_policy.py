import json, time, unittest
from pathlib import Path
from . import Investigator,Resident,investigate
from ..v8.test_resident import Stub

class Decisions(unittest.TestCase):
    def setUp(self):
        self.opts=dict(max_loss=.75,timer_ms=600.,deadline_ms=1600.,step_ms=60.,followup_weight=0.)
        self.agent=Investigator(json.loads(Path('runs/q9/profile.json').read_text()),scope='job')

    def test_uncertainty_moves_real_choice(self):
        for i in range(8):
            self.agent.observe([dict(action='fused',status='timeout')])
        self.assertEqual(self.agent.plan(**self.opts)['forecast'],'retain')
        self.assertEqual(self.agent.plan(retention=False,**self.opts)['forecast'],'fused')

    def test_expiry_beats_routing_history(self):
        for i in range(10):self.agent.observe([dict(action='retain',status='unavailable')])
        self.opts['timer_ms']=6
        p=self.agent.plan(**self.opts)
        # Four out of twenty historical reads can still arrive, vs repeated lost slots.
        self.assertEqual(p['routes']['fused']['timely'],.2)
        self.assertGreater(p['routes']['fused']['value'],p['routes']['retain']['value'])
        self.assertEqual(p['forecast'],'fused')
        self.opts['timer_ms']=5.5
        plan=self.agent.plan(**self.opts)
        self.assertEqual(plan['forecast'],'retain')
        self.assertEqual(plan['mode'],'early')

    def test_precommit(self):
        p=self.agent.plan(**self.opts)
        src=Resident(Stub(),'job',2)
        self.opts['max_loss']=2.
        with self.assertRaises(ValueError):investigate(self.agent,src,[],plan=p,**self.opts)
        self.assertEqual(src.requests,0)

    def test_summary_contract(self):
        plan=self.agent.plan(detail=False,**self.opts)
        stub=Stub()
        ref=[dict(r,segment=1,ar_ms=1.) for r in stub.rows]
        d=investigate(self.agent,Resident(stub,'job',2),ref,plan=plan,**self.opts)
        self.assertEqual(d['resolution']['stop'],'indistinguishable')
        self.assertEqual(d['resolution']['pairs'],21)
        self.assertEqual(d['resolution']['potential_pairs'],0)
        self.assertEqual(d['answer']['late'],0)

    def test_budget(self):
        self.opts.update(max_loss=.31)
        plan=self.agent.plan(**self.opts)
        stub=Stub()
        ref=[dict(r,segment=1,ar_ms=1.) for r in stub.rows]
        d=investigate(self.agent,Resident(stub,'job',2),ref,plan=plan,**self.opts)
        self.assertEqual(d['resolution']['stop'],'budget')
        self.assertEqual(d['resolution']['potential_pairs'],21)

    def test_stale(self):
        stub=Stub()
        ref=[dict(r,segment=1,ar_ms=1.) for r in stub.rows]
        plan=self.agent.plan(**self.opts)
        self.agent.observe([])
        with self.assertRaises(ValueError):
            investigate(self.agent,Resident(stub,'job',2),ref,plan=plan,**self.opts)
        self.assertFalse(stub.calls)

    def test_mixed_belief_changes_choice(self):
        from . import availability
        h=[{0:1},{1:0}]
        scores=dict(persistent=.44,random=.21,reversal=.35)
        pred=dict(live=.32,slot=.68,mechanism_scores=scores)
        a,b=availability(pred,h,'soft')
        c,d=availability(pred,h,'hard')
        self.assertLess(a,b)
        self.assertGreater(c,d)

    def test_rejected_inputs(self):
        with self.assertRaises(ValueError):self.agent.plan(**dict(self.opts,step_ms=float('nan')))
        with self.assertRaises(ValueError):self.agent.plan(**dict(self.opts,followup_weight=1))

    def test_alternate_failure(self):
        from tempfile import TemporaryDirectory
        from ..v6.retention import Store
        stub=Stub()
        ref=[dict(r,segment=1,ar_ms=1.) for r in stub.rows]
        self.opts['max_loss']=1.5
        class Lost(Resident):
            def read(self,kind):
                if kind=='fused':raise TimeoutError()
                return super().read(kind)
        with TemporaryDirectory() as path:
            slot=Store(path,'job')
            for k in (0,1):slot.publish(k,2,[r for r in stub.rows if r['rank']==k])
            p=self.agent.plan(**self.opts)
            d=investigate(self.agent,Lost(stub,'job',2),ref,plan=p,store=slot,**self.opts)
            self.assertTrue(d['retention']['used'])
            self.assertEqual(d['level'],'verified')
            self.assertLessEqual(d['spent_pct'],1.5)
            self.assertEqual(self.agent.revision,1)
            self.assertFalse(slot.held)

    def test_unpermitted_replan(self):
        p=self.agent.plan(detail=False,**self.opts)
        p['forecast']='fused'
        src=Resident(Stub(),'job',2)
        with self.assertRaises(ValueError):
            investigate(self.agent,src,[],plan=p,**self.opts)
        self.assertEqual(src.requests,0)
