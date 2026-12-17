"""Public contracts and failure paths for one communication group per job."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from agent_research.v5.test_policy import PROFILE, Source, window
from agent_research.v6 import Investigator
from agent_research.v6.retention import Store

SCOPE = 'jobA/world'


def clean(segment):
    return {(k,t):0. for k in (0,1) for t in range(6)}


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.store = Store(self.dir,SCOPE)
        self.src = Source()
        self.src.scope = SCOPE
        self.src.exposure = clean
        self.agent = Investigator(PROFILE,scope=SCOPE)
        self.publish()

    def publish(self):
        for rank in (0,1):
            self.store.publish(rank,2,[r for r in self.src.rows if r['rank']==rank])

    def act(self,**opts):
        return self.agent.run(window(1),self.src,segment=2,step_ms=70.,
                              store=self.store,**opts)

    def test_expire_during_query(self):
        d = self.act(timer_ms=4)
        self.assertEqual(d['answer']['stages'],['fetch'])
        self.assertEqual(d['level'],'verified')
        self.assertTrue(d['retention']['used'])
        self.assertGreater(d['elapsed_ms'],4)
        self.assertEqual(self.src.calls,['summary'])
        self.assertFalse(self.store.held)

    def test_no_unnecessary_copy(self):
        d = self.act()
        self.assertEqual(self.src.calls,['fused'])
        self.assertFalse(d['retention']['used'])

    def test_cannot_recover_lost_data(self):
        d = self.act(timer_ms=0,followup_weight=0)
        self.assertFalse(d['retention']['used'])
        self.assertEqual(d['level'],'rank')

    def test_filter_and_charge(self):
        d = self.act(timer_ms=4,actions=('summary','fused'),followup_weight=0)
        self.assertEqual(d['level'],'rank')
        self.assertFalse(d['retention']['used'])
        d = self.act(max_loss=0)
        self.assertEqual(d['events'],[])
        self.assertEqual(d['reason'],'loss_limit')

    def test_timeout_independent_delivery(self):
        self.src.faults['fused'] = TimeoutError()
        d = self.act()
        self.assertIn('fused',self.src.calls)
        self.assertTrue(d['retention']['used'])
        self.assertEqual(d['answer']['stages'],['fetch'])
        self.assertFalse(self.store.held)

    def test_mismatch(self):
        self.src.rows[0]['captured'] += 1
        d = self.act(timer_ms=4)
        self.assertNotEqual(d['level'],'verified')
        self.assertFalse(self.store.held)

    def test_wrong_scope(self):
        self.src.scope = 'jobB/world'
        with self.assertRaises(ValueError): self.act()
        self.assertEqual(self.src.calls,[])

    def test_overwrite(self):
        self.store.publish(1,4,window(4)[6:])
        d = self.act(timer_ms=4)
        self.assertFalse(d['retention']['used'])
        self.assertNotEqual(d['level'],'verified')

    def test_mask_before_publication(self):
        for r in self.src.rows:
            r['fetch_ms'] = -1.
        self.src.hidden = ['fetch']
        self.publish()
        d = self.act(timer_ms=4,followup_weight=0)
        self.assertNotIn('fetch',d['answer']['stages'])
        self.assertEqual(d['level'],'rank')

    def test_observer_interference(self):
        self.src.exposure = lambda s: {**clean(s),(1,2):46.}
        d = self.act()
        self.assertEqual(d['reason'],'observer_exposure')
        self.assertEqual(d['level'],'unknown')
        self.assertFalse(d['answer']['stages'])

    def test_no_receipt(self):
        self.src.exposure = lambda s: {}
        self.assertEqual(self.act()['reason'],'exposure_unknown')

    def test_contaminated_followup(self):
        self.src.hidden = ['compute','fetch','dispatch']
        for r in self.src.rows:
            for key in self.src.hidden:
                r[key+'_ms'] = -1
        self.publish()
        self.src.exposure = lambda s: clean(s) if s==2 else {**clean(s),(1,0):40.}
        d = self.act()
        self.assertIn('collect',self.src.calls)
        self.assertIsNone(d['followup'])
        self.assertEqual(d['level'],'rank')
        self.assertEqual(d['followup_status'],'observer_exposure')

    def test_nonpersistent(self):
        self.src.hidden = ['compute','fetch','dispatch']
        d = self.act(actions=('fused','sample'))
        self.assertFalse(d['answer']['stages'])
        self.assertFalse(d['followup']['confirms_original'])

    def test_calibration_changes_selection(self):
        for _ in range(5):
            self.agent.calibrate('fused',1000.,1040.)
        d = self.act(max_loss=1.)
        self.assertNotIn('fused',self.src.calls)
        self.assertLessEqual(d['spent_pct'],1.)

    def test_close_after_timeout(self):
        self.src.delays['summary'] = 200.
        d = self.act(timer_ms=4,deadline_ms=80)
        self.assertNotEqual(d['level'],'verified')
        self.assertFalse(self.store.held)

    def test_partial_never_bypasses_explicit_missing_members(self):
        self.src.faults['summary'] = ValueError('member missing')
        d = self.act(timer_ms=4.)
        self.assertNotEqual(d['level'],'verified')
        self.assertFalse(self.store.held)

    def test_clock_crossing(self):
        times = iter([1.,2.])
        self.assertEqual(self.store.pin(2,lambda:next(times),2.),('expired',0))
        self.assertFalse(self.store.held)

    def test_size_and_integrity(self):
        bound = Store(self.dir,SCOPE,max_bytes=60)
        self.assertEqual(bound.pin(2,lambda:0.,2.),('capacity',0))
        self.store.pin(2,lambda:0.,2.)
        self.store.held = self.store.held[::-1]
        with self.assertRaises(ValueError): self.store.recover(2,None)
        self.store.release()
        with self.assertRaises(ValueError): self.store.recover(2,None)

    def test_projection_rights(self):
        d = self.act(timer_ms=4,actions=('phases','summary','retain'))
        self.assertNotIn('retain',[e['action'] for e in d['events']])
        self.assertNotEqual(d['level'],'verified')

    def test_weak_reference(self):
        self.assertEqual(self.agent.run(window(1,1,['fetch']),self.src,segment=2,
                         step_ms=60.,store=self.store)['reason'],'bad_reference')
        self.assertFalse(self.src.calls)

    def test_temporary_loss(self):
        self.src.faults['fused'] = TimeoutError()
        d = self.act(actions=('fused','phases','submit'))
        self.assertEqual(d['level'],'verified')
        self.assertNotIn('retain',[e['action'] for e in d['events']])

    def test_rank_switch(self):
        self.src.future = window(3,0,['fetch'])
        self.src.hidden = ['compute','fetch','dispatch']
        d = self.act(actions=('fused','sample'))
        self.assertIsNone(d['followup'])

    def test_distinguish_cost_and_infeasible(self):
        self.assertEqual(self.act(actions=('summary',))['reason'],'no_discriminator')
        d = self.act(max_loss=.22)
        self.assertEqual(d['reason'],'loss_limit')
        self.assertGreater(d['trace'][-1]['frontier']['shortfall_pct'],0.)

    def test_credit_correlation_only_within_job(self):
        self.agent.delivery.extend([{'fused':False,'phases':False}]*6)
        self.assertLess(self.agent.conditional('phases',{'fused':False}),
                        self.agent.conditional('phases',{}))
        self.assertEqual(self.agent.conditional('phases',{}),
                         Investigator(PROFILE,scope='new').conditional('phases',{}))

    def test_bounded_legal_choices(self):
        from agent_research.v6.policy import ORDERS
        from agent_research.v5.evidence import CASES, STAGES
        for policy in ORDERS:
            for k in (0,1):
                for n,truth in enumerate(CASES):
                    for bits in range(8):
                        hidden = [s for i,s in enumerate(STAGES) if bits & (1<<i)]
                        for budget in (0.,.4,2.5):
                            self.src = Source(truth,rank=k,hidden=hidden)
                            self.src.scope,self.src.exposure = SCOPE,clean
                            for r in self.src.rows:
                                for s in hidden:
                                    r[s+'_ms'] = -1.
                            self.publish()
                            self.agent = Investigator(PROFILE,scope=SCOPE,policy=policy)
                            d = self.act(max_loss=budget,timer_ms=(180.,4.)[(n+k+bits)%2])
                            self.assertLessEqual(d['spent_pct'],budget)
                            self.assertLessEqual(len(d['events']),9)
                            self.assertFalse(self.store.held)
                            if d['level']=='verified':
                                self.assertEqual(d['answer']['stages'],truth)
                                self.assertEqual(d['answer']['late'],k)
                                self.assertFalse(hidden)
                            if d['candidates']:
                                self.assertIn(truth,d['candidates'])
                            self.assertTrue(set(d['answer']['stages'])<=set(truth)-set(hidden))

    def test_quiet_without_profiles_cannot_certify_health(self):
        self.src = Source(stages=(),hidden=('compute','fetch','dispatch'))
        self.src.scope,self.src.exposure = SCOPE,clean
        d = self.act(actions=('fused','sample'))
        self.assertEqual(d['level'],'unknown')
        self.assertFalse(d['answer']['stages'])
        self.assertNotIn('arm', self.src.calls)

    def test_balanced_wait_does_not_disprove_imbalance(self):
        for r in self.src.rows:
            r['ar_ms'] = 0.
        self.assertEqual(self.act()['level'],'unknown')

    def test_reject_bad_anchor_even_after_deadline(self):
        self.src.rows[2]['rank'] = 7
        self.assertNotEqual(self.act(timer_ms=4)['level'],'verified')

    def test_bad_measurement(self):
        self.src.exposure = lambda s: {**clean(s),(0,4):float('nan')}
        self.assertEqual(self.act()['level'],'unknown')

    def test_float_roundtrip_and_mismatched_measurement(self):
        import math
        self.src.rows[0]['ar_ms'] = math.nextafter(self.src.rows[0]['ar_ms'],math.inf)
        d = self.act(timer_ms=4.)
        self.assertEqual(d['retention']['roundtrip_ulp'],1.)
        self.assertEqual(d['level'],'verified')
        self.src.clock = 0.
        self.src.rows[0]['ar_ms'] += 0.001
        d = self.act(timer_ms=4.)
        self.assertEqual(d['reason'],'invalid_evidence')
        self.assertFalse(self.store.held)
