"""The subject only sees stage projections that it requested."""
import unittest
from agent_research.v2.test_verify import window
from agent_research.v5 import Investigator, FIELDS, discriminate

PROFILE = dict(loss=dict(inspect=4., reserve=2., audit=12.),
               durations=dict(timers=[8.]*6, arm=[.2]), sample_prior=.9)


class Source:
    def __init__(self, stages=('fetch',), *, rank=1, future=('compute',),
                 hidden=(), faults=None, delays=None, traffic=0):
        self.rows = window(2, rank, stages, traffic)
        self.future = window(3, rank, future, traffic)
        self.hidden = hidden
        self.faults = faults or {}
        self.delays = delays or {}
        self.clock = 0.
        self.calls = []

    def elapsed(self):
        return self.clock

    def __call__(self, action):
        self.calls.append(action)
        self.clock += self.delays.get(action, .2 if action in ('arm','cancel') else 8.)
        if action in self.faults:
            raise self.faults[action]
        if action == 'collect':
            return 'ok', self.future
        if action in ('arm','cancel'):
            return 'ok', []
        fields = FIELDS[action]
        out = [dict(rank=r['rank'], segment=r['segment'], tick=r['tick'], captured=r['captured'],
                    ar_ms=r['ar_ms'], wall_ms=70., **{
                        s+'_ms': -1 if s in self.hidden else r[s+'_ms'] for s in fields})
               for r in self.rows]
        return ('partial' if set(self.hidden).intersection(fields) else 'ok'), out


def run(src, engine=None, **limits):
    return (engine or Investigator(PROFILE)).run(window(1), src, segment=2, step_ms=70., **limits)


class TestInvestigator(unittest.TestCase):
    def test_pairs(self):
        cases = [('fetch',), ('fetch','compute'), ('dispatch',)]
        self.assertEqual(discriminate(cases, ('dispatch',)), 2)
        self.assertEqual(discriminate(cases, ('fetch','compute')), 3)

    def test_fused_two_sided(self):
        for k in (0,1):
            src = Source(('compute','dispatch'), rank=k, traffic=45)
            d = run(src)
            self.assertEqual(src.calls, ['fused'])
            self.assertEqual(d['level'], 'verified')
            self.assertEqual(d['answer']['late'], k)
            self.assertEqual(d['answer']['stages'], ['compute','dispatch','collective'])
            self.assertEqual(d['trace'][0]['menu']['fused']['pairs'], 21)

    def test_join_projections_and_reserve(self):
        src = Source()
        d = run(src, actions=('phases','submit','sample'), arm_ms=12.)
        self.assertEqual(src.calls, ['phases','arm','submit','cancel'])
        self.assertEqual(d['level'], 'verified')
        self.assertEqual(len(d['trace'][1]['candidates']), 2)
        self.assertEqual(d['trace'][1]['menu']['submit']['pairs'], 1)

    def test_next_is_not_original(self):
        for stages, future in [(('fetch',),('compute',)), (('compute',),('dispatch',))]:
            src = Source(stages, future=future, hidden=FIELDS['fused'])
            d = run(src)
            self.assertEqual(d['level'], 'rank')
            self.assertEqual(d['answer']['stages'], [])
            self.assertEqual(d['followup']['stages'], list(future))
            self.assertEqual(d['followup']['segment'], 3)
            self.assertEqual(len(d['candidates']), 7)

    def test_partial_not_complete(self):
        d = run(Source(hidden=('compute',)), actions=('fused',))
        self.assertEqual(d['level'], 'partial')
        self.assertEqual(d['reason'], 'source_missing')
        self.assertEqual(len(d['candidates']), 2)
        self.assertIn('compute', d['needed'])

    def test_no_positive_by_elimination(self):
        d = run(Source(('dispatch',)), actions=('phases',))
        self.assertEqual(d['candidates'], [['dispatch']])
        self.assertEqual(d['level'], 'rank')
        self.assertEqual(d['reason'], 'no_discriminator')

    def test_expiry_and_zero_budget(self):
        src = Source()
        d = run(src, max_loss=0.)
        self.assertEqual((d['reason'], src.calls), ('loss_limit', []))
        d = run(Source(delays={'fused':31}), timer_ms=30, actions=('fused',))
        self.assertEqual((d['reason'],d['level']), ('expired','rank'))
        self.assertFalse(d['snapshot'])
        d = run(Source(delays={'fused':31}), deadline_ms=30)
        self.assertEqual(d['level'], 'unknown')

    def test_stale_and_inconsistent(self):
        src = Source()
        src.rows[5]['segment'] = 4
        self.assertEqual(run(src)['level'], 'unknown')
        src = Source()
        for r in src.rows:
            r['compute_ms'] = r['fetch_ms']
        self.assertEqual(run(src)['reason'], 'conflict')

    def test_partial_failures(self):
        src = Source(faults={'fused': TimeoutError()})
        d = run(src, max_loss=.5)
        self.assertEqual(src.calls, ['fused'])
        self.assertEqual(d['reason'], 'loss_limit')
        self.assertGreater(d['spent_pct'], 0)
        self.assertLessEqual(d['spent_pct'], .5)

    def test_no_future_if_no_value(self):
        src = Source(hidden=FIELDS['fused'])
        d = run(src, followup_weight=0)
        self.assertNotIn('arm', src.calls)
        self.assertIsNone(d['followup'])

    def test_late_return(self):
        src = Source(hidden=FIELDS['fused'], delays={'collect':3000})
        d = run(src)
        self.assertIsNone(d['followup'])
        self.assertEqual(src.calls[-1], 'cancel')

    def test_online(self):
        agent = Investigator(PROFILE)
        scores = []
        for i in range(5):
            d = run(Source(hidden=FIELDS['fused']), agent, actions=('fused',))
            scores.append(d['trace'][0]['menu']['fused']['effective_pairs'])
        self.assertLess(scores[-1], scores[0])

    def test_refuse_invalid(self):
        for kw in [dict(max_loss=-1), dict(timer_ms=float('nan')), dict(actions=('unknown',))]:
            with self.assertRaises(ValueError):
                run(Source(), **kw)

    def test_unequal_events(self):
        original = Source.__call__
        class Mismatch(Source):
            def __call__(self, action):
                status,rows = original(self,action)
                if action=='submit':
                    rows[0]['captured'] += 1
                return status,rows
        src = Mismatch()
        d = run(src, actions=('phases','submit','sample'), arm_ms=12.)
        self.assertEqual(d['level'],'unknown')
        self.assertEqual(src.calls[-1],'cancel')

    def test_calibration_and_loss(self):
        engine = Investigator(PROFILE)
        for _ in range(5):
            engine.calibrate('fused', 1000., 1030.)
        src = Source(('dispatch',))
        d = run(src, engine, max_loss=1.)
        self.assertNotIn('fused',src.calls)
        self.assertEqual(d['level'],'verified')
        self.assertLessEqual(d['spent_pct'],1.)
        with self.assertRaises(ValueError):
            engine.calibrate('sample',0.,1.)

    def test_untouched_fields_are_not_failures(self):
        agent = Investigator(PROFILE)
        run(Source(faults={'fused':TimeoutError()}), agent, actions=('fused',))
        self.assertFalse(agent.masks)
        run(Source(), agent, actions=('phases',))
        self.assertEqual(agent.masks[-1],({'fetch','compute'},set()))
        self.assertFalse(agent.samples)

    def test_transient(self):
        d = run(Source(hidden=FIELDS['fused'],future=()))
        self.assertIsNone(d['followup'])
        self.assertEqual(d['level'],'rank')

    def test_overlap_budget(self):
        src = Source()
        d = run(src,actions=('phases','submit','sample'),arm_ms=12.,max_loss=.8)
        self.assertEqual(src.calls,['phases','submit'])
        self.assertEqual(d['level'],'verified')

    def test_cancel_error(self):
        src = Source(faults={'cancel':OSError()})
        d = run(src,actions=('phases','submit','sample'),arm_ms=12.)
        self.assertEqual(d['events'][-1]['status'],'error')
        self.assertEqual(src.calls.count('cancel'),1)

    def test_unstable(self):
        src = Source()
        for r in src.rows:
            if r['tick']<2:
                r['ar_ms'] = 60-r['ar_ms']
        self.assertEqual(run(src)['level'],'unknown')

    def test_fanout(self):
        from time import time
        from agent_research.v5.mcp import ProbingSource
        from agent.verifier.completeness import Incomplete
        class Client:
            def call(self, tool, **kwargs):
                return self.reply
        client = Client()
        rows = [dict(r, _rank=r['rank'],captured=int(time())) for r in Source()('fused')[1]]
        client.reply = dict(meta=dict(nodes_queried=2,partial=False),dataframe=dict(rows=rows))
        src = ProbingSource(client,2)
        self.assertEqual(run(src)['level'],'verified')
        self.assertNotIn('sample',src.actions)
        client.reply['meta']['nodes_queried']=1
        with self.assertRaises(Incomplete): src('fused')
        client.reply['meta'].update(nodes_queried=2,partial=True)
        with self.assertRaises(Incomplete): src('summary')
        client.reply['meta']['partial']=False
        rows[2]['captured'] -= 100
        with self.assertRaises(Incomplete): src('submit')

    def test_invalid_reference(self):
        d = Investigator(PROFILE).run(window(2),Source(),segment=2,step_ms=70.)
        self.assertEqual(d['level'],'unknown')

    def test_why_before_sample(self):
        src = Source(hidden=FIELDS['fused'], delays={'collect':600})
        d = run(src,timer_ms=80.)
        self.assertEqual(d['reason'], 'source_missing')
        self.assertEqual(d['trace'][-1]['frontier']['distinguishable'], 0)
        self.assertEqual(d['trace'][-1]['frontier']['pairs'], 21)

    def test_followup_bad_identity_keeps_original(self):
        src = Source(('dispatch',),hidden=('compute',))
        src.future[0]['segment'] = 4
        d = run(src)
        self.assertEqual(d['level'],'partial')
        self.assertEqual(d['answer']['stages'],['dispatch'])
        self.assertIsNone(d['followup'])
        self.assertEqual(d['events'][-1]['status'],'invalid')

    def test_distinguishable_vs_affordable(self):
        src = Source()
        d = run(src, actions=('phases','submit'), max_loss=.5)
        self.assertEqual(d['reason'], 'loss_limit')
        f = d['trace'][-1]['frontier']
        self.assertEqual((f['distinguishable'],f['within_limits']),(1,0))
        self.assertEqual(f['cheapest'], ['submit'])
        self.assertGreater(f['shortfall_pct'],0)

    def test_refuse_shift_without_contamination(self):
        src = Source(('fetch','compute'),future=('compute','dispatch'),hidden=('compute','dispatch'))
        d = run(src)
        self.assertFalse(d['followup']['compatible'])
        self.assertEqual(d['level'],'rank')
        self.assertTrue(all('fetch' in c for c in d['candidates']))

    def test_contrary_step_cannot_be_outvoted(self):
        src = Source()
        src.rows[0]['fetch_ms'] = 52.
        src.rows[6]['fetch_ms'] = 8.
        d = run(src)
        self.assertEqual(d['reason'],'mixed_direction')
        self.assertNotEqual(d['level'],'verified')
        self.assertNotIn('fetch',d['answer']['stages'])

    def test_reference_must_be_clean_on_both_sides(self):
        ref = window(1,0,('compute',))
        src = Source()
        d = Investigator(PROFILE).run(ref,src,segment=2,step_ms=70.)
        self.assertEqual((d['reason'],src.calls),('bad_reference',[]))

    def test_positive_step_is_not_absence(self):
        src = Source()
        src.rows[6]['compute_ms'] = 63.
        d = run(src)
        self.assertNotEqual(d['level'],'verified')
        self.assertIn(['fetch','compute'],d['candidates'])
