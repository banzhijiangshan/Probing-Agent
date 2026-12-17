import os
import tempfile
import time
import unittest
from unittest.mock import patch
from .lease import Gate, open_pair
from . import OnDemand


class Tracer:
    def __init__(self):
        self.log = []
    def enable_tracer(self):
        self.log.append('on')
    def disable_tracer(self):
        self.log.append('off')


class Link:
    expected = 2
    timeout = 8
    def __init__(self):
        self.client = self
        self.rows = [dict(_rank=r, depth=1, func=name) for r, name in enumerate(('backward','all_reduce'))]
        self.requests = 0
    def check(self):
        pass
    def call(self, method, **kw):
        assert method == 'cluster_query' and kw['cluster'] and 'python.backtrace' in kw['sql']
        self.requests += 1
        return dict(meta=dict(nodes_queried=2, partial=False), dataframe=dict(rows=self.rows))


def partial():
    return dict(level='rank', reason='source_missing', segment=4, missing=['compute'],
                answer=dict(late=0, waiter=1, stages=[]), wait_gap_ms=[52]*6, snapshot={})


class BurstTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = tmp.name
        self.probes = [Tracer(), Tracer()]
        self.gates = []
        for r, tracer in enumerate(self.probes):
            gate = Gate(self.path, 'job', r, cooldown_s=0)
            with patch.dict(os.environ, PROBING_VM_TRACER='0'), patch.dict('sys.modules', probing=tracer):
                gate.__enter__()
            self.addCleanup(gate.__exit__, None, None, None)
            self.gates.append(gate)
            gate.seal(4)
        self.live = Link()
        self.agent = OnDemand(self.live, 'job', self.path, window_ms=200, budget_ms=200)

    def test_no_escalation(self):
        for updates in (dict(level='verified'), dict(reason='invalid_evidence'),
                        dict(reason='conflicting_steps'), dict(wait_gap_ms=[10]*6),
                        dict(reason='loss_limit'), dict(reason='observer_exposure')):
            d = dict(partial(), **updates)
            self.assertFalse(self.agent.escalate(d)['queries'])
        self.assertFalse(self.probes[0].log)

    def test_success_and_stop(self):
        d = partial()
        report = self.agent.escalate(d)
        self.assertEqual(report['status'], 'corroborated')
        self.assertEqual(report['queries'], 2)
        self.assertEqual(report['hint'], 'compute')
        self.assertEqual(d, partial())
        self.assertEqual(self.live.timeout, 8)
        for t,g in zip(self.probes,self.gates):
            self.assertEqual(t.log, ['on', 'off'])
            self.assertGreater(g.seal(5), 0)
            self.assertEqual(g.seal(6), 0)
        self.assertEqual(self.agent.escalate(dict(d,segment=6))['status'], 'budget')

    def test_ttl_even_if_caller_stalls(self):
        with self.assertRaises(TimeoutError):
            with open_pair(self.path, 'job', 4, time.monotonic()+.09):
                time.sleep(.16)
                for t in self.probes:
                    self.assertEqual(t.log, ['on','off'])

    def test_partial_start_is_released(self):
        self.gates[1].seal(5)
        self.assertEqual(self.agent.escalate(partial())['status'], 'unavailable')
        self.assertEqual(self.probes[0].log, ['on', 'off'])
        self.assertFalse(self.probes[1].log)

    def test_timeout_and_coverage(self):
        self.live.rows.pop()
        self.assertEqual(self.agent.escalate(partial())['status'], 'incomplete')
        self.assertEqual(self.probes[0].log, ['on','off'])
        self.assertEqual(self.live.timeout, 8)

    def test_duplicate_new_segment_and_client_abort(self):
        agent = OnDemand(self.live, 'job', self.path, window_ms=200)
        with patch.object(self.live, 'call', side_effect=RuntimeError('reader gone')):
            self.assertEqual(agent.escalate(partial())['status'], 'unavailable')
        self.assertTrue(all(t.log==['on','off'] for t in self.probes))
        self.assertEqual(agent.escalate(partial())['status'], 'cooldown')
        self.assertEqual(agent.escalate(dict(partial(),segment=5))['status'], 'cooldown')
        self.assertEqual(agent.left,1150)

    def test_contradiction_aborts_without_attribution(self):
        self.live.rows[0]['func'],self.live.rows[1]['func']='all_reduce','forward'
        report = self.agent.escalate(partial())
        self.assertEqual(report['status'], 'conflicting')
        self.assertIsNone(report['hint'])

    def test_malformed_or_expired_lease(self):
        with self.assertRaises(ConnectionError):
            with open_pair(self.path,'wrong',4,time.monotonic()+.1):
                self.fail('scope')
        with self.assertRaises(TimeoutError):
            with open_pair(self.path,'job',4,time.monotonic()-1):
                self.fail('expired')
        self.assertFalse(self.probes[0].log)

    def test_no_owner_and_incomplete_sql(self):
        from agent.verifier.completeness import Incomplete
        with patch('agent_research.v12.review',side_effect=Incomplete('partial')):
            result=self.agent.diagnose(1,4)
        self.assertEqual(result['reason'],'invalid_evidence')
        self.assertEqual(result['burst']['queries'],0)
        agent=OnDemand(self.live, 'job')
        self.assertEqual(agent.escalate(partial())['status'],'disabled')
        with patch.dict(os.environ, PROBING_VM_TRACER='1'), self.assertRaises(RuntimeError):
            with Gate(self.path,'job',0):
                self.fail()

    def test_budget_limits(self):
        for opts in (dict(window_ms=10),dict(window_ms=601),dict(budget_ms=-1),dict(cooldown_s=-1)):
            with self.assertRaises(ValueError):
                OnDemand(self.live, 'job', self.path, **opts)
        self.assertEqual(OnDemand(self.live,'job',self.path,budget_ms=0).escalate(partial())['status'],'budget')

    def test_lossy_transport_is_never_retried(self):
        self.live.call=lambda *a,**kw: dict(meta=dict(partial=True,nodes_queried=2))
        r=self.agent.escalate(partial())
        self.assertEqual((r['queries'],r['status'],r['hint']),(1,'incomplete',None))

    def test_expired_reply_cannot_supply_evidence(self):
        original=self.live.call
        def delayed(*args,**kw):
            time.sleep(.215)
            return original(*args,**kw)
        self.live.call=delayed
        r=self.agent.escalate(partial())
        self.assertEqual((r['status'],r['hint']),('timeout',None))
        self.assertEqual(self.live.timeout,8)
        self.assertEqual(self.probes[0].log,['on','off'])
