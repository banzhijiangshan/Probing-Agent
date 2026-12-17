import unittest
from agent_research import Investigator
from benchmark.environments import Episode
from benchmark.oracle import enumerate_paths

def demo(cause='dispatch',mask='O01',budget=6):
    keys=('fetch','compute','dispatch')
    s=dict(rank0_ms=80,rank1=dict(prep=81,ar=.3,**{k:80 if k==cause else 0 for k in keys}),
           hits={k:38 if k==cause else 0 for k in keys})
    return Episode(s,mask,budget)


class Tests(unittest.TestCase):
    def ask(self, ep, **kw):
        state=Investigator(**kw).run(ep.initial,ep.step,ep.remaining)
        self.assertEqual(state['remaining'],ep.remaining)
        self.assertEqual([x['action'] for x in ep.log],[x['action'] for x in state['events']])
        return state

    def test_three_stages(self):
        for label in ('fetch','compute','dispatch'):
            s=self.ask(demo(label))
            self.assertEqual(s['answer']['unique'],label)
            self.assertEqual(s['answer']['late_rank'],1)

    def test_failure_switch(self):
        s=self.ask(demo(mask='O04'))
        self.assertEqual([e['action'] for e in s['events']],['phases','sample','peer'])
        self.assertEqual(s['events'][0]['after']['remaining'],['fetch','compute','dispatch'])
        self.assertEqual(s['answer']['unique'],'dispatch')
        self.assertEqual(s['remaining'],0)

    def test_low_budget(self):
        s=self.ask(demo(mask='O04',budget=3))
        self.assertEqual(s['events'][0]['action'],'sample')
        self.assertEqual(s['answer']['unique'],'dispatch')
        self.assertEqual(self.ask(demo(budget=0))['reason'],'budget')

    def test_partial(self):
        s=self.ask(demo(mask='O06'))
        self.assertEqual(s['answer']['level'],'rank')
        self.assertEqual(s['answer']['late_rank'],1)
        self.assertIsNone(s['answer']['unique'])
        for m in ['O02','O05']:
            s=self.ask(demo(mask=m))
            self.assertEqual(s['answer']['level'],'symptom')
            self.assertIsNone(s['answer']['late_rank'])

    def test_visible_conflict(self):
        ep=demo(mask='O00')
        ep.initial['visible']['sample']['data']['hits']['compute']=41
        s=self.ask(ep)
        self.assertEqual(s['reason'],'conflict')
        self.assertIsNone(s['answer']['unique'])

    def test_no_elimination_only(self):
        s=self.ask(demo(mask='O03',budget=2))
        self.assertIsNone(s['answer']['unique'])

    def test_oracle(self):
        self.assertEqual(len(list(enumerate_paths([],7))),65)
        self.assertEqual(list(enumerate_paths([],0)),[()])
        self.assertEqual(list(enumerate_paths(['submit','peer'],2)),[(),('phases',)])

    def test_clocks(self):
        t=[0]
        ep=demo('fetch')
        def read(a):
            t[0]=11
            return ep.step(a)
        s=Investigator(clock=lambda:t[0]).run(ep.initial,read,6,deadline_ms=10)
        self.assertEqual(s['reason'],'deadline')
        self.assertIsNone(s['answer']['unique'])

    def test_timeout_exception(self):
        ep=demo('compute')
        def read(a):
            if a=='phases':raise TimeoutError()
            return ep.step(a)
        s=Investigator().run(ep.initial,read,6)
        self.assertEqual(s['remaining'],0)
        self.assertEqual(s['answer']['unique'],'compute')

    def test_reserve_last_direct_proof(self):
        s=self.ask(demo(mask='O03'))
        self.assertEqual(s['answer']['unique'],'dispatch')
        self.assertEqual(s['events'][-1]['action'],'sample')

    def test_bad_or_mismatched_observations(self):
        ep=demo()
        for obs in [dict(status='ok',rank=0,data=dict(fetch_ms=80,compute_ms=0)),
                    dict(status='ok',rank=1,data=dict(fetch_ms=float('nan'),compute_ms=0))]:
            s=Investigator().run(ep.initial,lambda _:obs,2)
            self.assertIsNone(s['answer']['unique'])

    def test_bad_model_action_is_not_executed(self):
        ep=demo()
        s=Investigator('model',adviser=lambda *a:'outside').run(ep.initial,ep.step,6)
        self.assertFalse(ep.log)
        self.assertEqual(s['reason'],'invalid_action')

    def test_oracle_after_timeout(self):
        from benchmark.oracle import analyze
        raw={'rank0_ms':80,'rank1':dict(fetch=80,compute=0,dispatch=0,prep=80,ar=0),
             'hits':dict(fetch=38,compute=0,dispatch=0)}
        self.assertEqual(analyze(raw,'O04','fetch',3)['min_extra'],3)
        self.assertEqual(analyze(raw,'O04','fetch',3,['phases'])['reason'],'budget')
        self.assertEqual(analyze(raw,'O06','fetch',7)['reason'],'no_positive_proof')
