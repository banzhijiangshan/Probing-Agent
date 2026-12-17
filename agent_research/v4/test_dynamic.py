import unittest
from agent_research.v2.test_verify import window
from agent_research.v4 import Investigator


def profile():
    return dict(loss=dict(inspect=1.,reserve=.2,audit=3.),
                durations=dict(timers=[12.]*8,arm=[.1]*8),sample_prior=.88)


def task(stage='fetch',timers='ok',future='fetch',engine=None,**kw):
    now=[5.]
    calls=[]
    sample=window(3,1,[future]) if future else window(3)
    first=window(2,1,[stage])
    for x in first:x['wall_ms']=70
    def issue(a):
        calls.append(a)
        if a=='timers':
            now[0]+=12
            if isinstance(timers,Exception):raise timers
            return timers,window(2,1,[stage]) if timers=='ok' else []
        if a=='collect':
            now[0]=700
            return 'ok',sample
        return 'ok',[]
    d=(engine or Investigator(profile())).run(first,window(1),issue,
                    elapsed=lambda:now[0],**kw)
    return calls,d


class TestPolicy(unittest.TestCase):
    def test_slack(self):
        self.assertEqual(task(arm_ms=80)[0],['timers'])
        self.assertEqual(task(arm_ms=10)[0],['arm','timers','cancel'])

    def test_fallback(self):
        for error in ('partial',TimeoutError()):
            path,d=task(timers=error,arm_ms=10)
            self.assertEqual(path,['arm','timers','collect'])
            self.assertEqual(d['level'],'provisional')
            self.assertEqual(d['answer']['stages'],['fetch'])

    def test_stopping(self):
        for opts in [dict(max_loss=0),dict(deadline_ms=4),dict(timer_ms=1,arm_ms=1)]:
            path,d=task(**opts)
            self.assertEqual(path,[])
            self.assertEqual(d['level'],'unknown' if 'deadline_ms' in opts else 'rank')
        path,d=task(timers='partial',deadline_ms=150)
        self.assertNotIn('collect',path)
        self.assertEqual(d['level'],'rank')

    def test_recurrence(self):
        path,d=task(timers='timeout',future=None)
        self.assertEqual(d['level'],'rank')
        self.assertEqual(d['reason'],'no_recurrence')
        _,d=task(timer_ms=1,future='compute')
        self.assertEqual(d['level'],'provisional')

    def test_budget(self):
        path,d=task(max_loss=.15,arm_ms=10)
        self.assertEqual(path,['timers'])
        self.assertEqual(d['level'],'verified')

    def test_expired(self):
        path,d=task(timer_ms=9,arm_ms=70)
        self.assertNotIn('timers',path)
        self.assertEqual(d['level'],'provisional')

    def test_bad_cut_and_cancel(self):
        initial=window(2,1,['fetch'])
        for r in initial:r['wall_ms']=70
        calls=[]
        def issue(a):
            calls.append(a)
            return 'ok',window(4,1,['fetch'])
        d=Investigator(profile()).run(initial,window(1),issue,elapsed=lambda:5.,arm_ms=10)
        self.assertEqual(d['reason'],'invalid_evidence')
        self.assertEqual(calls,['arm','timers','cancel'])

    def test_consistency(self):
        x=window(2,1,['compute'])
        for r in x:r['wall_ms']=70
        def read(a):
            if a=='timers':
                bad=window(2,1,['compute'])
                for r in bad:r['compute_ms']=-1
                return 'partial',bad
            return 'ok',window(3,1,['fetch'])
        d=Investigator(profile()).run(x,window(1),read,elapsed=lambda:5.)
        self.assertEqual(d['reason'],'conflict')
        self.assertEqual(d['level'],'rank')

    def test_history_and_control(self):
        engine=Investigator(profile())
        first=task(engine=engine,timers='partial')[1]
        second=task(engine=engine)[1]
        self.assertLess(second['forecast']['p_timer'],first['forecast']['p_timer'])
        self.assertEqual(Investigator(profile()).run(window(2),window(1),
                          lambda _:self.fail(),elapsed=lambda:0)['reason'],'quiet')
        with self.assertRaises(ValueError): task(max_loss=-1)
