import unittest
from agent_research.v2.test_verify import window
from agent_research.v3 import Policy,investigate

def profile():
    return dict(ms=dict(phases=5,submit=5,sample=600),
                loss=dict(phases=.2,submit=.1,sample=1.2),sample_match=.93,
                stages=[['fetch'],['compute'],['dispatch'],['dispatch','fetch']])

def rows(ok):
    return {a:'ok' if a in ok else 'timeout' for a in ('phases','submit','sample')}


class PolicyTests(unittest.TestCase):
    def ask(self,p,stages=('fetch',),b=3,**options):
        x=window(2,0,stages)
        def read(a):return 'ok',window(3,0,stages) if a=='sample' else x
        return investigate(p,x,window(1),read,b,**options)

    def test_value_depends_on_recent_observations(self):
        p=Policy(profile(),[rows(['sample'])]*50)
        self.assertEqual(self.ask(p)['events'][0]['action'],'sample')
        p=Policy(profile(),[rows(['phases','submit','sample'])]*50)
        self.assertEqual(self.ask(p)['events'][0]['action'],'phases')

    def test_limits(self):
        p=Policy(profile(),[rows(['sample'])]*50)
        for args in [dict(max_loss=.5),dict(deadline_ms=100)]:
            self.assertNotIn('sample',[e['action'] for e in self.ask(p,**args)['events']])
        self.assertEqual(self.ask(p,max_loss=0)['events'],[])
        self.assertEqual(self.ask(p,b=0)['events'],[])

    def test_conservative_stop(self):
        p=Policy(profile(),[],order=['phases','submit','sample'])
        self.assertEqual(self.ask(p)['cost'],2)
        s=self.ask(p,('dispatch','fetch'))
        self.assertEqual(s['cost'],3)
        self.assertEqual(set(s['answer']['stages']),{'dispatch','fetch'})
        self.assertFalse(self.ask(p,('dispatch','fetch'),b=2)['answer']['stages'])

    def test_inconsistent_window(self):
        p=Policy(profile(),[],order=['phases','submit','sample'])
        x=window(2,1,['fetch'])
        s=investigate(p,x,window(1),lambda a:('ok',window(5,1,['fetch'])),3)
        self.assertFalse(s['answer']['stages'])

    def test_online_partial(self):
        from agent_research.v3.online import Recent
        recent=Recent(profile(),[rows(['phases','submit','sample'])]*10)
        old=recent.snapshot()
        for _ in range(6):
            recent.observe(dict(phases='partial'))
        new=recent.snapshot()
        self.assertGreater(old.chance('phases',{}),new.chance('phases',{}))
        self.assertGreater(new.chance('sample',{}),.5)
        self.assertEqual(old.plan({},{},3,2500,3)[0],'phases')
        self.assertEqual(new.plan({},{},3,2500,3)[0],'sample')
        with self.assertRaises(ValueError):recent.observe(dict(root='ok'))

    def test_deadline(self):
        x=window(2,1,['fetch'])
        t=[0.]
        def read(a):
            t[0]+=5.
            return 'ok',x
        p=Policy(profile(),[],['phases','submit','sample'])
        s=investigate(p,x,window(1),read,clock=lambda:t[0])
        self.assertEqual(s['reason'],'deadline')
        self.assertEqual(s['cost'],2)
        self.assertFalse(s['answer']['stages'])

    def test_unobserved_sampler_keeps_prior_when_pilot_has_no_failure(self):
        from agent_research.v3.online import Recent
        r=Recent(profile(),[rows(['phases','submit','sample'])]*10)
        prior=r.snapshot().chance('sample',{})
        r.observe({'phases':'partial'})
        self.assertAlmostEqual(prior,r.snapshot().chance('sample',{}))
