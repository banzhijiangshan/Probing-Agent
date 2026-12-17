import unittest
from .verify import check
from .session import investigate
from .plan import Planner, Availability


def window(i,rank=0,stages=(),comm=0):
    return [dict(rank=k,segment=i,tick=t,ar_ms=comm+(60*len(stages) if k!=rank else 0),
        captured=123,sampled=1,**{s+u:(v if k==rank and s in stages else 0)
              for s in ('fetch','compute','dispatch') for u,v in [('_ms',60),('_hits',27)]})
            for k in range(2) for t in range(6)]


class Tests(unittest.TestCase):
    def test_joint_and_reversal(self):
        for k in (0,1):
            x=window(2,k,['fetch','compute'],50)
            d=check(x,window(1),timers=x)
            self.assertEqual((d['late'],d['waiter'],d['stages']),(k,1-k,['fetch','compute','collective']))

    def test_misleading(self):
        x=window(2,0,['fetch'])
        self.assertEqual(check(x,window(1),timers=window(2,0,['compute']),
            samples=window(3,0,['fetch']))['reason'],'conflict')
        self.assertEqual(check(x,window(1),samples=window(3))['reason'],'no_recurrence')
        self.assertEqual(check(x[:-1],window(1))['reason'],'invalid')
        self.assertEqual(check(x,window(1),timers=window(4))['reason'],'wrong_cut')

    def test_modes(self):
        p=Planner(Availability([{'submit','phases','peer'}]*40+[{'sample','peer'}]*20))
        x=window(2,1,['compute'])
        def read(a):
            if a=='sample':return 'ok',window(3,1,['compute'])
            raise TimeoutError()
        s=investigate(p,x,window(1),read,6)
        self.assertEqual(s['answer']['stages'],['compute'])
        self.assertLessEqual(s['cost'],6)
        self.assertEqual(investigate(p,x,window(1),read,0)['reason'],'incomplete')
        self.assertEqual(investigate(p,window(2),window(1),read,6)['cost'],0)
        self.assertEqual(investigate(p,x,window(1),lambda a:('timeout',[]))['reason'],'incomplete')
        self.assertEqual(investigate(p,x,window(1),lambda a:('ok',x))['answer']['stages'],['compute'])

    def test_incomplete_history(self):
        with self.assertRaises(ValueError): Availability([dict(peer='ok')])
