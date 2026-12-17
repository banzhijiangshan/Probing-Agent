import unittest,time,json
from pathlib import Path
from . import Investigator
from .sql import Resident,investigate

class Stub:
    def __init__(self):
        self.rows=[dict(rank=k,_rank=k,tick=t,segment=2,captured=int(time.time()),
                    job_scope='job',observer_ms=0.,ar_ms=1+40*k,fetch_ms=41-40*k,
                    compute_ms=10.,dispatch_ms=1.) for k in (0,1) for t in range(6)]
        self.meta=dict(nodes_queried=2,partial=False)
        self.calls=[]
    def call(self,action,**kwargs):
        self.calls.append((action,kwargs))
        return dict(meta=self.meta,dataframe=dict(rows=self.rows))

class Read(unittest.TestCase):
    def setUp(self):
        self.client=Stub()
        self.ref=[dict(r,segment=1,ar_ms=1.) for r in self.client.rows]
        self.agent=Investigator(json.loads(Path('runs/q9/profile.json').read_text()),scope='job')
    def diagnose(self,budget=.75):
        opts=dict(step_ms=60.,max_loss=budget,deadline_ms=1600.,timer_ms=600.,followup_weight=0.)
        plan=self.agent.plan(**opts)
        return investigate(self.agent,Resident(self.client,'job',2),self.ref,plan=plan,**opts)
    def test_read(self):
        d=self.diagnose()
        self.assertEqual(d['level'],'verified')
        self.assertEqual(d['answer']['late'],0)
        self.assertEqual(d['answer']['stages'],['fetch'])
        self.assertEqual(len(self.client.calls),1)
        tool,params=self.client.calls[0]
        self.assertEqual(tool,'cluster_query')
        self.assertIn('WHERE segment=2',params['sql'])
        self.assertNotIn('SELECT *',params['sql'])
    def test_scope_age_rank(self):
        for invalid in (dict(job_scope='old'),dict(captured=1),dict(_rank=1),
                        dict(observer_ms=float('nan')),dict(segment=5),dict(tick=2)):
            self.client=Stub()
            self.client.rows[0].update(invalid)
            self.assertEqual(self.diagnose()['level'],'unknown')
    def test_partial(self):
        self.client.meta['partial']=True
        self.assertEqual(self.diagnose()['reason'],'invalid_evidence')
    def test_intervention(self):
        self.client.rows[1]['observer_ms']=.1
        self.assertEqual(self.diagnose()['reason'],'observer_exposure')
    def test_missing(self):
        self.client.rows[0]['fetch_ms']=-1.
        self.assertEqual(self.diagnose()['level'],'rank')
        self.assertEqual(len(self.client.calls),1)
    def test_cost(self):
        self.assertEqual(self.diagnose(.01)['level'],'unknown')
        self.assertFalse(self.client.calls)
    def test_members_and_stale(self):
        self.client.meta['nodes_queried']=1
        self.assertEqual(self.diagnose()['level'],'unknown')
    def test_missing_receipt(self):
        self.client.rows[2].pop('observer_ms')
        self.assertEqual(self.diagnose()['level'],'unknown')
