import json,time,unittest
from pathlib import Path
from unittest.mock import Mock
from . import Investigator
from .sql import Resident,investigate

class Transactions(unittest.TestCase):
    def setUp(self):
        self.engine=Investigator(json.loads(Path('runs/q9/profile.json').read_text()),scope='job')
        self.opts=dict(step_ms=60.,max_loss=.75,deadline_ms=1600.,timer_ms=600.,followup_weight=0.)
        self.plan=self.engine.plan(**self.opts)
        self.rows=[dict(rank=i,_rank=i,segment=2,tick=j,captured=int(time.time()),job_scope='job',
                   observer_ms=0.,ar_ms=1+40*i,fetch_ms=45-40*i,compute_ms=10.,dispatch_ms=1.)
                   for i in (0,1) for j in range(6)]
        self.ref=[dict(r,segment=1,ar_ms=1.) for r in self.rows]
        self.client=Mock()
        self.client.call.return_value=dict(meta=dict(partial=False,nodes_queried=2),
                                           dataframe=dict(rows=self.rows))

    def run_query(self,seg=2,store=None):
        return investigate(self.engine,Resident(self.client,'job',seg),self.ref,plan=self.plan,store=store,**self.opts)

    def test_single_commit_and_replay(self):
        self.assertEqual(self.run_query()['level'],'verified')
        self.assertEqual(self.engine.model.n,1)
        with self.assertRaises(ValueError):self.run_query(3)
        self.plan=self.engine.plan(**self.opts)
        with self.assertRaises(ValueError):self.run_query()
        self.client.call.assert_called_once()

    def test_missing_stage(self):
        self.rows[0]['fetch_ms']=-1.
        self.assertEqual(self.run_query()['level'],'rank')
        self.assertEqual(self.engine.model.n,0)

    def test_pin_does_not_imply_delivery(self):
        self.engine.observe([dict(action='fused',status='timeout')])
        self.plan=self.engine.plan(**self.opts)
        self.assertEqual(self.plan['forecast'],'retain')
        store=Mock(scope='job')
        store.pin.return_value=('ok',200)
        self.client.call.side_effect=TimeoutError()
        self.assertEqual(self.run_query(store=store)['reason'],'missing_receipt')
        self.assertEqual(self.engine.model.n,1)
        store.release.assert_called_once()

    def test_cross_job(self):
        self.plan['job']='other'
        with self.assertRaises(ValueError):self.run_query()
        self.client.call.assert_not_called()
