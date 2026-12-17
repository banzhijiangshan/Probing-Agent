import unittest
from ..v9 import test_sql
from . import Investigator,Resident,investigate
from unittest.mock import Mock
from pathlib import Path
import json

class Conflict(unittest.TestCase):
    def setUp(self):
        test_sql.Transactions.setUp(self)
        self.engine=Investigator(json.loads(Path('runs/q9/profile.json').read_text()),scope='job')
        self.opts.update(max_loss=2.)
        self.plan=self.engine.plan(**self.opts)
        self.tail=[dict(r,segment=3) for r in self.rows]
        self.reverse(self.rows,2)

    def reverse(self,rows,t):
        for r in rows:
            if r['tick']==t:
                r.update(fetch_ms=5+40*r['rank'],ar_ms=41-40*r['rank'])

    def query(self,ready=True):
        self.client.call.side_effect=[dict(meta=dict(partial=False,nodes_queried=2),
                                      dataframe=dict(rows=x)) for x in [self.rows,self.tail]]
        src=Resident(self.client,'job',2)
        return investigate(self.engine,src,self.ref,plan=self.plan,
                           ready=(lambda seg,remaining:ready) if ready is not None else None,**self.opts)

    def test_recurrence(self):
        d=self.query()
        self.assertEqual((d['level'],d['answer']['late'],d['answer']['stages']),('verified',0,['fetch']))
        self.assertEqual(d['conflict']['exception'],dict(tick=2,late=1,stages=['fetch']))
        self.assertEqual((d['requests'],self.engine.revision,self.engine.last_segment),(2,1,3))

    def test_edge(self):
        for r in self.rows:r['tick']=(r['tick']+3)%6
        d=self.query()
        self.assertEqual((d['level'],d['requests']),('unknown',1))

    def test_two(self):
        self.reverse(self.rows,4)
        self.assertEqual(self.query()['requests'],1)

    def test_disagree(self):
        for t in range(6):self.reverse(self.tail,t)
        d=self.query()
        self.assertEqual((d['level'],d['conflict']['status']),('unknown','disagrees'))

    def test_unaligned(self):
        self.rows[2]['fetch_ms']=99
        self.assertEqual(self.query()['requests'],1)

    def test_stale(self):
        self.tail[1]['captured']-=5
        self.assertEqual(self.query()['level'],'unknown')

    def test_budget(self):
        self.opts['max_loss']=.75
        self.plan=self.engine.plan(**self.opts)
        self.assertEqual(self.query()['conflict']['status'],'budget')

    def test_unavailable(self):
        self.assertEqual(self.query(False)['level'],'unknown')
        self.client.call.assert_called_once()

    def test_partial(self):
        self.tail.pop()
        self.assertEqual(self.query()['level'],'unknown')

    def test_no_holdout(self):
        d=self.query(None)
        self.assertEqual((d['conflict']['status'],d['level']),('unconfirmed','unknown'))

    def test_contaminated(self):
        self.tail[2]['observer_ms']=1
        self.assertEqual(self.query()['level'],'unknown')

    def test_quiet_outlier(self):
        for r in self.rows:r.update(ar_ms=1.,fetch_ms=5.)
        self.rows[2]['ar_ms']=53.
        self.assertEqual(self.query()['level'],'unknown')

    def test_one_unexplained_wait(self):
        self.rows[2].update(ar_ms=1.,fetch_ms=45.)
        self.rows[8].update(ar_ms=105.,fetch_ms=5.)
        self.assertEqual(self.query()['level'],'unknown')

    def test_clean(self):
        self.rows=self.tail
        for r in self.rows:r.update(segment=2)
        d=self.query()
        self.assertEqual((d['level'],d['requests']),('verified',1))

    def test_wrong_scope(self):
        self.tail[3]['job_scope']='other'
        self.assertEqual(self.query()['level'],'unknown')

    def test_detected_deadline(self):
        src=Resident(self.client,'job',2)
        def ready(*args):
            src.start-=10
            return True
        d=investigate(self.engine,src,self.ref,plan=self.plan,ready=ready,**self.opts)
        self.assertTrue(d['over_time'])
        self.assertEqual(d['level'],'unknown')
        self.client.call.assert_called_once()
