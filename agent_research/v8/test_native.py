from unittest import TestCase
from types import SimpleNamespace
from unittest.mock import Mock
from agent.verifier.completeness import Incomplete
from .native import step_window

class NativeTests(TestCase):
    def setUp(self):
        self.rows=[dict(_rank=i,local_step=j,step_duration_sec=.01,is_shadow=0,sampled=0)
                   for i in (0,1) for j in (3,4)]
        self.s=SimpleNamespace(client=Mock(),expected=2,check=Mock())
        self.meta=dict(nodes_queried=2,partial=False)
        self.s.client.call.return_value=dict(meta=self.meta,dataframe=dict(rows=self.rows))

    def test_projection(self):
        data=step_window(self.s,4,2)
        self.assertEqual(data[0,3],(.01,0,0))
        self.s.check.assert_called_once()
        self.s.client.call.assert_called_once()
        args,kw=self.s.client.call.call_args
        self.assertEqual(args,('cluster_query',))
        self.assertIn('WHERE local_step BETWEEN 3 AND 4',kw['sql'])
        self.assertEqual(kw['limit'],5)

    def test_invalid_watermark(self):
        for x,n in [('1 OR 1',1),(True,1),(1,4),(4,0),(5000,3000)]:
            with self.assertRaises(ValueError):step_window(self.s,x,n)
        self.s.client.call.assert_not_called()

    def test_membership_and_partial(self):
        self.meta['partial']=True
        with self.assertRaises(Incomplete):step_window(self.s,4,2)
        self.meta.update(partial=False,nodes_queried=1)
        with self.assertRaises(Incomplete):step_window(self.s,4,2)

    def test_alignment(self):
        row=self.rows.pop()
        with self.assertRaises(Incomplete):step_window(self.s,4,2)
        for update in [dict(_rank=0),dict(local_step=1),dict(_rank=-1),
                       dict(step_duration_sec=float('nan')),dict(sampled=2)]:
            self.rows.append(dict(row,**update))
            with self.assertRaises(Incomplete):step_window(self.s,4,2)
            self.rows.pop()
