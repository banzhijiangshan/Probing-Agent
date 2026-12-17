import unittest
from benchmark.oracle import pairwise,analyze
from benchmark.oracle.demo import investigate


class Milestone(unittest.TestCase):
    def test_indistinguishable_and_no_direct_proof_differ(self):
        def dispatch_or_fetch(k):
            return dict(rank0_ms=80,rank1=dict(prep=80,ar=0,fetch=80*k,compute=0,
                        dispatch=80*(1-k)),hits=dict(fetch=40*k,compute=0,dispatch=40*(1-k)))
        data={0:dispatch_or_fetch(0),1:dispatch_or_fetch(1)}
        truth={0:'dispatch',1:'fetch'}
        self.assertTrue(pairwise(data,truth,'O03',2)[0]['distinguishable'])
        self.assertEqual(analyze(data[0],'O03','dispatch',2)['reason'],'budget')
        self.assertEqual(pairwise(data,truth,'O06',7)[0]['reason'],'indistinguishable')

    def test_three_real_archive_paths(self):
        a,b,c=(investigate(4,m,6) for m in ('O01','O04','O06'))
        self.assertEqual(a['initial'],b['initial'])
        self.assertEqual(a['initial'],c['initial'])
        self.assertEqual(a['initial']['allreduce_ms_rounded'],80)
        self.assertEqual(a['answer']['unique'],b['answer']['unique'])
        self.assertEqual(b['answer']['unique'],'fetch')
        self.assertEqual(b['events'][0]['observation']['status'],'timeout')
        self.assertIsNone(c['answer']['unique'])
        self.assertEqual(c['answer']['late_rank'],1)
        self.assertEqual(c['reason'],'budget')
        d=investigate(4,'O06',7)
        self.assertEqual((d['reason'],d['status'],d['untried']),('unavailable','partial',{}))
