import unittest
from agent.tools.signals import Snapshot
from agent_next import Investigator


def sample(n=24):
    return [dict(rank=k,_rank=k,_host="node",_addr=str(k),iteration=i,captured=100+i/4,
                 allocated_mb=12000,reserved_mb=15500,free_mb=30000,total_mb=65000,
                 ooms=0,fetch_ms=1,dispatch_ms=0,compute_ms=100,ar_ms=4)
            for i in range(n) for k in range(4)]


def delay(data,k,ticks,key='fetch_ms',wait=True):
    for r in data:
        if r['iteration'] in ticks:
            if r['rank']==k:
                r[key]+=100
            elif wait:
                r['ar_ms']+=100


def run(data,**kw):
    return Investigator().diagnose(Snapshot(dict(steps=data),4,107),**kw)


def pairs(s):
    return [(r['kind'],r['ranks']) for r in s['causes']]


class Tests(unittest.TestCase):
    def test_growth(self):
        for slope in (.5,1,2,4,6,14):
            a=sample()
            for x in a:
                if x['rank'] in (0,1):
                    x['allocated_mb']+=slope*x['iteration']
            self.assertEqual(pairs(run(a)),[('memory_growth',[0,1])])

    def test_normals(self):
        for fn in (lambda i:3*(i%4),lambda i:8*min(i,12),lambda i:100*(i==22),
                   lambda i:1*(i%2),lambda i:i*(i<23),lambda i:0):
            a=sample()
            for x in a:
                x['allocated_mb']+=fn(x['iteration'])
                x['reserved_mb']+=3*x['iteration']
            self.assertEqual(pairs(run(a)),[])

    def test_multi(self):
        a=sample()
        delay(a,1,[14,20])
        for x in a:
            if x['rank']==3:x['allocated_mb']+=x['iteration']
        self.assertCountEqual(pairs(run(a)),[('dataloader',[1]),('memory_growth',[3])])

    def test_intermit(self):
        a=sample()
        delay(a,0,[14,19],'compute_ms')
        self.assertEqual(pairs(run(a)),[('compute',[0])])

    def test_no_peers(self):
        for ticks,wait in [([16,20],False),([22],True),([1,8],True)]:
            a=sample()
            delay(a,1,ticks,wait=wait)
            self.assertEqual(pairs(run(a)),[])

    def test_invalid(self):
        for a in (sample()[:-1],sample()+sample()[-1:],sample()[1:]):
            s=run(a)
            self.assertEqual(s['status'],'abstain')
            self.assertFalse(s['causes'])
        a=sample()
        a[0]['_host']='different'
        self.assertEqual(run(a)['status'],'abstain')

    def test_group_baseline(self):
        ref=sample(6)
        for x in ref:x['ar_ms']=38 if x['rank'] else 60
        a=sample()
        for x in a:x['ar_ms']=81
        self.assertEqual(pairs(run(a,reference=ref)),[('communication',[0,1,2,3])])
        for x in a:x['ar_ms']=41
        self.assertEqual(pairs(run(a,reference=ref)),[])
        for x in ref:x['_host']='changed'
        self.assertEqual(pairs(run(a,reference=ref)),[])

    def test_missing_and_stale(self):
        for data,at in [(dict(steps=sample(),partial=True),107),(dict(steps=sample()),300)]:
            s=Investigator().diagnose(Snapshot(data,4,at))
            self.assertEqual(s['status'],'abstain')
            self.assertFalse(s['causes'])

    def test_sparse_signals_require_history(self):
        a=sample(64)
        delay(a,3,[19,39,59])
        for x in a:
            if x['rank']==2:x['allocated_mb']+=2*(x['iteration']//4)
        class History(Snapshot):
            def history(self,end):
                assert end==63
                return a
        obs=History(dict(steps=a[-96:]),4,116)
        s=Investigator().diagnose(obs)
        self.assertCountEqual(pairs(s),[('memory_growth',[2]),('dataloader',[3])])
        self.assertEqual([x.get('steps') for x in s['trace'] if x.get('action')=='history'],[64])
        s=Investigator().diagnose(obs,budget=2)
        self.assertLessEqual(s['cost'],2)
        self.assertEqual(pairs(s),[])

    def test_history_integrity(self):
        a=sample(40)
        delay(a,1,[31,34])
        for bad in [a[:-1],[dict(x,ar_ms=80) for x in a],[]]:
            class History(Snapshot):
                def history(self,end):
                    return bad
            s=Investigator().diagnose(History(dict(steps=a[-96:]),4,111))
            self.assertEqual(s['status'],'abstain')

    def test_partial_mcp_history(self):
        from unittest.mock import Mock
        from agent_next import Live
        from agent.verifier.completeness import Incomplete
        obs=Live('http://127.0.0.1/mcp',4)
        obs.client=Mock()
        for meta in [dict(nodes_queried=4,partial=True),dict(nodes_queried=3,partial=False)]:
            obs.client.call.return_value=dict(meta=meta,dataframe=dict(rows=[]))
            with self.assertRaises(Incomplete):obs.history(30)
        with self.assertRaises(Incomplete):obs.history('1 OR TRUE')
