from agent.planner.investigator import investigate
from agent.tools.signals import Snapshot
import unittest


def sample(n=2):
    return dict(steps=[dict(rank=r,iteration=i,captured=100+i,fetch_ms=2,
                           compute_ms=4,dispatch_ms=1,ar_ms=2) for i in range(10) for r in range(n)])


class Investigation(unittest.TestCase):
    def check_case(self, data, expected, ranks=None, n=2, **kw):
        s=investigate(Snapshot(data,n,110),**kw)
        self.assertEqual(s['result']['verified'],expected,s)
        if ranks is not None:
            self.assertEqual(s['result']['ranks'],ranks)
        return s

    def test_normal(self):
        self.check_case(sample(),'healthy',[])

    def test_culprit_and_victims(self):
        for stage,kind in [('fetch','dataloader'),('compute','compute'),('dispatch','dispatch')]:
            for n in (2,4,8):
                d=sample(n)
                for row in d['steps']:
                    if row['iteration']>=6:
                        row[stage+'_ms' if row['rank']==n-1 else 'ar_ms']+=85
                self.check_case(d,kind,[n-1],n)

    def test_collective_and_short_noise(self):
        d=sample()
        for r in d['steps'][-2:]: r['ar_ms']=150
        self.check_case(d,'abstain')
        for r in d['steps'][-8:]: r['ar_ms']=150
        self.check_case(d,'communication',[0,1])

    def test_memory_not_cache(self):
        d=sample()
        for r in d['steps']:
            r.update(allocated_mb=500,reserved_mb=900+40*r['iteration'],total_mb=2000,free_mb=650,ooms=0)
        self.check_case(d,'healthy')
        for r in d['steps'][::2]: r['allocated_mb']+=30*r['iteration']
        self.check_case(d,'memory_growth',[0])
        d['steps'][-2]['ooms']=1
        self.check_case(d,'oom',[0])

    def test_heartbeat(self):
        d=dict(pulse=[dict(rank=r,captured=t,iteration=7,since=60,phase=('compute','collective')[r])
                      for t in (107,109) for r in range(2)])
        self.check_case(d,'hang',[0])
        for r in d['pulse']: r['phase']='collective'
        self.check_case(d,'collective_block',[0,1])
        d['pulse']=d['pulse'][:2]
        self.check_case(d,'abstain')

    def test_invalid(self):
        for key,value in [('captured',0),('fetch_ms',-1),('compute_ms',float('nan')),('rank',4)]:
            d=sample()
            d['steps'][-1][key]=value
            self.check_case(d,'abstain')
        self.check_case({'steps':sample()['steps'][::2]},'abstain')
        self.check_case({},'abstain')

    def test_collective_signatures(self):
        d=dict(flight=[dict(rank=k,snapshot_id=109*10**9,world_size=2,pg_id=0,
                            collective_seq_id=71,state='started',profiling_name='all_reduce',
                            time_created_ns=60*10**9) for k in (0,1)])
        self.check_case(d,'collective_block',[0,1])
        d['flight'][1]['profiling_name']='broadcast'
        self.check_case(d,'collective_mismatch',[0,1])
        d['flight'][1]['collective_seq_id']=70
        self.check_case(d,'abstain')
        d['flight'][1]['collective_seq_id']=71
        d['flight'][0]['state']='completed'
        self.check_case(d,'abstain')

    def test_native_memory(self):
        d=dict(memory=[dict(ts=i*1000000,device_id=rank,rank=rank,allocated_bytes=100,
                            reserved_bytes=300,free_bytes=200 if rank else 20,total_bytes=1000)
                       for rank in (0,1) for i in (107,108,109)])
        self.check_case(d,'memory_pressure',[0])
        d['memory'][-1]['rank']=3
        self.check_case(d,'abstain')

    def test_profile_capture(self):
        rows=[dict(rank=k,capture_id=i,ended_at_us=108000000+i,wall_us=100000,self_us=71000,
                   bucket_name='enumerate(DataLoader).__next__' if k else 'other')
              for k in range(2) for i in range(2)]
        self.check_case(dict(profile=rows),'dataloader',[1])

    def test_partial_trumps_findings(self):
        self.check_case(dict(sample(),partial=True),'abstain')
        self.check_case(dict(sample(),ranks=[0]),'abstain')
        d=sample()
        d['steps'].append(d['steps'][-1])
        self.check_case(d,'abstain')

    def test_stale_steps_during_live_stall(self):
        d=sample()
        for r in d['steps']: r['captured']-=70
        d['pulse']=[dict(rank=k,captured=t,since=5,phase='checkpoint' if k else 'collective',iteration=11)
                    for k in [0,1] for t in [108,109]]
        self.check_case(d,'hang',[1])
        for r in d['pulse']: r['captured']-=60
        self.check_case(d,'abstain')

    def test_bounded_bad_model(self):
        calls=[]
        def infer(q):
            calls.append(q)
            return {'text':'DROP TABLE'}
        s=self.check_case(sample(),'abstain',model=infer)
        self.assertEqual(len(calls),4)
        self.assertEqual(s['result']['reason'],'model_error')

    def test_dissent(self):
        d=sample()
        for r in d['steps']:
            r['fetch_ms' if r['rank'] else 'ar_ms']+=59
        replies=iter(['steps','communication','communication'])
        def infer(q):
            self.assertNotIn('peer_extra_wait_ms',q['prompt'])
            return {'text':next(replies)}
        self.check_case(d,'abstain',model=infer)
        replies=iter(['steps','communication','dataloader'])
        s=self.check_case(d,'dataloader',[1],model=infer)
        self.assertEqual(s['result']['reason'],'reviewed')

    def test_budget_and_parameter_limits(self):
        s=self.check_case({},'abstain',budget=1)
        self.assertEqual(len(s['events']),1)
        for kw in [dict(budget=0),dict(budget=7),dict(stall=-1),dict(stall=float('nan'))]:
            with self.assertRaises(ValueError):
                investigate(Snapshot({},2,110),**kw)

    def test_live_fail_closed(self):
        from agent.tools.signals import LiveSignals
        from agent.verifier.completeness import Incomplete
        from unittest.mock import Mock
        obs=LiveSignals("http://127.0.0.1/mcp",2)
        obs.client=Mock()
        for bad in [dict(partial=True),dict(nodes_failed=[1]),dict(nodes_queried=1),
                    dict(peer_batches_dropped=1)]:
            meta={"nodes_queried":2,"partial":False,**bad}
            obs.client.call.return_value=dict(meta=meta,dataframe=dict(rows=[]))
            with self.assertRaises(Incomplete):obs.read("memory")
        obs.client.call.return_value=dict(meta=dict(nodes_queried=2,partial=False),
                                           dataframe=dict(rows=[dict(rank=0,_rank=1)]))
        with self.assertRaises(Incomplete):obs.read("steps")
        with self.assertRaises(KeyError):obs.read("DROP TABLE foo")
