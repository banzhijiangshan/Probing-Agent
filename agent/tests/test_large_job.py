from unittest import TestCase
from agent.tests.test_investigation import sample
from agent.tools.signals import Snapshot
from agent.planner.investigator import investigate

class LargeJob(TestCase):
    def run_case(self,seq,comm=2,model=None,pulses=()):
        d=sample(4)
        d['pulse']=list(pulses)
        for r in d['steps']:
            a=seq[r['iteration']] if r['rank']==0 else 0
            r.update(compute_ms=147,ar_ms=comm,allocated_mb=13400+a,reserved_mb=14500,
                     total_mb=65536,free_mb=49000,ooms=0)
        return investigate(Snapshot(d,4,110),model=model,stall=2)['result']

    def test_small_retained_growth_large_base(self):
        for a in [range(0,120,12),[0,12,24,36,48,48,72,84,96,108]]:
            r=self.run_case(a)
            self.assertEqual((r['verified'],r['ranks']),('memory_growth',[0]))

    def test_normal_expensive_gradient_sync(self):
        self.assertEqual(self.run_case([0]*10,42)['verified'],'healthy')
        self.assertEqual(self.run_case([0]*10,149)['verified'],'communication')

    def test_released_spike_plateau_and_reservation(self):
        for a in [[0]*8+[210,0],[0,65,130,195,260,260,260,260,260,260],[0]*10]:
            self.assertEqual(self.run_case(a)['verified'],'healthy')

    def test_hang_review(self):
        pulses=[dict(rank=k,iteration=11,captured=t,phase='checkpoint' if k==3 else 'collective',since=100)
                for t in (108,109) for k in range(4)]
        replies=iter(['pulse','collective_block','hang'])
        r=self.run_case([0]*10,model=lambda q:{'text':next(replies)},pulses=pulses)
        self.assertEqual((r['verified'],r['ranks'],r['review']),('hang',[3],'hang'))

    def test_disagreement_remains_unresolved(self):
        answers=iter(['steps','healthy','healthy'])
        r=self.run_case(range(0,120,12),model=lambda q:{'text':next(answers)})
        self.assertEqual(r['verified'],'abstain')

    def test_same_group_reference(self):
        data=sample(4)
        for r in data['steps']:
            r.update(compute_ms=93,ar_ms=130,_host='worker',_addr=str(r['rank']))
        ref=[dict(r) for r in data['steps'][:20]]
        def decide(records):
            return investigate(Snapshot(data,4,110),reference=records)['result']['verified']
        self.assertEqual(decide(ref),'healthy')
        for bad in [ref[:-1],ref+[ref[0]],data['steps'][-20:],
                    [dict(r,_host='elsewhere') for r in ref]]:
            self.assertEqual(decide(bad),'communication')
        for r in data['steps']:
            r['ar_ms']=350
        self.assertEqual(decide(ref),'communication')

    def test_reference_does_not_mask_other_stages(self):
        d=sample(4)
        for r in d['steps']:
            r.update(compute_ms=93,ar_ms=130,_host='worker',_addr=str(r['rank']))
        ref=[dict(r) for r in d['steps'][:20]]
        for r in d['steps'][20:]:
            r['fetch_ms' if r['rank']==0 else 'ar_ms']+=115
        result=investigate(Snapshot(d,4,110),reference=ref)['result']
        self.assertEqual((result['verified'],result['ranks']),('dataloader',[0]))
        for r in d['steps']:
            r.update(allocated_mb=13400+16*r['iteration']*(r['rank']==3),reserved_mb=14500,
                     total_mb=65536,free_mb=49000,ooms=0,fetch_ms=2,ar_ms=130)
        result=investigate(Snapshot(d,4,110),reference=ref)['result']
        self.assertEqual((result['verified'],result['ranks']),('memory_growth',[3]))
