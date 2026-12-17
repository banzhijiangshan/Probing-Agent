"""Observer sees only arm and service contract. No label data is passed to the policy."""
from pathlib import Path
import json,random,secrets,sys
ROOT=Path('runs/q9')

def draw(mode):
    dest=ROOT/mode
    dest.mkdir()
    seed=secrets.randbits(63)
    rng=random.Random(seed)
    plans,arms=[],[]
    pilot=mode=='pilot'
    n=10 if pilot else 24
    scenarios=[['fetch'],['compute'],['dispatch'],['fetch','dispatch'],['fetch','compute'],
        ['dispatch'],['fetch'],['compute'],['dispatch','compute'],['dispatch'],[],[]]*2
    rng.shuffle(scenarios)
    for block in range(n):
        stages=scenarios[block]
        task=dict(stages=stages,rank=rng.randrange(2),ms=rng.randint(43,62),
                  traffic=rng.choice([0,68]) if len(stages)<2 else 0,block=block,
                  missing=[],transient=False)
        contract=dict(arm_ms=250.,timer_ms=180.,deadline_ms=2300.,max_loss=2.5)
        if pilot:
            task.update(stages=[[],['compute'],['dispatch'],['fetch'],['dispatch','fetch']][block%5],traffic=0)
            group=['base','inspect','reserve','audit']
        else:
            group=['base','timers_first','reserve_first','dynamic','fused']
            if mode=='blindb':
                task['missing']=(['phases','submit'] if block in range(4,12)
                                 else ['phases'] if block in range(15,21) else [])
                contract.update(arm_ms=rng.choice([17.,22.,28.]),timer_ms=rng.choice([19.,30.,60.]))
            else:
                contract.update(arm_ms=rng.choice([65.,120.,180.]),timer_ms=120.)
            task['transient']=block in (2,9,14,19)
            if mode=='blindb' and block in (5,10) and stages:
                task['changed']=[{'fetch':'compute','compute':'dispatch','dispatch':'fetch'}[x] for x in stages]
            if block in (1,13,22):contract['max_loss']=.75
            if block in (7,16):contract['deadline_ms']=210.
        rng.shuffle(group)
        plans.extend([task]*len(group))
        arms.extend([dict(policy=p,**contract) for p in group])
    for key,obj in [('seed',seed),('plan',plans),('arms',arms)]:
        out=dest/(key+'.json')
        out.write_text(json.dumps(obj))
        out.chmod(0o400)

if __name__=='__main__':draw(sys.argv[1])
