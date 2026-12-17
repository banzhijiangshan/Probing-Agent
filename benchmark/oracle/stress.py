"""Exhaust all binary availability combinations, without exposing them to the policy."""
from itertools import combinations
from collections import defaultdict
from pathlib import Path
import json
from . import enumerate_paths,proves
from .. import CAPTURES,CONF
from ..datasets import windows
from ..evaluation.truth import labels
from ..observation_masks import COST,observe
from agent_research import Investigator


def evaluate():
    # One real HCCL collection, no new independent jobs.
    folder=CAPTURES/CONF['captures'][-1]
    data=windows(folder)
    gold=labels(folder)
    dest=Path('runs/q6')
    totals=defaultdict(lambda:dict(n=0,correct=0,possible=0,wrong=0,partial=0,spent=0))
    with (dest/'stress.jsonl').open('w') as stream:
        for count in range(5):
            for failures in combinations(COST,count):
                for t,value in data.items():
                    if gold[t]=='healthy':continue
                    initial,source=observe(value,'O01')
                    for a in failures:source[a]={'status':'timeout'}
                    for b in (3,6):
                        feasible=any(proves(initial,{a:source[a] for a in path},gold[t])
                                     for path in enumerate_paths([],b))
                        for policy in ('adaptive','independent','sample_first','fixed','gain','cheap'):
                            called=[]
                            def read(action):
                                assert action not in called and action in COST
                                called.append(action)
                                assert sum(COST[x] for x in called)<=b
                                return source[action]
                            s=Investigator(policy).run(initial,read,b)
                            answer=s['answer']['unique']
                            key=f'{b}/{policy}'
                            for group in ('all','no_sample' if 'sample' in failures else 'sample_available'):
                                row=totals[key+'/'+group]
                                row['n']+=1
                                row['correct']+=answer==gold[t]
                                row['wrong']+=bool(answer and answer!=gold[t])
                                row['possible']+=feasible
                                row['partial']+=s['status']=='partial'
                                row['spent']+=s['cost']
                            print(json.dumps(dict(t=t,failures=failures,key=key,path=called,
                               possible=feasible,answer=answer,truth=gold[t])),file=stream)
    (dest/'stress.json').write_text(json.dumps(totals,indent=2))
    for k,v in totals.items():
        if k.endswith('/all') or ('adaptive' in k and 'no_sample' in k):print(k,v)

if __name__=='__main__':
    evaluate()
