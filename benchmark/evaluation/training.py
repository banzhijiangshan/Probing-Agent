"""Score real timing captures after the observation-only call returns."""
import argparse,json,sys
from pathlib import Path
from collections import Counter
from agent.tools.signals import Snapshot
from agent.planner.investigator import investigate
from agent.models.local import Local

PLAN=[("dataloader",[0]),("compute",[1]),("dispatch",[0]),("communication",[0,1]),
      ("memory_growth",[1]),("healthy",[]),("hang",[0]),("dataloader",[1]),
      ("compute",[0]),("memory_growth",[0])]


VALIDATION=[("healthy",[]),("memory_growth",[0]),("dispatch",[1]),("dataloader",[0,1]),("compute",[0]),
      ("communication",[0,1]),("dataloader",[1]),("hang",[1]),("healthy",[]),("dispatch",[0]),
      ("compute",[1]),("memory_growth",[1]),("dataloader",[0]),("communication",[0,1]),("healthy",[])]

HOLDOUT=[("dataloader",[1]),("dispatch",[0]),("healthy",[]),("compute",[1]),("memory_growth",[0]),
      ("hang",[0]),("dispatch",[1]),("memory_growth",[1]),("communication",[0,1]),("healthy",[]),
      ("compute",[0]),("dataloader",[0]),("healthy",[]),("dataloader",[0,1]),("communication",[0,1]),("compute",[1])]

def windows(path):
    items=[json.loads(l) for l in Path(path).read_text().splitlines()]
    plan=HOLDOUT if len(items)==len(HOLDOUT) else VALIDATION if len(items)==len(VALIDATION) else PLAN
    assert [d['id'] for d in items]==list(range(1,len(plan)+1))
    for d,(label,ranks) in zip(items,plan):
        yield Snapshot(d['observations'],2,d['at']),label,ranks


def historical():
    from benchmark import CAPTURES,CONF
    from benchmark.evaluation.truth import labels
    for run in CONF['captures']:
        folder=CAPTURES/run
        data=json.loads((folder/'timings.json').read_text())
        for i,label in labels(folder).items():
            rows=[dict(iteration=r['tick'],**{k:r[k] for k in
                  ['rank','captured','ar_ms','compute_ms','dispatch_ms','fetch_ms']})
                  for r in data if r['trial']==i]
            yield Snapshot({'steps':rows},2,max(r['captured'] for r in rows)),('dataloader' if label=='fetch' else label),([] if label=='healthy' else [1])


def evaluate(cases,model=None):
    score=Counter()
    for i,(obs,label,ranks) in enumerate(cases):
        result=investigate(obs,stall=2,model=model)
        r=result['result']
        ok=r['verified']==label
        score.update(total=1,correct=int(ok),rank_and_type=int(ok and ranks==r['ranks']),
                     abstain=int(r['verified']=='abstain'),misdiagnosis=int(not ok and r['verified']!='abstain'),
                     actions=len(r['used']),normal=int(label=='healthy'),
                     false_alarm=int(label=='healthy' and r['verified'] not in ('healthy','abstain')))
        if model:
            score.update(model_correct=int(r['raw']==label))
        print(json.dumps(dict(index=i,truth=label,target=ranks,verified=r['verified'],ranks=r['ranks'],
                              raw=r['raw'],review=r.get('review'),used=r['used'],reason=r['reason'])),flush=True)
    print(json.dumps(dict(summary=score)),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--windows')
    parser.add_argument('--socket')
    a=parser.parse_args()
    evaluate(windows(a.windows) if a.windows else historical(),Local(a.socket) if a.socket else None)
