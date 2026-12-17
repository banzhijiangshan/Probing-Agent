"""Reproducible replay, strictly separate forecasting from privileged scoring."""
import json
from pathlib import Path
import sys
from itertools import product
from collections import defaultdict
from agent_research import Investigator
from agent_research.evidence import COST as public_cost
from agent_research.planner import POLICIES
from .. import CAPTURES,CONF
from ..datasets import windows
from ..environments import Episode
from ..observation_masks import MASKS,COST
from ..evaluation.truth import labels
from . import analyze,pairwise

BUDGETS=(0,3,6,7)


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def line(f,data):
    f.write(json.dumps(data,ensure_ascii=False,separators=(',',':'))+'\n')


def predict(out,model=None):
    assert public_cost==COST
    policies=POLICIES[:-1]
    if model:
        from agent.models.local import Local
        from agent_research.model import QwenPolicy
        m=Local(model)
        assert m.info['device'].startswith('npu') and m.info['model']=='Qwen3.6-27B'
        write(out/'model.json',m.info)
        adviser=QwenPolicy(m)
        policies=['model']
    else:
        adviser=None
    with (out/'traces.jsonl').open('x') as stream:
        for run in CONF['captures']:
            data=windows(CAPTURES/run)
            for t,mask,b,policy in product(data,MASKS,BUDGETS,policies):
                for seed in (range(10) if policy=='random' else [0]):
                    ep=Episode(data[t],mask,b)
                    state=Investigator(policy,seed,adviser=adviser).run(ep.initial,ep.step,b)
                    assert state['remaining']==ep.remaining
                    line(stream,dict(run=run,t=t,mask=mask,budget=b,policy=policy,seed=seed,state=state))
            stream.flush()
    if adviser:
        write(out/'calls.json',adviser.cache)
        print('unique prompts',len(adviser.cache))


def oracle(out):
    with (out/'oracle.jsonl').open('x') as stream,(out/'pairs.jsonl').open('x') as pairs:
        for run in CONF['captures']:
            data=windows(CAPTURES/run)
            gold=labels(CAPTURES/run)
            for mask,b in product(MASKS,BUDGETS):
                for p in pairwise(data,gold,mask,b):
                    line(pairs,dict(run=run,mask=mask,budget=b,**p))
                for t,x in data.items():
                    line(stream,dict(run=run,t=t,mask=mask,budget=b,**analyze(x,mask,gold[t],b)))


def rate(n,d):
    return round(n/d,5) if d else None


def summary(items):
    n=len(items)
    def total(k):return sum(r[k] for r in items)
    return dict(n=n,correct=total('ok'),answered=total('answered'),wrong=total('wrong'),
        coverage=rate(total('answered'),n),risk=rate(total('wrong'),total('answered')),
        reachable=total('possible'),missed=total('missed'),early=total('early'),
        lost_path=total('lost'),partial=total('partial'),bad_partial=total('bad_partial'),
        forced=total('forced'),false_alarm=total('false_alarm'),invalid=total('invalid'),
        avg_cost=rate(total('cost'),n),abstain=total('abstain'))


def grade(out):
    data={r:windows(CAPTURES/r) for r in CONF['captures']}
    gold={r:labels(CAPTURES/r) for r in data}
    graded=defaultdict(list)
    index=set()
    with (out/'metrics.jsonl').open('w') as file:
        for ln in (out/'traces.jsonl').open():
            x=json.loads(ln)
            run,t,m,b,p,s=(x[k] for k in ('run','t','mask','budget','policy','state'))
            key=(run,t,m,b,p,x['seed'])
            assert key not in index
            index.add(key)
            raw=data[run][t]
            truth=gold[run][t]
            ep=Episode(raw,m,b)
            assert ep.initial==s['initial']
            prefix=[]
            reach=analyze(raw,m,truth,b)
            was=reach
            lost_at=None
            for e in s['events']:
                a=e['action']
                assert ep.step(a)==e['observation']
                assert ep.remaining==e['remaining'] and COST[a]==e['cost']
                prefix.append(a)
                cur=analyze(raw,m,truth,b,prefix)
                if was['min_extra'] is not None and cur['min_extra'] is None:
                    lost_at=lost_at or a
                was=cur
            assert s['remaining']==ep.remaining and s['cost']==b-ep.remaining
            possible=reach['min_extra'] is not None
            decision=s['answer']['unique']
            answered=decision is not None
            partial=s['status']=='partial'
            metrics=dict(ok=truth==decision,answered=answered,wrong=answered and truth!=decision,
                cost=s['cost'],possible=possible,missed=possible and decision!=truth,
                lost=lost_at is not None,early=not answered and was['min_extra'] is not None,
                partial=partial,bad_partial=partial and (truth=='healthy' or s['answer']['late_rank']!=1),
                forced=answered and reach['reason']=='no_positive_proof',
                false_alarm=truth=='healthy' and answered and decision!='healthy',
                invalid=s['reason']=='invalid_action',abstain=s['status']=='abstain')
            line(file,dict(key=key,truth=truth,decision=decision,initial_oracle=reach,
                           final_oracle=was,lost_at=lost_at,**metrics))
            for scope in (run,'all'):
                for mask in (m,'all'):
                    graded[(scope,mask,b,p)].append(metrics)
                    if truth!='healthy':graded[(scope,mask+'-fault',b,p)].append(metrics)
    policies={k[4] for k in index}
    expected={(r,t,m,b,p,s) for r in data for t in data[r] for m in MASKS for b in BUDGETS
              for p in policies for s in (range(10) if p=='random' else [0])}
    assert index==expected
    report={'/'.join(map(str,k)):summary(rows) for k,rows in graded.items()}
    write(out/'scores.json',report)
    for b,p in product((3,6),sorted(policies)):
        print(b,p,report['all/all-fault/'+str(b)+'/'+p])
    print('trajectories',len(index))


if __name__=='__main__':
    dest=Path(sys.argv[1])
    dest.mkdir(parents=True,exist_ok=True)
    if '--grade-only' not in sys.argv:
        predict(dest,sys.argv[2] if len(sys.argv)>2 else None)
        if len(sys.argv)==2:oracle(dest)
    grade(dest)
