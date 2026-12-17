from pathlib import Path
import json,math,statistics,sys
from benchmark.evaluation.training import HOLDOUT,VALIDATION
from collections import Counter
root=Path("runs/npu")
out=Path("benchmark/results/npu-1797268050")
out.mkdir(exist_ok=True,parents=True)
sessions=out/'sessions'
sessions.mkdir(exist_ok=True)
def score(items):
    ts=sorted(x['seconds'] for x in items)
    return dict(total=len(items),raw_type=sum(x['raw']==x['truth'] for x in items),
                exact=sum(x['exact'] for x in items),abstain=sum(x['verified']=='abstain' for x in items),
                wrong=sum(not x['exact'] and x['verified']!='abstain' for x in items),
                normal=sum(x['truth']=='healthy' for x in items),
                false_alarm=sum(x['truth']=='healthy' and x['verified'] not in ('abstain','healthy') for x in items),
                p50=round(statistics.median(ts),3),p95=ts[math.ceil(.95*len(ts))-1],max=max(ts))
summary={}
allitems=[]
for task,answers in [('holdout',HOLDOUT),('validation',VALIDATION),('limits',[('collective_block',[0,1]),('oom',[1])]),
                     ('stream',[('healthy',[]),('dataloader',[1]),('dataloader',[0]),('healthy',[])])]:
    logs=[p for p in sorted(root.glob(task+'-1*.log')) if 'PASS training + inference' in p.read_text()]
    if not logs: continue
    p=logs[-1]
    measures=[json.loads(l[8:]) for l in p.read_text().splitlines() if l.startswith('MEASURE ')]
    assert len(measures)==len(answers)
    rows=[]
    for m,(label,target) in zip(measures,answers):
        s=m['session']
        assert m['ranks']==[0,1] and s['mode']=='hybrid' and s['events'][0]['by']=='model'
        r=s["result"]
        assert r["raw"] is not None and s["id"].isalnum() and len(s["id"])==32
        (sessions/(s["id"]+'.json')).write_text(json.dumps(s,ensure_ascii=False))
        rows.append(dict(task=task,i=m['i'],source=p.name,sid=s['id'],truth=label,target=target,raw=r['raw'],
                         review=r['review'],verified=r['verified'],ranks=r['ranks'],reason=r['reason'],
                         exact=(label,target)==(r['verified'],r['ranks']),seconds=round(m['elapsed'],3),
                         before=m['before'],after=m['after'],steps_advanced=m['after']-m['before'],
                         actions=r['used'],retry=[e.get('through') for e in s['events'] if 'latest' in e]))
    summary[task]=score(rows)
    allitems.extend(rows)
    if task=='stream':
        for r in rows: print('continuous',r)
    for r in rows:
        if not r['exact']: print("failure",r['task'],r['i'],r['truth'],r['target'],r['verified'])
summary['all']=score(allitems)
summary['classes']={k:score([r for r in allitems if r['truth']==k]) for k in sorted(set(x['truth'] for x in allitems))}
print(json.dumps(summary,ensure_ascii=False))
(out/'scores.json').write_text(json.dumps(summary,indent=2)+'\n')
(out/'cases.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in allitems))
