"""Score completed agent traces separately from the blind evaluation."""
import json,sys
from pathlib import Path
from collections import Counter
from benchmark.fault_injection.qwen_plan import plan,truth

def load(path,marker=''):
    return [json.loads(line[len(marker):]) for line in Path(path).read_text().splitlines()
            if line.startswith(marker)]

def get_reference(root,mode):
    if mode=='legacy':
        return [(r['truth'],r['target']) for r in load('benchmark/results/npu-1797268050/cases.jsonl')]
    return list(map(truth,plan(mode)))

def stats(rows):
    return dict(total=len(rows),raw_type=sum(r['raw']==r['truth'] for r in rows),
                exact=sum(r['correct'] for r in rows),
                refused=sum(r['verified']=='abstain' for r in rows),
                wrong=sum(not r['correct'] and r['verified']!='abstain' for r in rows),
                false_alarms=sum(r['truth']=='healthy' and r['verified'] not in ('healthy','abstain') for r in rows),
                raw_unavailable=sum(r['raw'] is None for r in rows),
                reviews=sum(r['review'] is not None for r in rows),
                planner_errors=sum(bool(r['error']) for r in rows))

def evaluate(root,mode,version):
    ref=get_reference(root,mode)
    if mode in ('live','field'):
        states=load(root/('online.log' if mode=='live' else 'field.log'),'SESSION ')
    else:
        name='confirm.jsonl' if mode=='confirm' else version+'.jsonl' if mode=='hold' else 'legacy.'+version
        results=load(root/name)
        assert [x['i'] for x in results]==list(range(len(ref)))
        states=[s['state'] for s in results]
    assert len(states)==len(ref)
    cases=[]
    for i,(s,(label,ranks)) in enumerate(zip(states,ref)):
        assert s['mode']=='hybrid'
        r=s['result']
        cases.append(dict(index=i,truth=label,target=ranks,raw=r['raw'],review=r['review'],
                          verified=r['verified'],ranks=r['ranks'],reason=r['reason'],
                          correct=(r['verified'],r['ranks'])==(label,ranks),
                          error='model_error' in r['missing'].values()))
    return cases

def report(root,mode):
    versions=['new'] if mode in ('live','confirm','field') else ['old','new']
    if mode=='recheck':
        mode='hold'
        versions=['new','calibrated']
    data={v:evaluate(root,mode,v) for v in versions}
    summary={}
    for v,rows in data.items():
        by_kind={k:stats([r for r in rows if r['truth']==k]) for k in sorted({r['truth'] for r in rows})}
        summary[v]=dict(all=stats(rows),classes=by_kind)
    if 'old' in data:
        summary['pairs']=dict(Counter(('ok' if a['correct'] else 'miss')+'->'+('ok' if b['correct'] else 'miss')
                                      for a,b in zip(data['old'],data['new'])))
    return dict(summary=summary,details=data)

if __name__=='__main__':
    root=Path('runs/q3')
    for mode in sys.argv[1:]:
        result=report(root,mode)
        (root/(mode+'.scores.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(mode,json.dumps(result['summary']))
