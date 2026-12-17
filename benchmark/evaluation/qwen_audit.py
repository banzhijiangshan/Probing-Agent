"""Validate raw measurements against the fixed DDP window schedule after scoring."""
from benchmark.evaluation.qwen_score import load
from benchmark.fault_injection.qwen_plan import plan
from pathlib import Path
from collections import Counter
from statistics import median
import json

root=Path('runs/q3')
for mode,log in [('live','online'),('hold','independent'),('confirm','confirm'),('field','field')]:
    records=load(root/(log+'.log'),'BLIND ')
    assert len(records)==len(plan(mode))
    last=0
    workers=set()
    for i,(r,(kind,who,size,seq)) in enumerate(zip(records,plan(mode))):
        assert r['n']==4 and r['at']>last
        last=r['at']
        d=r['observations']
        stop=10+14*(i+1)-int(kind in ('compute','fetch_hang','checkpoint','block'))
        assert Counter(row['rank'] for row in d['pulse'])=={k:4 for k in range(4)}
        for k in range(4):
            rows=[x for x in d['steps'] if x['rank']==k]
            assert sorted(x['iteration'] for x in rows)==list(range(max(1,stop-23),stop+1)),(mode,i,k,stop)
            workers.update((x['rank'],x['_host'],x['_addr']) for x in rows)
        assert len(workers)==4
    print(mode,len(records),'last step',stop,'ranks',len(workers))
    if mode=='field':
        for s in load(root/'field.log','SESSION '):
            print(s['result']['verified'],s['result']['ranks'],s['findings'][:1])
for name in ['old.jsonl','new.jsonl','confirm.jsonl','calibrated.jsonl']:
    group=load(root/name)
    print(name,len(group),'p50 seconds',round(median(x['elapsed'] for x in group),2))
