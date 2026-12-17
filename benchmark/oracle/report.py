"""Read saved predictions and privileged scores. Never pass the latter to a policy."""
from collections import defaultdict, Counter
from pathlib import Path
from itertools import zip_longest
import json
import csv
import sys
from .. import CONF
from .run import summary,write,rate


def report(root):
    strata=defaultdict(list)
    examples=[]
    miss=Counter()
    for arm in ('final','model'):
        d=root/arm
        with (d/'metrics.jsonl').open() as results,(d/'traces.jsonl').open() as traces:
            for row,trajectory in zip_longest(results,traces):
                m=json.loads(row)
                tr=json.loads(trajectory)
                run,t,mask,b,p,seed=m['key']
                assert m['key']==[tr[k] for k in ('run','t','mask','budget','policy','seed')]
                s=tr['state']
                if (p=='adaptive' and run==CONF['captures'][-1] and t==4 and
                    (b==6 or (mask,b) in [('O06',7),('O04',3)])):
                    examples.append(dict(prediction=tr,offline_score=m))
                if m['missed']:
                    miss[(b,p,m['lost_at'],mask,m['truth'])]+=1
                a=s['answer']
                m['paired']=a['late_rank'] is not None
                m['wrong_pair']=m['paired'] and (m['truth']=='healthy' or
                                  (a['late_rank'],a['waiting_rank'])!=(1,0))
                for group in ('all',mask):
                    for family in set(('all',m['truth'],'healthy' if m['truth']=='healthy' else 'fault')):
                        strata[(b,p,group,family)].append(m)
    write(root/'examples.json',examples)
    with (root/'comparison.csv').open('w') as f:
        writer=None
        for (b,p,mask,family),items in sorted(strata.items()):
            paired=sum(r['paired'] for r in items)
            r=dict(budget=b,policy=p,mask=mask,family=family,**summary(items),
                rank_pairs=paired,rank_coverage=rate(paired,len(items)),
                rank_risk=rate(sum(z['wrong_pair'] for z in items),paired))
            if not writer:
                writer=csv.DictWriter(f,fieldnames=list(r))
                writer.writeheader()
            writer.writerow(r)
            if mask=='all' and family in ('fault','healthy') and (p=='adaptive' or
                (b in (3,6) and family=='fault')):
                print(b,p,family,*[r[k] for k in
                    ('n','correct','wrong','partial','abstain','early','lost_path','avg_cost','rank_pairs')])
    with (root/'missed.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['budget','policy','lost_at','mask','truth','count'])
        for k,v in miss.items():writer.writerow([*k,v])
    with (root/'final/pairs.jsonl').open() as f:
        pairs=Counter((x['budget'],x['reason']) for x in map(json.loads,f))
        print('pairs by budget and reason',pairs)
    print('examples',len(examples))


if __name__=='__main__':
    report(Path(sys.argv[1]))
