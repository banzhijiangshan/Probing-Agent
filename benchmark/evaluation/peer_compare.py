"""Compare affected-rank selection, not full SCOUT, using the unmodified vendored C3 primitive."""
from collections import Counter
from statistics import median
from pathlib import Path
import hashlib,random,sys,json,importlib.util
from agent.planner.investigator import investigate
from agent.tools.signals import Snapshot
from benchmark.evaluation.training import historical

def independent(n):
    rng=random.Random(39023+n)
    for i in range(120):
        label=['compute','dispatch','dataloader','healthy'][i%4]
        slow=('compute_ms','dispatch_ms','fetch_ms',None)[i%4]
        rank=rng.randrange(n)
        delta=rng.uniform(12,130)
        base=[rng.uniform(.3,6),rng.uniform(2,25),rng.uniform(.02,1)]
        rows=[]
        for j in range(6):
            group=[]
            for k in range(n):
                d={f:rng.uniform(.8,1.2)*a for f,a in zip(('fetch_ms','compute_ms','dispatch_ms'),base)}
                if slow and k==rank:
                    d[slow]+=delta*rng.uniform(.8,1.2)
                group.append(d)
            ts=[sum(d.values()) for d in group]
            for k,d in enumerate(group):
                rows.append(dict(iteration=j,captured=j,rank=k,ar_ms=max(ts)-ts[k]+rng.uniform(.3,4),**d))
        yield Snapshot(dict(steps=rows),n,6),label,([rank] if slow else [])


def load_c3():
    p=Path('vendor/lm-resiliency-main/lm_resiliency/detection/c3.py')
    print('C3 SHA256',hashlib.sha256(p.read_bytes()).hexdigest())
    spec=importlib.util.spec_from_file_location("scout_c3",p)
    c=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=c
    spec.loader.exec_module(c)
    return c


def compare(c,cases):
    stats=Counter()
    for obs,label,ranks in cases:
        rows=obs.read('steps')
        ids=range(obs.expected)
        pre=[median(sum(r[k] for k in ('fetch_ms','compute_ms','dispatch_ms'))
             for r in rows if r['rank']==i) for i in ids]
        wait=[median(r['ar_ms'] for r in rows if r['rank']==i) for i in ids]
        flags=c.C3.classify_evidence(pre,c.C3Mode.STATISTICAL).bitmap
        c3=[i for i in ids if flags[i] and pre[i]>median(pre)]
        pair=[pre.index(max(pre))] if max(pre)-min(pre)>20 and max(wait)-min(wait)>15 else []
        diagnosis=investigate(obs)['result']
        ours=diagnosis['ranks']
        stats.update(total=1,affected=int(bool(ranks)),normal=int(not ranks),
                     type_and_rank=int(ours==ranks and label==diagnosis['verified']),
                     abstain=int(diagnosis['verified']=='abstain'))
        for name,pred in [('scout_c3',c3),('time_gap',pair),('agent',ours)]:
            if ranks:
                stats[name+'_localized']+=int(pred==ranks)
            else:
                stats[name+'_false_positive']+=int(bool(pred))
    return stats

if __name__=='__main__':
    c=load_c3()
    for key,rows in [('historical',historical()),('synthetic4',independent(4)),('synthetic8',independent(8))]:
        print(key,json.dumps(compare(c,rows)))
