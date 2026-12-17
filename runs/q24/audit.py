"""Finite ambiguity audit. Truth and hidden tables live only in the evaluator."""
from collections import Counter
from pathlib import Path
from itertools import combinations
import time,json
from agent_research.v10 import Investigator,Resident,investigate
from benchmark.closure.oracle import classify

profile=json.loads(Path('runs/q9/profile.json').read_text())
fields=['fetch','compute','dispatch']
cases=[p for n in (1,2,3) for p in combinations(fields,n)]
opts=dict(step_ms=60.,max_loss=.75,timer_ms=600.,deadline_ms=1600.,followup_weight=0.)
def data(late,stages):
    rows=[]
    for rank in (0,1):
        for tick in range(6):
            r=dict(rank=rank,_rank=rank,tick=tick,segment=2,captured=int(time.time()),job_scope='job',
                   observer_ms=0.,ar_ms=1.+90*(rank!=late))
            for s in fields:r[s+'_ms']=3.+(90./len(stages) if rank==late and s in stages else 0.)
            rows.append(r)
    return rows

class Reply:
    def __init__(self,rows,mask):
        self.rows,self.mask=rows,mask
    def call(self,tool,**args):
        assert tool=='cluster_query'
        detail='fetch_ms' in args['sql']
        if detail and self.mask=='timeout':raise TimeoutError()
        rows=[r.copy() for r in self.rows]
        for r in rows:
            if self.mask=='observer':r['observer_ms']=.1
            for k in fields:
                if not detail:del r[k+'_ms']
                elif self.mask=='missing':r[k+'_ms']=-1.
        return dict(meta=dict(nodes_queried=2,partial=self.mask=='partial'),dataframe=dict(rows=rows))

def run(rows,mask):
    cfg=dict(opts)
    if mask=='budget':cfg.update(max_loss=.31)
    if mask=='deadline':cfg.update(timer_ms=.1)
    ref=[dict(r,segment=1,ar_ms=1.) for r in rows]
    a=Investigator(profile,scope='job')
    p=a.plan(retention=False,detail=mask!='summary',**cfg)
    d=investigate(a,Resident(Reply(rows,mask),'job',2),ref,plan=p,**cfg)
    assert d['spent_pct']<=cfg['max_loss']
    return d

def oracle(mask):
    worlds=[]
    for stages in cases:
        w={'summary':dict(signature=(),fallback=(),cost=2.874/9.6,duration=8)}
        if mask!='summary':
            sig=() if mask in ('timeout','missing') else stages
            w['fused']=dict(signature=sig,fallback=(),cost=3.906/9.6,duration=8)
        worlds.append(w)
    return Counter(classify(worlds,list(worlds[0]),.31 if mask=='budget' else .75,1600.,
                            .1 if mask=='deadline' else 600.).values())

def audit():
    result={}
    reasons=dict(full='sufficient',summary='indistinguishable',missing='insufficient',
                 budget='budget',deadline='time',timeout='insufficient',partial='invalid',observer='invalid')
    for mask,reason in reasons.items():
        c=Counter()
        for late in (0,1):
            for phases in cases:
                rows=data(late,phases)
                d=run(rows,mask)
                assert d['resolution']['stop']==reason,(mask,d)
                issued=d['level']=='verified'
                a=d['answer']
                c.update(n=1,issued=int(issued),correct=int(issued and a['late']==late
                       and a['waiter']==1-late and set(a['stages'])==set(phases)),
                       rank_only=int(d['level']=='rank' and a['late']==late))
                if issued:
                    c['longest_ar_as_cause_errors']+=int(max(rows,key=lambda r:r['ar_ms'])['rank']!=late)
                if mask=='summary':assert d['resolution']['pairs']==21
        assert c['correct']==c['issued']==(14 if mask=='full' else 0)
        result[mask]=dict(c,stop=reason)
        if mask not in ('partial','observer'):result[mask]['oracle_per_rank']=oracle(mask)
    for mask in ('healthy','shared','opposing'):
        rows=data(0,['fetch'])
        for r in rows:
            r.update(fetch_ms=3.,ar_ms=45. if mask=='shared' else 1.)
            if mask=='opposing':r[('compute_ms','dispatch_ms')[r['rank']]]=65.
        d=run(rows,'full')
        assert d['level']==('unknown' if mask=='opposing' else 'verified')
        assert d['answer']['late'] is None
        result[mask]=[d['level'],d['reason']]
    return result
if __name__=='__main__':print(json.dumps(audit(),sort_keys=True,indent=1))
