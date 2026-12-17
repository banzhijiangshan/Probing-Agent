"""Action selection under measured latency and estimated disruption budgets."""
from collections import Counter
from itertools import combinations,product
from ..evidence import STAGES,FIELDS,COST,valid

TOOLS=('phases','submit','sample')


class Policy:
    def __init__(self,profile,audits,order=None,*,independent=False,priced=True):
        self.ms=profile['ms']
        self.loss=profile['loss']
        self.match=profile['sample_match']
        if (not valid(self.match) or self.match>1 or any(not valid(x[k]) for k in TOOLS
                for x in (self.loss,self.ms))):
            raise ValueError('invalid profile')
        if order is not None and sorted(order)!=sorted(TOOLS):
            raise ValueError('invalid tool order')
        self.order,self.independent,self.priced=order,independent,priced
        self.support=Counter({frozenset(s):.25 for i in (1,2,3) for s in combinations(STAGES,i)})
        for stages in profile['stages']:
            if not stages or not set(stages)<=set(STAGES):
                raise ValueError('invalid stage example')
            self.support[frozenset(stages)]+=1
        self.history=Counter({s:.125 for s in product((True,False),repeat=3)})
        for row in audits:
            if set(row)!=set(TOOLS) or not all(x in ('ok','timeout','partial','error','unavailable')
                                              for x in row.values()):
                raise ValueError('only fully audited observations accepted')
            self.history[tuple(row[k]=='ok' for k in TOOLS)]+=1

    def chance(self,a,seen):
        j=TOOLS.index(a)
        rows=[(bits,n) for bits,n in self.history.items() if self.independent or
              all(bits[TOOLS.index(k)]==v for k,v in seen.items())]
        return sum(n*bits[j] for bits,n in rows)/sum(n for bits,n in rows)

    def plan(self,seen,observed,budget,ms,loss):
        # Condition on both positive and negative timer measurements already read.
        cases={s:n for s,n in self.support.items()
               if all((k in s)==v for k,v in observed.items()) and s-set(observed)}
        known=set(observed)
        def search(history,measured,hypotheses,b,t,l):
            menu={}
            for a in TOOLS:
                if a in history or COST[a]>b or self.ms[a]>t or self.loss[a]>l:continue
                p=self.chance(a,history)
                fields=set(FIELDS[a])
                def future(ok,group):
                    _,value=search({**history,a:ok},measured|(fields if ok else set()),
                                   group,b-COST[a],t-self.ms[a],l-self.loss[a])
                    return value
                # A sampler estimates all stages in the following window. It is
                # useful only if the pattern recurs and the hits explain the gap.
                value=(1-p)*future(False,hypotheses)
                groups={}
                total=sum(hypotheses.values())
                for h,n in hypotheses.items():
                    if h<=measured|fields:
                        value+=p*n/total*(self.match if a=='sample' else 1.)
                    else:
                        groups.setdefault(h&fields,{})[h]=n
                for group in groups.values():
                    value+=p*sum(group.values())/total*future(True,group)
                if self.priced:
                    value-=self.ms[a]/5000+.025*self.loss[a]
                menu[a]=dict(p_ok=p,value=value,ms=self.ms[a],loss=self.loss[a])
            best=max((v['value'] for v in menu.values()),default=0.)
            return menu,max(0.,best)
        menu,_=search(seen,known,cases,budget,ms,loss)
        if self.order:
            return next((k for k in self.order if k in menu),None),menu
        viable=[k for k,v in menu.items() if v['value']>0]
        return max(viable,key=lambda a:menu[a]['value'],default=None),menu
