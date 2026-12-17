"""Small finite-horizon policy for direct stage evidence and peer corroboration."""
from collections import Counter
from functools import lru_cache
from itertools import product
from ..evidence import COST, FIELDS, STAGES, normalize
from ..agent import Investigator

TOOLS=tuple(COST)


class Availability:
    """Each historical record lists ALL successful tools for one fully audited window."""
    def __init__(self, successes=(), independent=False):
        self.count=Counter({bits:.5 for bits in product((False,True),repeat=len(TOOLS))})
        self.independent=independent
        self.details=[]
        for row in successes:
            if not set(row)<=set(TOOLS):
                raise ValueError('unexpected action')
            if isinstance(row,dict):
                if set(row)!=set(TOOLS):
                    raise ValueError('only full audit windows are valid')
                self.details.append(tuple(row[a] for a in TOOLS))
                self.count[tuple(row[a]=='ok' for a in TOOLS)]+=1
            else:
                self.count[tuple(a in row for a in TOOLS)]+=1

    def p(self,action,history):
        key=() if self.independent else tuple(sorted(history.items()))
        return self.conditional(action,key)

    @lru_cache(maxsize=4096)
    def conditional(self,action,key):
        i=TOOLS.index(action)
        items=[(TOOLS.index(k),v) for k,v in key]
        yes=total=0
        for bits,n in self.count.items():
            if all(bits[j]==v for j,v in items):
                total+=n
                yes+=n*bits[i]
        if any(isinstance(v,str) for _,v in items):
            # Shrink sparse status-specific estimates towards the binary model.
            subset=[r for r in self.details if all(
                (r[j]==v if isinstance(v,str) else (r[j]=='ok')==v) for j,v in items)]
            prior=self.p(action,{k:(v is True) for k,v in key})
            return (sum(r[i]=='ok' for r in subset)+4*prior)/(len(subset)+4)
        return yes/total


class Planner:
    def __init__(self,availability):
        self.availability=availability

    def choose(self,history,candidates,left):
        if type(left)!=int or left<0 or not set(candidates)<=set(STAGES):
            raise ValueError('invalid investigation state')
        return self.search(tuple(sorted(history.items())),tuple(candidates),left)

    @lru_cache(maxsize=8192)
    def search(self,key,missing,left):
        history=dict(key)
        scores={}
        for a,price in COST.items():
            if a in history or price>left or (a!='peer' and not set(missing).intersection(FIELDS[a])):
                continue
            p=self.availability.p(a,history)
            rest=tuple(k for k in missing if k not in FIELDS[a])
            hit=(1-len(rest)/len(missing)) if missing else 0.
            value=[0.,0.,-float(price)]
            # One latent delayed stage, uniform over those not ruled out.
            # A usable read either proves it or leaves a smaller set.
            for ok,next_set,mass in ((False,missing,1-p),(True,rest,p*(1-hit)),(True,(),p*hit)):
                if mass<=0:
                    continue
                nxt={**history,a:ok}
                pick,future=self.choose(nxt,next_set,left-price)
                v=future[pick] if pick else (float(not next_set),float(nxt.get('peer') is True),0.)
                for j in range(3):
                    value[j]+=mass*v[j]
            scores[a]=tuple(value)+(p,)
        # The peer is valuable once proof is secured or no proof path remains.
        if not scores:
            return None,{}
        def priority(a):
            proof,pair,negcost,_=scores[a]
            return (round(proof+.05*pair,10),round(proof,10),round(negcost,10),-COST[a])
        return max(scores,key=priority),scores

    def legacy(self,initial,read,budget):
        """Keep the frozen single-fault verifier and change only the action proposer."""
        flags={k:normalize(k,v)['status']=='ok' for k,v in initial.get('visible',{}).items() if k in COST}
        proposals=[]
        def advise(legal,state,left):
            missing=state['remaining'] if state['symptom']=='rank0_long_collective' else []
            pick,menu=self.choose(flags,missing,left)
            proposals.append(dict(action=pick,utility=menu))
            return pick
        def audited(action):
            try:
                obs=read(action)
            except (OSError,RuntimeError):
                flags[action]=False
                raise
            status=normalize(action,obs)['status']
            flags[action]=True if status=='ok' else status
            return obs
        result=Investigator('model',adviser=advise).run(initial,audited,budget)
        result['proposals']=proposals
        return result
