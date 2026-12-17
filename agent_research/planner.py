"""Heuristic utilities, not calibrated posteriors. Policies share the same verifier."""
from itertools import combinations
from math import log2
from .evidence import STAGES,FIELDS,SOURCE,COST

POLICIES=('initial','fixed','cheap','random','gain','sample_first','independent','adaptive','model')


def options(answer, ledger, left, independent=False):
    candidates=answer['remaining']
    result={}
    for name,price in COST.items():
        if name in ledger:
            continue
        hits=[h for h in candidates if h in FIELDS[name]]
        pairs=[[a,b] for a,b in combinations(candidates,2) if a in hits or b in hits]
        n=max(1,len(candidates))
        reach=.72 if name=='sample' else 1.
        if not independent and any(SOURCE[a]==SOURCE[name] and x['status'] in
            ('timeout','rank_unreachable','partial','unavailable','stale') for a,x in ledger.items()):
            reach*=.12
        score=reach*(len(pairs)+len(hits))*len(hits)/n/price
        # Reserve the ability to get positive evidence for uncovered alternatives.
        uncovered=[c for c in candidates if c not in hits]
        if hits and uncovered and not any(b!=name and b not in ledger
            and (independent or SOURCE[b]!=SOURCE[name]) and COST[b]<=left-price and all(c in FIELDS[b] for c in uncovered) for b in COST):
            score*=.35
        if name=='peer':
            score=.45 if answer['symptom']=='rank0_long_collective' else 4.
        elif answer['symptom']!='rank0_long_collective':
            score=0.
        if answer['conflict']:
            score=reach/(price+1)
        rest=n-len(hits)
        gain=(log2(n)-(rest/n*log2(rest) if rest else 0))/price
        result[name]=dict(cost=price,source=SOURCE[name],affordable=price<=left,
                          discriminates=pairs,positive_for=hits,availability_weight=reach,
                          value=round(score,5),gain=round(gain,5))
    # Do not spend the last opportunity for direct proof on a summary.
    direct=[v['cost'] for v in result.values() if v['positive_for'] and v['positive_for']==candidates and v['affordable']]
    if (direct and 'peer' in result and left-COST['peer']<min(direct)
        and answer['symptom']=='rank0_long_collective' and not answer['conflict']):
        result['peer']['value']=0.
        result['peer']['deferred']='reserve_direct_proof'
    return result


def choose(menu, policy, rng, adviser, answer, left):
    legal=[a for a,v in menu.items() if v['affordable']]
    if not legal or policy=='initial':
        return None
    order=['phases','submit','sample','peer']
    if policy=='model':
        return adviser(legal,answer,left)
    if policy=='random':
        return rng.choice(legal)
    if policy=='sample_first':
        return min(legal,key=['sample','peer','phases','submit'].index)
    if policy=='fixed':
        return min(legal,key=order.index)
    if policy=='cheap':
        return min(legal,key=COST.get)
    if policy=='gain':
        return max(legal,key=lambda a:(menu[a]['gain'],-COST[a]))
    viable=[a for a in legal if menu[a]['value']>0]
    if not viable:
        return None
    return max(viable,key=lambda a:menu[a]['value'])
