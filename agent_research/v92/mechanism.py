"""Causal failure-mode estimate, separate from the route availability filter."""
import json, math
from pathlib import Path

LABELS=('persistent','random','reversal')

def features(history,p=None):
    # Signed contrast only. The unobserved route is never recorded as failed.
    signs=[sum((1-2*k)*(2*v-1) for k,v in obs.items())//max(1,len(obs)) for obs in history]
    change=[a*b for a,b in zip(signs,signs[1:])]
    misses=[int(0 in obs.values()) for obs in history]
    out=[]
    for n in (2,4,6,9,12):
        window=change[-(n-1):]
        out.extend((sum(window)/(n-1),sum(map(abs,window))/(n-1),
                    sum(misses[-n:])/n,abs(sum(signs[-n:]))/n))
    for direction in (1,-1):
        run=0
        for x in reversed(change):
            if x!=direction:break
            run+=1
        out.extend((min(run,6)/6,run/11))
    return out+([p["weights"][k] for k in LABELS] if p else [])

def infer(history,weights,p):
    h=features(history,p)
    for matrix,bias in weights:
        if len(matrix)!=len(bias) or any(len(row)!=len(h) for row in matrix):
            raise ValueError('invalid mechanism weights')
        z=[b+sum(x*y for x,y in zip(h,row)) for b,row in zip(bias,matrix)]
        h=[math.tanh(x) for x in z]
    if len(z)!=len(LABELS):raise ValueError("invalid output shape")
    p=[math.exp(x-max(z)) for x in z]
    return dict(zip(LABELS,[v/sum(p) for v in p]))

def load_weights():
    weights=json.loads(Path(__file__).with_name('weights.json').read_text())
    if len(weights)!=2:raise ValueError('invalid layer count')
    return weights

def report(p,history,weights,failure):
    scores=infer(history,weights,p)
    best=max(scores,key=scores.get)
    eligible=(len(history)>=4 and history[-1] and sum(bool(x) for x in history[-7:])>=4
              and failure and (len(history[-1])==1
              or len(set(history[-1].values()))==2))
    return dict(p,prior_regime=p['regime'],mechanism_scores=scores,
                regime=best if eligible and scores[best]>=.60 else 'uncertain')
