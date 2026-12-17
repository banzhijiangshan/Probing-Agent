"""Censored-observation filter. No labels, wall-clock guesses or probing for exploration."""
from math import isfinite

# States describe the two complete observation routes, including joint outages.
STATES=((1,1),(0,1),(1,0),(0,0))
BASE=(.33,.33,.33,.01)
REGIMES=('persistent','random','switching','flip')
PRIOR=(.34,.41,.15,.10)

def normalize(row):
    mass=sum(row)
    return [v/mass for v in row]

def predict(regime,p):
    # A reset, an independent draw, or a switch away from the previous state.
    if regime=='random':
        return BASE
    if regime=='persistent':
        return [.9*v+.1*b for v,b in zip(p,BASE)]
    if regime=='flip':
        # Explicit live-down / slot-down alternation, distinct from a random switch.
        a,b,c,d=p
        return [.01,.49*(a+d)+.98*c,.49*(a+d)+.98*b,.01]
    return [sum(p[i]*BASE[j]/(1-BASE[i]) for i in range(4) if i!=j)
            for j in range(4)]

class Reliability:
    def __init__(self, change=.045):
        if not isfinite(change) or not 0<change<=1:
            raise ValueError('invalid change probability')
        self.change=change
        self.weights=list(PRIOR)
        self.states=[BASE]*len(PRIOR)
        self.n=0

    def forecast(self):
        state=[sum(w*p[i] for p,w in zip(self.states,self.weights)) for i in range(4)]
        w=dict(zip(REGIMES,self.weights))
        votes=dict(persistent=w['persistent'],random=w['random'],reversal=w['switching']+w['flip'])
        label=max(votes,key=votes.get) if self.n>=4 and max(votes.values())>=.60 else 'uncertain'
        return {'live':state[0]+state[2], 'slot':state[0]+state[1],
                'joint_down':state[3], 'weights':votes,'regime':label,
                'observed_windows':self.n}

    def observe(self,events):
        attempts=[set(),set()]
        for e in events:
            a,s=e['action'],e['status']
            if a not in ('retain','fused','phases','submit'):
                continue
            if s in ('ok','partial','timeout','unavailable'):
                attempts[int(a=='retain')].add(int(s in ('ok','partial')))
        # The same response path contributes at most one observation per alert.
        # Untried, expired, malformed and conflicting outcomes are censored.
        seen={i:next(iter(v)) for i,v in enumerate(attempts) if len(v)==1}
        self.n+=int(bool(seen))
        likelihood=[.99**sum(t[i]==v for i,v in seen.items())*
                    .01**sum(t[i]!=v for i,v in seen.items()) for t in STATES]
        matched=[[v*l for v,l in zip(state,likelihood)] for state in self.states]
        post=normalize([w*sum(row) for w,row in zip(self.weights,matched)])
        marg=[sum(w*row[i]/sum(row) for w,row in zip(post,matched)) for i in range(4)]
        self.weights=[(1-self.change)*w+self.change*b for w,b in zip(post,PRIOR)]
        self.states=[]
        for name,row,prior,w,z in zip(REGIMES,matched,PRIOR,post,self.weights):
            keep=(1-self.change)*w/z
            mixed=[keep*v+(1-keep)*m for v,m in zip(normalize(row),marg)]
            self.states.append(predict(name,mixed))
