"""Infer persistence, random loss or reversal from attempted deliveries only."""
from ..v8.reliability import BASE, STATES, predict, normalize

NAMES=('persistent','random','switching','flip')
PRIOR=(.37,.41,.14,.08)

def transition(name,p):
    if name=='persistent':
        return [.87*x+.13*y for x,y in zip(p,BASE)]
    if name=='flip':
        a,b,c,d=p
        # Allow occasional broken alternation without assuming a new regime.
        return [.002,.498*(a+d)+.95*c+.046*b,.498*(a+d)+.95*b+.046*c,.002]
    return predict(name,p)

def outcomes(events):
    signals=[set(),set()]
    for event in events:
        action,status=event['action'],event['status']
        if action not in ('fused','phases','submit','retain'):
            continue
        if status in ('ok','timeout','unavailable'):
            signals[int(action=='retain')].add(int(status=='ok'))
    return {i:next(iter(s)) for i,s in enumerate(signals) if len(s)==1}

class Filter:
    """One filter per sequential job. No extra queries to learn a hidden path."""
    def __init__(self):
        self.n=0
        self.gap=0
        self.reset()

    def reset(self):
        self.states=[BASE]*4
        self.weights=(.43,.34,.15,.08)
        self.count=0
        self.surprise=False
        self.last={}
        self.broken=False
        self.repeated=False

    def observe(self,events):
        seen=outcomes(events)
        self.broken=(self.weights[2]+self.weights[3]>.55 and len(seen)==1 and not any(seen.values()))
        self.repeated=len(seen)==1 and seen==self.last and not any(seen.values())
        self.last=seen
        if not seen:
            self.gap+=1
            if self.gap>=3:
                self.reset()
                return
        else:
            self.n+=1
            self.count+=1
            self.gap=0
        likelihood=[.99**sum(s[k]==v for k,v in seen.items())*
                    .01**sum(s[k]!=v for k,v in seen.items()) for s in STATES]
        rows=[[p*v*l for v,l in zip(state,likelihood)]
              for p,state in zip(self.weights,self.states)]
        # Break a stale persistent belief when a cold start is much more plausible.
        base=[v*l for v,l in zip(BASE,likelihood)]
        self.surprise=(self.weights[0]>.55 and sum(map(sum,rows))<.4*sum(base))
        if self.repeated:
            # The same route missed twice without an intervening gap.
            # Downweight a stale alternation, but never invent a success on its peer.
            self.surprise=True
        # Don't erase a well-supported random model after a plausible pair of losses.
        if self.surprise and self.weights[1]<.55:
            rows=[[x+prior*y for x,y in zip(r,base)] for prior,r in zip(PRIOR,rows)]
        post=normalize(list(map(sum,rows)))
        current=normalize(list(map(sum,zip(*rows))))
        hazard=.04 if seen else .35
        self.weights=[(1-hazard)*w+hazard*b for w,b in zip(post,PRIOR)]
        self.states=[]
        for i,(name,row) in enumerate(zip(NAMES,rows)):
            keep=(1-hazard)*post[i]/self.weights[i]
            local=transition(name,normalize(row))
            shared=transition(name,current)
            self.states.append([keep*x+(1-keep)*y for x,y in zip(local,shared)])

    def forecast(self):
        a,b,c,d=self.weights
        votes=dict(persistent=a,random=b,reversal=c+d)
        label=max(votes,key=votes.get)
        if self.count<4 or self.gap or votes[label]<.55:
            label='uncertain'
        state=[sum(w*p[i] for p,w in zip(self.states,self.weights)) for i in range(4)]
        live,slot=state[0]+state[2],state[0]+state[1]
        neutral=bool(self.gap) or (label=='random' and abs(live-slot)<.05 and not self.repeated)
        # On a broken phase, hedge a near tie with a fresh single-return update.
        # This adjustment affects the current choice only, never the next posterior.
        if self.broken and label=='uncertain' and abs(live-slot)<.05:
            k=next(iter(self.last))
            fresh=normalize([v*(.01 if s[k] else .99) for v,s in zip(BASE,STATES)])
            fresh=transition('persistent',fresh)
            live,slot=(live+fresh[0]+fresh[2])/2,(slot+fresh[0]+fresh[1])/2
            state[3]=(state[3]+fresh[3])/2
        if neutral:
            live=slot=(live+slot)/2
        return dict(live=live,slot=slot,joint_down=state[3],weights=votes,regime=label,
                    observed_windows=self.n,censored=self.gap,neutral=neutral,surprise=self.surprise)
