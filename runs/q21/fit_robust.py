"""Fit on synthetic development trajectories only. NumPy is training-only."""
import json,random
from pathlib import Path
from agent_research.v91.filter import Guard
import numpy as np
from agent_research.v92.mechanism import features

def generate(seed):
    r=random.Random(seed)
    for _ in range(2500):
        history=[]
        noisy=r.random()<.55
        gap=r.uniform(.01,.15) if noisy else r.choice([0.,0.,.12])
        policy=r.randrange(12)
        guard=Guard()
        a=r.randrange(2)
        label=r.randrange(3)
        for _ in range(7):
            label=(label+r.randint(1,2))%3
            t=r.choice([1,2])
            period=r.randint(5,18)
            freq=r.choice([0.,0.,0.,0.,0.,0.,0.,.05,.13])
            hazard=r.uniform(.05,.23)
            if noisy:freq=r.uniform(.03,.21)
            law=[0,1,2]+([r.randrange(3)]*r.randint(0,3) if noisy else [])
            for i in range(r.randint(5,r.choice((18,28,50,60)))):
                p=guard.forecast()
                if history:yield features(history,p),label
                if label==0:
                    if i and (r.random()<hazard if noisy else i%period==0):t=3-t
                elif label==1:t=r.choice(law)
                elif r.random()>=freq:t=3-t
                if policy==1:a=r.randrange(2)
                if policy==2:a=1-a
                if policy>=4:a=int(p["slot"]>p["live"]+.0156)
                ok=int(t!=a+1)
                obs={a:ok}
                if not ok and r.random()<.08:obs[1-a]=1
                if r.random()<gap:obs={}
                guard.observe([dict(action=("fused","retain")[k],status="ok" if v else "timeout") for k,v in obs.items()])
                history=(history+[obs])[-12:]
                if policy==3 and not ok:a=1-a

def fit():
    x,y=zip(*generate(723098))
    X,Y=np.array(x),np.eye(3)[list(y)]
    rng=np.random.default_rng(13117)
    params=[rng.normal(0,.25,(27,40)),np.zeros(40),rng.normal(0,.25,(40,3)),np.zeros(3)]
    m,v=[np.zeros_like(p) for p in params],[np.zeros_like(p) for p in params]
    A,b,B,c=params
    for epoch in range(42):
        indices=rng.permutation(len(X))
        for i in range(0,len(indices),512):
            ids=indices[i:i+512]
            x=X[ids]
            h=np.tanh(x@A+b)
            p=np.exp(h@B+c)
            err=(p/p.sum(1,keepdims=True)-Y[ids])*(1+.05*Y[ids,1:2])/len(x)
            grad=(err@B.T)*(1-h*h)
            for j,g in enumerate((x.T@grad,grad.sum(0),h.T@err,err.sum(0))):
                m[j]=.9*m[j]+.1*g
                v[j]=.99*v[j]+.01*g*g
                params[j]-=(.006 if epoch<34 else .001)*m[j]/(np.sqrt(v[j])+1e-8)
    print('Development windows',len(X))
    return [(w.T.round(7).tolist(),b.round(7).tolist()) for w,b in ((A,b),(B,c))]

if __name__=='__main__':Path('agent_research/v92/robust.json').write_text(json.dumps(fit())+'\n')
