"""Uncached synthetic sanity probes, deliberately separate from measured captures."""
import argparse
from agent.agent import begin, step
from agent.config import dump
from agent.models.local import Local
from benchmark.environments import Episode


def windows():
    for d, gold in [([0,0,0],"healthy"), ([-55,-118,0],"late1"),
                    ([34,0,133],"late0"),([-74,121,0],"mixed")]:
        prep=[[round(2.5+max(x,0),2),round(2.6+max(-x,0),2)] for x in d]
        wait=[[round(1.7+max(-x,0),2),round(1.6+max(x,0),2)] for x in d]
        obs={"prep":prep,"wait":wait}
        yield "live",dict(first=37,ranks=[0,1],steps=3,rank0_collective_ms=[v[0] for v in wait]),lambda a:dict(status="ok",data=obs[a]),gold
    for delay,gold in [(0,"healthy"),(56,"fetch"),(113,"compute"),(151,"dispatch")]:
        stages=dict(fetch=2.8,compute=6.1,dispatch=0.7)
        if delay:
            stages[gold]+=delay
        hits={k:round(n/2) for k,n in stages.items()}
        ep=Episode(dict(rank0_ms=delay+1.1,rank1=dict(**stages,prep=sum(stages.values()),ar=1),hits=hits),"O01",6)
        yield "replay",ep.initial,ep.step,gold


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("socket")
    args=ap.parse_args()
    model=Local(args.socket)
    for profile,initial,observe,gold in windows():
        s=begin(initial,source=profile,mode="baseline",question="根据当前观测找出训练同步变慢的原因，若正常请明确说明。")
        while s["status"]=="active":
            step(s, observe, model)
        print(dump({"synthetic":True,"gold":gold,"state":s}),flush=True)
