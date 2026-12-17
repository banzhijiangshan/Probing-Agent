"""One fixed manifest. The online policy never sees the profile or the key."""
from pathlib import Path
import argparse,json,time,sys
from ..environments import Episode
from ..observation_masks import MASKS
from ..datasets import windows
from .. import ROOT,STATE,CONF,CAPTURES
from agent.config import digest,dump,save
from agent.agent import begin,step
from agent.core.state import MODES
from ..runtime import Model

def plan(c):
    for run in c["captures"]:
        for t in range(1,4*c["blocks"]+1):
            for mask in c["profiles"]:
                for b in c["budgets"]:
                    for mode in c["modes"]:
                        for seed in c["seeds"]:
                            yield run,t,mask,b,mode,seed


def measurements(c):
    return {k:windows(CAPTURES/k) for k in c["captures"]}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--socket",help="private local model socket")
    ap.add_argument("--card",type=int,choices=range(16))
    ap.add_argument("--blocks",type=int,choices=range(1,6),default=1)
    ap.add_argument("--captures",nargs="+",choices=CONF["captures"],default=CONF["captures"][-1:])
    ap.add_argument("--profiles",nargs="+",choices=MASKS,default=list(MASKS))
    ap.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    ap.add_argument("--seeds",nargs="+",type=int,default=[11,73])
    ap.add_argument("--budgets",nargs="+",type=int,choices=range(8),default=[6])
    args=ap.parse_args()
    c=vars(args)
    path=c.pop("socket")
    if path and args.card is not None:
        ap.error("select either socket or card")
    if any(len(set(v))!=len(v) for v in c.values() if isinstance(v,list)):
        ap.error("duplicate factor")
    data=measurements(c)
    out=STATE/("bench-"+str(time.time_ns()))
    out.mkdir(parents=True)
    print(out,flush=True)
    from agent.models.local import Local
    model=Local(path) if path else Model(args.card)
    c.update(version=2,model=model.info.get("model",CONF["model"]),timings=digest(data),episodes=len(list(plan(c))),
             code={str(p.relative_to(ROOT.parent)):digest(p.read_text())
                   for base in (ROOT,ROOT.parent/"agent") for p in base.rglob("*")
                   if p.is_file() and (p.suffix in (".py",".txt") or p.name in ("config.json","defaults.json"))
                   and not {"results","captures","tests"}.intersection(p.parts)})
    save(out/"manifest.json",c)
    cache={}
    try:
        with (out/"trace.jsonl").open("x") as log,(out/"requests.jsonl").open("x") as requests:
            def infer(q):
                h=digest(q)
                if h not in cache:
                    cache[h]=model(q)
                    requests.write(dump(dict(key=h,request=q,reply=cache[h]))+"\n")
                    requests.flush()
                return cache[h]
            for i,item in enumerate(plan(c),1):
                run,t,m,b,mode,seed=item
                ep=Episode(data[run][t],m,b)
                s=begin(ep.initial,source="replay",budget=b,mode=mode,seed=seed)
                while s["status"]=="active":
                    step(s,ep.step,infer)
                log.write(dump(dict(case=item,session=s))+"\n")
                log.flush()
                if i%12==0 or i==1:
                    print(i,c["episodes"],len(cache),flush=True)
        save(out/"complete.json",dict(worker=model.info,unique=len(cache),trace=digest((out/"trace.jsonl").read_text())))
    finally:
        if not path:
            model.close()
    print("DONE",out,flush=True)

if __name__=="__main__":
    main()
