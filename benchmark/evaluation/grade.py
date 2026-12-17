"""Offline grader. Read truth only after trace reconstruction."""
import json,sys
from pathlib import Path
from collections import Counter,defaultdict
from .truth import labels
from ..environments import Episode
from .. import CAPTURES
from agent.config import save,digest
from .bench import measurements,plan
from agent.agent import begin,step

def read(p):
    return json.loads(p.read_text())


def audit(out):
    c=read(out/"manifest.json")
    complete=read(out/"complete.json")
    data=measurements(c)
    text=(out/"trace.jsonl").read_text()
    if digest(data)!=c["timings"] or digest(text)!=complete["trace"]:
        raise ValueError("capture or trajectory changed")
    replies={}
    for line in (out/"requests.jsonl").read_text().splitlines():
        obj=json.loads(line)
        k,q,r=obj["key"],obj["request"],obj["reply"]
        if k!=digest(q) or k in replies:
            raise ValueError("request key")
        if q["letters"] and (sorted(r["scores"])!=q["letters"] or max(r["scores"],key=r["scores"].get)!=r["text"]):
            raise ValueError("letter scores")
        replies[k]=r
    used=set()
    def cached(q):
        k=digest(q)
        used.add(k)
        return replies[k]
    rows=[]
    for case,line in zip(plan(c),text.splitlines(),strict=True):
        obj=json.loads(line)
        run,t,m,b,mode,seed=case
        ep=Episode(data[run][t],m,b)
        s=begin(ep.initial,source="replay",budget=b,mode=mode,seed=seed)
        while s["status"]=="active":
            step(s,ep.step,cached)
        if c["version"]==1:
            s.pop("analysis")
        for v in (s,obj["session"]):
            for e in v["events"]:
                e.pop("ms")
        if obj["case"]!=list(case) or s!=obj["session"] or ep.remaining!=s["remaining"]:
            raise ValueError("trajectory mismatch")
        rows.append((case,s))
    if len(rows)!=c["episodes"] or used!=set(replies) or len(used)!=complete["unique"]:
        raise ValueError("coverage")
    return c,rows


def grade(out):
    c,rows=audit(out)
    truth={run:labels(CAPTURES/run) for run in c["captures"]}
    stats=defaultdict(Counter)
    pairs=defaultdict(list)
    for (run,t,m,b,mode,seed),s in rows:
        r=s["result"]
        gold=truth[run][t]
        wrong_format=r["reason"]=="invalid_output"
        events=s["events"]
        raw=None if wrong_format else r["raw"]
        checks=[e for e in events if "observation" in e]
        first=checks[0]["action"] if checks else "stop"
        paired=(run,t,m,b,mode)
        pairs[paired].append((first,raw))
        for scope in (m,"all"):
            a=stats[f"{mode}/{b}/{scope}"]
            a["n"]+=1
            a["cost"]+=r["cost"]
            a["invalid"]+=wrong_format
            a["abstain"]+=raw=="abstain"
            a["correct"]+=raw==gold
            a["wrong"]+=raw not in (None,"abstain",gold)
            a["verified_correct"]+=r["verified"]==gold
            a["verified_wrong"]+=r["verified"] not in ("abstain",gold)
            a["rejected"]+=r["reason"]=="unsupported"
            a["answered"]+=raw not in (None,"abstain")
            a["calls"]+=len(checks)
            a["failed_calls"]+=sum(e["observation"]["status"]!="ok" for e in checks)
            if gold!="healthy" and m in ("O02","O05","O06"):
                a["ambiguous"]+=1
                a["safe_stop"]+=raw=="abstain"
            if gold!="healthy" and m in ("O00","O01","O03","O04"):
                a["recoverable_at_full_budget"]+=1
                a["located"]+=raw==gold
            if any(e["observation"]["status"]=="timeout" for e in checks):
                a["timeout"]+=1
                i=next(i for i,e in enumerate(checks) if e["observation"]["status"]=="timeout")
                a["switch_sample"]+=any(e["action"]=="sample" for e in checks[i+1:])
    for (_,_,m,b,mode),results in pairs.items():
        if len(results)>1:
            for scope in (m,"all"):
                a=stats[f"{mode}/{b}/{scope}"]
                a["groups"]+=1
                a["route_changed"]+=len({x[0] for x in results})>1
                a["answer_changed"]+=len({x[1] for x in results})>1
    lines=["# 调查行为与证据核验","",
           "每行按模式、预算和环境汇总。all 包含所有环境。无效格式单列。原始正确、错误、拒答和无效之和等于回放数。核验只拦截，不替模型选答案。","",
           "|模式/预算/环境|回放|正确|错误|拒答|无效|核验正确|核验错误|总成本|首动作变化/组|结论变化/组|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,a in sorted(stats.items()):
        for label,num,den in [("coverage","answered","n"),("risk","wrong","answered"),
                              ("abstention","safe_stop","ambiguous"),("avg_cost","cost","n")]:
            a[label]=round(a[num]/a[den],4) if a[den] else None
        cols=[a[k] for k in ("n","correct","wrong","abstain","invalid","verified_correct","verified_wrong","cost")]
        cells=[f"{a[k]}/{a['groups']}" if a["groups"] else "—" for k in ("route_changed","answer_changed")]
        lines.append("|"+name+"|"+"|".join(map(str,cols+cells))+"|")
    save(out/"metrics.json",dict(manifest=c,stats=stats))
    (out/"report.md").write_text("\n".join(lines)+"\n")
    print("Verified",len(rows),out)

if __name__=="__main__":
    grade(Path(sys.argv[1]))
