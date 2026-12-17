"""Offline grader. No truth, trial number or profile sent to reference()."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from ..observation_masks import BUDGET,COST,MASKS,STAGES,observe
from ..baselines import reference
from ..datasets import windows,TRIALS
from ..evaluation.truth import labels
from ..environments import Episode

POLICIES=("initial","fixed","sample_first","adaptive")
TRIALS=range(1,21)


def canon(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"))


def evaluate(folder,budget):
    data=windows(folder)
    gold=labels(folder)
    delayed=[t for t in TRIALS if gold[t] in STAGES]
    stats={}
    replay=[]
    for mask in MASKS:
        views=[observe(data[t],mask) for t in delayed]
        initial=set(canon(v[0]) for v in views)
        all_views=set(map(canon,views))
        item={"initial_variants":len(initial),"all_action_variants":len(all_views)}
        stats[mask]=item
        for policy in POLICIES:
            counts=Counter(correct=0,wrong=0,abstain=0,cost=0)
            for t in TRIALS:
                ep=Episode(data[t],mask,budget)
                answer=reference(ep.initial,ep.step,budget,policy)
                outcome="abstain" if answer=="abstain" else "correct" if answer==gold[t] else "wrong"
                counts[outcome]+=1
                counts["cost"]+=budget-ep.remaining
                replay.append(dict(trial=t,profile=mask,policy=policy,initial=ep.initial,
                                   trace=ep.log,answer=answer,remaining=ep.remaining))
            item[policy]=dict(counts)
    initial=canon(observe(data[delayed[0]],"O01")[0])
    digest=sha256(initial.encode()).hexdigest()
    ok=(all(stats[m]["initial_variants"]==1 for m in MASKS if m!="O00")
        and all(stats[m]["all_action_variants"]==1 for m in ("O02","O05","O06"))
        and all(observe(data[t],"O01")[0]["allreduce_ms_rounded"]==0 for t in TRIALS if gold[t]=="healthy")
        and json.loads(initial)["allreduce_ms_rounded"]==80)
    backend=(folder/"backend").read_text().strip()
    seed=(folder/"seed").read_text().strip()
    out=folder/f"budget-{budget}"
    out.mkdir(exist_ok=True)
    result=dict(backend=backend,seed=seed,budget=budget,costs=COST,matched=ok,profiles=stats)
    (out/"results.json").write_text(json.dumps(result,indent=2))
    (out/"trajectories.jsonl").write_text("".join(canon(row)+"\n" for row in replay))
    lines=[f"# 不完整观测回放 · {backend} · seed {seed} · 预算 {budget}","",
           "一次双进程训练，20 个窗口，每个窗口 5 步。每种设置重放相同的 15 个故障窗口与 5 个正常窗口。",
           f"观测一致性验收 {ok}。首个故障的 O01 初始输入及 SHA-256 如下。","",
           f"`{initial}`","",f"`{digest}`","",
           "## 首个随机区组的原始计时中位数（毫秒）","",
           "|窗口|注入位置|rank 0 AllReduce|rank 1 取数|rank 1 计算|rank 1 提交前|rank 1 AllReduce|",
           "|---|---|---:|---:|---:|---:|---:|"]
    for t in range(1,5):
        v=data[t]
        r=v["rank1"]
        lines.append(f'|{t}|{gold[t]}|{v["rank0_ms"]}|{r["fetch"]}|{r["compute"]}|{r["dispatch"]}|{r["ar"]}|')
    lines+=["","## 回放结果","",
            "前两列计数仅比较故障窗口的输入，分别统计初始输入和初始输入加所有动作返回值的不同版本数。策略列按全部 20 个窗口报告正确 / 错误 / 暂不归因 / 总成本。","",
            "|设置|初始版本|全部版本|只看初始|汇总优先|采样优先|按证据选择|","|---|---:|---:|---|---|---|---|"]
    for mask,v in stats.items():
        cells=[" / ".join(str(v[p][k]) for k in ("correct","wrong","abstain","cost")) for p in POLICIES]
        lines.append(f'|{mask}|{v["initial_variants"]}|{v["all_action_variants"]}|'+
                     "|".join(cells)+"|")
    lines+=["","## 首组故障在 O01 和 O04 下的动作",""]
    for row in replay:
        t=row["trial"]
        if t<=4 and t in delayed and row["policy"]=="adaptive" and row["profile"] in ("O01","O04"):
            path=" → ".join(r["action"]+" ("+r["observation"]["status"]+")" for r in row["trace"])
            lines.append(f'- {row["profile"]} 窗口 {t}　{path} → {row["answer"]}')
    lines+=["","计时来自真实训练与人工注入。缺失、查询成本和动作返回由离线环境控制。采样与计时共用目标进程。规则已知故障集合与延迟量级，此结果仅验证环境。"]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    print(out/"report.md", "matched",ok)
    return ok


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--budget",type=int,default=BUDGET)
    args=parser.parse_args()
    if not evaluate(args.folder,args.budget):
        raise SystemExit("observation mismatch, inspect report")

