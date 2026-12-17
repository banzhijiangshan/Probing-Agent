from ..config import dump


def report(s):
    lines=["# Probing 调查记录","",s["question"],"",
           f'来源 {s["source"]} · 模式 {s["mode"]} · 已用预算 {s["budget"]-s["remaining"]}/{s["budget"]}',
           "", "初始观测",dump(s["initial"])]
    for e in s["events"]:
        lines+=["",f'### 第 {e["turn"]} 轮 · {e["by"]} · {e["action"]}',
                f'成本 {e["cost"]} · 剩余 {e["remaining"]}',dump(e.get("observation",{}))]
    r=s.get("result")
    if r:
        lines+=["","## "+r["title"],""]
        if "findings" in s:
            lines.append("涉及 rank "+ (", ".join(map(str,r["ranks"])) or "未定位"))
            lines.extend("- "+f["kind"]+" · "+f["source"]+" · "+dump(f["metrics"]) for f in s["findings"])
        if s["mode"]=="baseline":
            from .explain import explain
            lines.extend("- "+item for item in explain(s))
        lines+=["",r["advice"],"",dump(r)]
    if "native" in s:
        lines+=["","## Probing 补充证据（单独复核）",dump(s["native"])]
    if "analysis" in s:
        lines+=["","## 证据状态",dump(s["analysis"])]
    return "\n".join(lines)



