"""Ground the operator report in unrounded measurements, not model prose."""
from ..reasoning.evidence import valid
from ..planner.baseline import measurements


def explain(s):
    r = s["result"]
    name = r["verified"]
    data = valid(s)
    if name == "abstain":
        why = {"unsupported":"模型判断与现有证据不符。",
               "stale":"观测窗口已过期，请重新采集。",
               "invalid_output":"模型未返回合法动作。",
               "budget_exhausted":"调查预算耗尽。",
               "incomplete_membership_or_samples":"作业成员或初始计时不完整。"}
        lines = [why.get(r["reason"],"当前证据无法支持唯一归因。")]
        if r["missing"]:
            lines.append("缺失项 " + "、".join(f"{k} ({v})" for k,v in r["missing"].items()))
        return lines
    if s["source"] in ("live","snapshot"):
        lines = []
        for row in measurements(s):
            d, w = row["prep0_minus_1"], row["wait0_minus_1"]
            label = "两侧接近" if abs(d)<5 else f"rank {int(d<0)} 准备较慢，rank {int(d>0)} 等待较久"
            lines.append(f'第 {row["step"]} 步，{label}。按 rank 0 减 rank 1 计算，准备时间差 {d} ms，通信时间差 {w} ms。')
        lines.append("只能定位到步和进程。需要阶段计时才能细分取数、计算和提交前停顿。")
        return lines
    if s["source"] == "health" and "overview" in data:
        overview = data["overview"]
        return [f'主进程概览状态 {overview["status"]}，返回 {len(overview["findings"])} 条发现。仅覆盖当前主进程。']
    if s["source"] != "replay":
        return []
    lines = [f'rank 0 的 AllReduce 约 {s["initial"]["allreduce_ms_rounded"]} ms，按观测精度取整。']
    if "peer" in data:
        peer=data["peer"]
        unit = "约 " if "resolution_ms" in peer else ""
        lines.append(f'rank 1 的准备时间{unit}{peer["prep_ms"]} ms，通信时间{unit}{peer["ar_ms"]} ms。')
    stages = dict(fetch="取数",compute="计算",dispatch="提交前等待")
    timings = {**data.get("phases",{}), **data.get("submit",{})}
    hits = data.get("sample",{}).get("hits",{})
    for key, title in stages.items():
        fields = []
        if key+"_ms" in timings:
            fields.append(str(timings[key+"_ms"])+" ms")
        if key in hits:
            fields.append(f"采样命中 {hits[key]} 次")
        if fields:
            lines.append(f"rank 1 {title} · " + "，".join(fields))
    if name in stages:
        lines.append("证据支持该阶段延迟，尚不能确定底层硬件、链路或软件故障。")
    return lines
