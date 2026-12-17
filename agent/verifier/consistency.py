"""Cross-check phase timing against samples and communication versus preparation."""
def late_rank(items, steps=3):
    if any(items.get(a,{}).get("status")!="ok" for a in ("prep","wait")):
        return "abstain"
    if any(len(items[a]["data"])!=steps for a in ("prep","wait")):
        return "abstain"
    flags=set()
    for p,w in zip(items["prep"]["data"],items["wait"]["data"],strict=True):
        diff=p[0]-p[1]
        wait=w[0]-w[1]
        if abs(diff)<5 and abs(wait)<5:
            continue
        if abs(diff)<20 or abs(diff+wait)>=10:
            return "abstain"
        flags.add("late0" if diff>0 else "late1")
    return "mixed" if len(flags)>1 else next(iter(flags),"healthy")



def phase_signals(items):
    signals=set()
    for action in ("phases","submit"):
        for key,ms in items.get(action,{}).items():
            if ms>=40:
                signals.add(key.removesuffix("_ms"))
    hits=items.get("sample",{}).get("hits",{})
    signals.update(k for k,v in hits.items() if v>=12)
    return signals
