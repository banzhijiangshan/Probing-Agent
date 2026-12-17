from ..reasoning.evidence import evidence

def view(s):
    records=evidence(s)
    if s["source"]!="replay":
        records={k:{a:v for a,v in r.items() if a in ("status","data")} for k,r in records.items()}
    return dict(question=s["question"],initial={k:v for k,v in s["initial"].items() if k!="visible"},
                evidence=records,remaining=s["remaining"])

