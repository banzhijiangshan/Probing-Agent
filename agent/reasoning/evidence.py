"""Valid evidence can come from initial visibility or successful calls."""
def evidence(s):
    return {**s["initial"].get("visible",{}),
            **{e["action"]:e["observation"] for e in s["events"] if "observation" in e}}



def availability(s, actions):
    items=evidence(s)
    return {a:items.get(a,{}).get("status","unqueried") for a in actions}


def valid(s):
    return {a:x["data"] for a,x in evidence(s).items() if x.get("status")=="ok"}

