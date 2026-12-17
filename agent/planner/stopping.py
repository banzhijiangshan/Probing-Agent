import time

def expired(s):
    return any(time.time()>r["expires"] for r in
               [s.get("probe",{})]+[e.get("observation",{}) for e in s["events"]] if "expires" in r)


def terminal(action,s):
    if not action:
        return "invalid_output"
    if action=="abstain" and not s["remaining"]:
        return "budget_exhausted"
    return "decision"
