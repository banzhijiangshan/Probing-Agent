"""Status by source, independent of injected cause."""
STAGES=("fetch","compute","dispatch")
COST={"peer":1,"phases":2,"submit":1,"sample":3}
# Status of each observation source. No status is chosen from the fault label.
MASKS={
    "O00": {},  # full at reset
    "O01": {},  # coarse only, detailed observations retrievable
    "O02": dict.fromkeys(COST,"rank_unreachable"),
    "O03": {"submit":"masked"},
    "O04": {"phases":"timeout","submit":"timeout"},
    "O05": {"peer":"stale","phases":"stale","submit":"stale","sample":"stale"},
    "O06": {"phases":"partial","submit":"partial","sample":"unavailable"},
}
BUDGET=6


from copy import deepcopy
def observe(summary,mask):
    # Round to the nearest 40 ms, preserving the raw value only outside the policy.
    rounded=40*int((summary["rank0_ms"]+20)//40)
    init={"rank":0,"allreduce_ms_rounded":rounded,"resolution_ms":40,"steps":5}
    p=summary["rank1"]
    payload={"peer":{"prep_ms":p["prep"],"ar_ms":p["ar"]},
             "phases":{"fetch_ms":p["fetch"],"compute_ms":p["compute"]},
             "submit":{"dispatch_ms":p["dispatch"]},
             "sample":{"period_ms":2,"hits":summary["hits"]}}
    if mask=="O06":
        payload["peer"]={k:40*int((v+20)//40) for k,v in payload["peer"].items()}
        payload["peer"]["resolution_ms"]=40
    source={}
    for name,values in payload.items():
        failure=MASKS[mask].get(name)
        source[name]={"status":failure} if failure else {"status":"ok","rank":1,"data":values}
    if mask=="O00":
        init["visible"]=deepcopy(source)
    return init,source



