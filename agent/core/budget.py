def affordable(costs, seen, remaining):
    return {a:c for a,c in costs.items() if a not in seen and c<=remaining}


def charge(state, cost):
    if type(cost)!=int or not 0<cost<=state["remaining"]:
        raise ValueError("invalid cost")
    state["remaining"]-=cost
    return state["remaining"]
