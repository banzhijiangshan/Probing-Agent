from ..reasoning.reasoner import reason


def refresh(state):
    state["analysis"]=reason(state)
    return state


def record(state,event):
    state["events"].append(event)
    return refresh(state)
