from ..config import CONF
from ..tools.registry import PROFILES

MODES=("letter","json","free","rule","baseline")


def begin(initial,source="health",budget=6,mode="json",seed=31415,question="定位训练延迟"):
    if (source not in PROFILES or type(budget)!=int or not 0<=budget<=CONF["max_budget"]
        or mode not in MODES or type(seed)!=int or not 0<=seed<2**31 or not isinstance(question,str)
        or not 0<len(question.strip())<=CONF["max_question"]):
        raise ValueError("invalid request")
    return dict(source=source,initial=initial,question=question,budget=budget,remaining=budget,
                mode=mode,seed=seed,events=[],status="active")



