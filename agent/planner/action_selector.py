import json
from .planner import ask
from ..config import digest
from ..reasoning.reasoner import support

def parse(mode,text,mapping):
    if mode=="letter":
        return mapping.get(text)
    if mode=="json":
        try:
            pairs=json.loads(text,object_pairs_hook=lambda xs:tuple(xs))
            if not isinstance(pairs,tuple) or len(pairs)!=1 or pairs[0][0]!="action":
                return None
            action=pairs[0][1]
        except (ValueError,TypeError):
            return None
    else:
        action=text.strip().splitlines()[-1] if text.strip() else ""
    return action if action in mapping.values() else None



def choose(s,available,ends,infer,manual):
    if manual is not None:
        if manual not in available and manual not in ends:
            raise ValueError("unknown, repeated or over-budget action")
        return manual,dict(by="operator")
    if s["mode"]=="baseline":
        from .baseline import decide
        return decide(s,available,ends,infer)
    if s["mode"]=="rule":
        action=support(s)
        if action=="abstain" and available:
            order=("overview","prep","wait","phases","submit","sample","peer")
            action=next((a for a in order if a in available),next(iter(available)))
        return action,dict(by="rule")
    if infer is None:
        raise ValueError("no model configured")
    q,mapping=ask(s)
    reply=infer(q)
    action=parse(s["mode"],reply["text"],mapping)
    return action,dict(by="model",request_hash=digest(q),mapping=mapping,reply=reply)

