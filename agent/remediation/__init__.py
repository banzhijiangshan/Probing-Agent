"""Proposal only. No write tool is registered."""
from ..memory.knowledge import lookup

def proposal(result):
    return {"kind":"manual_review","instruction":lookup(result["verified"]),
            "approval_required":True,"executed":False}
