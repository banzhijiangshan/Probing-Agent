"""Evidence categories, not model probabilities."""
def uncertainty(answer,statuses,remaining_actions):
    if answer!="abstain":
        return "supported"
    if remaining_actions:
        return "needs_observation"
    if any(x not in ("ok","unqueried") for x in statuses.values()):
        return "missing_evidence"
    return "insufficient"
