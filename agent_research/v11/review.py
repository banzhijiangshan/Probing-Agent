"""Review closed events without updating the live policy or taking follow-up actions."""
from agent.verifier.completeness import Incomplete
from ..v2.verify import pair
from ..v5.evidence import STAGES
from ..v6.evidence import ScopedEvent
from ..v92.conflict import contradictions
from .windows import read_windows


def review(live, scope, *, reference, segments, age=60.):
    """Read one trusted quiet baseline and up to 15 later windows in a single query."""
    targets = list(segments)
    if (type(reference) is not int or not targets or
            any(type(s) is not int or s <= reference for s in targets)):
        raise ValueError('expected events after the reference')
    windows = read_windows(live, scope, [reference, *targets], age=age)
    ref = windows.pop(reference)
    if max(pair(ref, 'ar_ms')) >= 20:
        raise Incomplete('bad reference')
    results = {}
    for s, rows in windows.items():
        event = ScopedEvent(s, ref)
        event.add(rows, STAGES)
        reason, level, answer = event.verdict()
        d = dict(segment=s, level=level, reason=reason or 'source_missing', answer=answer,
                 missing=sorted(event.absent), snapshot=event.snapshot, wait_gap_ms=event.gap)
        if level == 'verified' and contradictions(d, rows, ref):
            d.update(level='unknown', reason='conflicting_steps',
                     answer=dict(late=None, waiter=None, stages=[]))
        results[s] = d
    return results
