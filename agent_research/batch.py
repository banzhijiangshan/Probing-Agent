"""Fuse the projections on one Probing table. No extra HTTP or MCP contracts."""
from copy import copy
from .evidence import FIELDS,valid
from .v3 import investigate,TOOLS

COLUMNS='ar_ms,fetch_ms,compute_ms,dispatch_ms'


def from_batch(policy,rows,reference,read,*,max_loss=1.5,deadline_ms=2500):
    """Call with a complete checked MCP fanout. Charge both projections even on early stop."""
    if not valid(max_loss) or max_loss<sum(policy.loss[k] for k in TOOLS[:2]):
        raise ValueError('insufficient estimated allowance for both projections')
    def local(a):
        if a=='sample':
            return read(a)
        if any(not valid(r.get(k+'_ms')) for r in rows for k in FIELDS[a]):
            return 'partial',[]
        return 'ok',rows
    p=copy(policy)
    p.order=TOOLS
    # Local projections have already been retrieved in the initial MCP response.
    p.ms={**policy.ms,'phases':0.,'submit':0.}
    d=investigate(p,rows,reference,local,6,max_loss=max_loss,deadline_ms=deadline_ms)
    d['projected_points']=d['cost']
    d['cost']=3+3*int(any(e['action']=='sample' for e in d['events']))
    d['remaining']=6-d['cost']
    d['estimated_loss']=sum(policy.loss[a] for a in TOOLS[:2])+(
        policy.loss['sample'] if d['cost']==6 else 0.)
    return d
