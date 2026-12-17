"""Public action contracts and a ledger for a two-rank, aligned slow-step window."""
from math import isfinite

STAGES = ('fetch', 'compute', 'dispatch')
FIELDS = dict(peer=(), phases=STAGES[:2], submit=STAGES[2:], sample=STAGES)
SOURCE = dict(peer='summary', phases='phase_timer', submit='phase_timer', sample='sampler')
COST = dict(peer=1, phases=2, submit=1, sample=3)


def valid(x):
    return type(x) in (float, int) and isfinite(x) and x>=0


def normalize(name, obs):
    if not isinstance(obs,dict):
        return {'status':'invalid'}
    status=obs.get('status')
    if status!='ok':
        return {'status':status if status in ('timeout','stale','partial','unavailable',
                    'rank_unreachable','masked','error','deadline') else 'invalid'}
    try:
        d=obs['data']
        if obs['rank']!=1 or type(obs['rank'])!=int or not isinstance(d,dict):
            raise ValueError
        if name=='sample':
            if d.get('period_ms')!=2:
                raise ValueError
            vals={f:d['hits'][f] for f in FIELDS[name]}
        elif name=='peer':
            vals={f:d[f] for f in ('prep_ms','ar_ms')}
        else:
            vals={f:d[f+'_ms'] for f in FIELDS[name]}
        if not all(valid(x) for x in vals.values()):
            raise ValueError
        return dict(status='ok',values=vals)
    except (KeyError,ValueError,TypeError,OverflowError):
        return {'status':'invalid'}


def assess(wait, ledger):
    positive={s:[] for s in STAGES}
    negative={s:[] for s in STAGES}
    slow=wait>=40
    peer=None
    for name,obs in ledger.items():
        if obs['status']!='ok':
            continue
        v=obs['values']
        if name=='peer':
            if v['ar_ms']<20 and v['prep_ms']>=40 and abs(v['prep_ms']-wait)<=max(25,wait*.4):
                peer='late'
            elif max(v.values())<10:
                peer='normal'
            else:
                peer='other'
            continue
        for stage,x in v.items():
            if x>=(12 if name=='sample' else 40):
                positive[stage].append(name)
            elif name!='sample':  # a sampler miss is not a timed negative observation
                negative[stage].append(name)
    supported=[s for s in STAGES if positive[s]]
    candidates=[s for s in STAGES if not negative[s]]
    conflict=(len(supported)>1 or any(negative[s] for s in supported)
              or (slow and (peer in ('other','normal') or not candidates))
              or (not slow and (peer in ('other','late') or bool(supported))))
    unique=None
    if not conflict:
        if slow and len(supported)==1:
            unique=supported[0]
        elif not slow and peer=='normal':
            unique='healthy'
    paired=slow and peer=='late'
    level=('stage' if unique in STAGES else 'normal' if unique=='healthy'
           else 'rank' if paired else 'symptom' if slow else 'unknown')
    return dict(level=level,unique=unique,late_rank=1 if paired else None,
                waiting_rank=0 if paired else None,stage_rank=1 if unique in STAGES else None,
                symptom='rank0_long_collective' if slow else 'no_slow_step_observed',
                remaining=candidates if unique is None else [],
                positive=positive,negative=negative,conflict=conflict,peer=peer,
                missing={n:v['status'] for n,v in ledger.items() if v['status']!='ok'})
