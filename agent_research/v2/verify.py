"""Verify rank propagation and recurrent stage evidence on a pinned two-rank pair."""
from statistics import median
from ..evidence import STAGES,valid


def pair(rows,field):
    values={(r['rank'],r['tick']):r[field] for r in rows}
    if (len(rows)!=12 or len(values)!=12 or len({r['segment'] for r in rows})!=1
        or any(not valid(v) for v in values.values())):
        raise ValueError('invalid evidence window')
    return [median(values[k,t] for t in range(6)) for k in (0,1)]


def check(first,reference,*,timers=None,samples=None):
    """Report a stage set only when excess time explains the waiting direction."""
    def result(reason,stages=(),rank=None,comm=False):
        kinds=list(stages)+(['collective'] if comm else [])
        return dict(reason=reason,stages=kinds,late=rank,
                    waiter=1-rank if rank is not None else None)
    try:
        a=pair(first,'ar_ms')
        ref=pair(reference,'ar_ms')
        cut=first[0]['segment']
        if reference[0]['segment']>=cut or min(a)<0 or min(ref)>20:
            return result('bad_reference')
        diff=abs(a[0]-a[1])
        common=min(a)-min(ref)
        comm=common>=18
        if diff<25:
            if comm:
                return result('shared_wait',comm=True)
            if max(a)<20:
                return result('quiet',['healthy'])
            return result('uncertain')
        k=int(a[1]<a[0])
        evidence=[]
        if timers is not None:
            if timers[0]['segment']!=cut:
                return result('wrong_cut')
            for x in timers:
                if x['ar_ms']!=next(r['ar_ms'] for r in first if
                        (r['rank'],r['tick'])==(x['rank'],x['tick'])):
                    return result('wrong_cut')
            v={s:pair(timers,s+'_ms') for s in STAGES}
            evidence.append({s:z[k]-z[1-k] for s,z in v.items() if z[k]-z[1-k]>=25})
        if samples is not None:
            b=pair(samples,'ar_ms')
            if (samples[0]['segment']!=cut+1 or not all(x['sampled']==1 for x in samples)
                or abs(b[1-k]-b[k]-diff)>max(15,.28*diff)
                or abs(min(b)-min(a))>max(15,.35*min(a))):
                return result('no_recurrence',rank=k,comm=comm)
            h={s:pair(samples,s+'_hits') for s in STAGES}
            evidence.append({s:2*(z[k]-z[1-k]) for s,z in h.items() if z[k]-z[1-k]>=10})
        if not evidence:
            return result('missing',rank=k,comm=comm)
        if len(evidence)>1 and set(evidence[0])!=set(evidence[1]):
            return result('conflict',rank=k,comm=comm)
        # Timer duration is quantitative. A sampled hit is a lower bound;
        # use hits as independent votes when a full timer is already present.
        if not evidence[0] or not .55*diff<=sum(evidence[0].values())<=1.45*diff:
            return result('unexplained',rank=k,comm=comm)
        return result('supported',list(evidence[0]),k,comm)
    except (ValueError,KeyError,IndexError,TypeError,StopIteration,OverflowError):
        return result('invalid')
