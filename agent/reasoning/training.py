"""Window-level evidence, never labels, filenames or model output."""
from collections import defaultdict
from math import isfinite
from statistics import median
from ..config import CONF
from ..verifier.completeness import Incomplete


def number(x):
    if type(x) not in (int,float) or not isfinite(x) or x<0:
        raise ValueError("non-finite or negative measurement")
    return x


def fact(kind, ranks, **metrics):
    return dict(kind=kind, ranks=sorted(ranks), metrics=metrics)


def groups(rows, expected, now, clock, scale=1):
    by=defaultdict(list)
    for r in rows:
        if type(r['rank'])!=int or not 0<=r['rank']<expected:
            raise Incomplete("unexpected rank")
        number(r[clock])
        by[r['rank']].append(r)
    if len(by)!=expected:
        raise Incomplete("missing rank")
    for rr in by.values():
        rr.sort(key=lambda r:r[clock])
        if not -1 <= now-rr[-1][clock]/scale <= CONF["window_s"]:
            raise Incomplete("stale or future")
    return by


def allocator(by, native=False):
    findings=[]
    for rank,rr in by.items():
        if native:
            if len({r['device_id'] for r in rr})!=1:
                raise Incomplete("multiple devices per rank")
            rr=[{k+'_mb':number(r[k+'_bytes'])/1048576 for k in ('allocated','reserved','total','free')} for r in rr]
        if not any('allocated_mb' in r for r in rr):
            continue
        a=[number(r['allocated_mb']) for r in rr]
        for r in rr:
            total=number(r['total_mb'])
            if not (0 < total and number(r['free_mb'])<=total and r['allocated_mb']<=number(r['reserved_mb'])<=total):
                raise Incomplete("allocator counters")
        if 'captured' in rr[-1] and rr[-1]['captured']-rr[0]['captured']>CONF['window_s']:
            rr=[r for r in rr if rr[-1]['captured']-r['captured']<=CONF['window_s']]
            a=[r['allocated_mb'] for r in rr]
        counts=[number(r.get("ooms",0)) for r in rr]
        if counts!=sorted(counts):
            raise Incomplete("allocator reset")
        if counts[-1]>counts[0]:
            findings.append(fact("oom",[rank],new_oom=counts[-1]-counts[0]))
        if len(rr)>=3 and max(r["free_mb"]/r["total_mb"] for r in rr[-3:])<.05:
            findings.append(fact("memory_pressure",[rank],free_mb=round(rr[-1]['free_mb'],1),
                                 total_mb=round(total),allocated_mb=round(a[-1],1)))
        if len(a)>=8:
            v=a[-10:]
            gain=median(v[-2:])-median(v[:2])
            rises=sum(y>x for x,y in zip(v,v[1:]))
            # Parameter/optimizer memory is fixed overhead. A large base must
            # not hide repeated smaller allocations that survive step boundaries.
            sustained=(gain>=64 and rises>=.75*(len(v)-1) and v[-1]>=max(v)*.97)
            deltas=[y-x for x,y in zip(v,v[1:])]
            small=(median(deltas)>=4 and min(deltas)>=-2
                   and v[-1]-v[-4]>=.15*gain and max(deltas)<=.50*gain)
            if sustained and (gain>=.05*v[0] or small):
                findings.append(fact("memory_growth",[rank],growth_mb=round(gain,1),samples=len(v),rises=rises))
    return findings


def steps(rows, n, now, console=False):
    by=groups(rows,n,now,"captured")
    frames={}
    for rank,rr in by.items():
        ids=[r['iteration'] for r in rr]
        if any(type(i)!=int or i<0 for i in ids) or len(ids)!=len(set(ids)):
            raise Incomplete("duplicate or invalid step")
        frames[rank]={r['iteration']:r for r in rr}
    common=sorted(set.intersection(*(set(d) for d in frames.values())))[-16:]
    if len(common)<3 or common!=list(range(common[0],common[-1]+1)) or any(max(d)!=common[-1] for d in frames.values()):
        raise Incomplete("unaligned steps")
    aligned={k:[d[i] for i in common] for k,d in frames.items()}
    fields={"prep":"late_rank"} if console else {"fetch_ms":"dataloader","compute_ms":"compute","dispatch_ms":"dispatch"}
    comm="collective" if console else "ar_ms"
    for rr in aligned.values():
        for r in rr:
            for k in [*fields,comm]:
                number(r[k])
    facts=[] if console else allocator(aligned)
    last=common[-5:]
    if any([r['captured'] for r in rr]!=sorted(r['captured'] for r in rr)
           or now-rr[-len(last)]['captured']>CONF['window_s'] for rr in aligned.values()):
        raise Incomplete("stale timing")
    votes=defaultdict(list)
    suspicious=False
    balanced=[]
    for i in last:
        group=[frames[k][i] for k in range(n)]
        pre=[sum(r[f] for f in fields) for r in group]
        waits=[r[comm] for r in group]
        spread=max(pre)-min(pre)
        possible=False
        for f,kind in fields.items():
            x=[r[f] for r in group]
            for k,v in enumerate(x):
                others=[j for j in range(n) if j!=k]
                ref=median(x[j] for j in others) if others else 0
                diff=v-ref
                gap=median(waits[j] for j in others)-waits[k] if others else 0
                extra=pre[k]-median(pre[j] for j in others) if others else 0
                if diff>=15 and v>=1.6*ref and extra>=.65*diff and .4*extra<=gap<=1.8*extra:
                    votes[(kind,(k,))].append((v,ref,gap))
                    possible=True
            if f=='fetch_ms' and min(x)>20 and all(v>.55*(a+b) for v,a,b in zip(x,pre,waits)):
                votes[("dataloader",tuple(range(n)))].append((min(x),0,0))
                possible=True
        if n>1 and not possible and min(waits)>=20 and spread<.25*min(waits) and min(waits)>.6*max(pre):
            votes[("communication",tuple(range(n)))].append((median(waits),median(pre),spread))
        balanced.append(min(pre)>=40 and spread<.5*min(pre)
                        and min(waits)<.6*max(pre) and max(waits)<max(pre))
        suspicious |= spread>=15 or max(waits)>=20 or max(waits)-min(waits)>=12
    for (kind,ranks),v in votes.items():
        if len(v)>len(last)//2:
            vals=[round(median(c),2) for c in zip(*v)]
            metrics=dict(hits=len(v),steps=len(last),end=last[-1])
            if kind=="communication":
                metrics.update(collective_ms=vals[0],prep_ms=vals[1],prep_spread_ms=vals[2])
            else:
                metrics.update(stage_ms=vals[0],peer_ms=vals[1],peer_extra_wait_ms=vals[2])
            facts.append(fact(kind,ranks,**metrics))
    if not facts and not votes and (not suspicious or sum(balanced)>=max(3,len(last)-1)):
        facts.append(fact("healthy",[],steps=len(last),end=last[-1]))
    return facts


def analyze(action,rows,n,now,stall):
    if action in ("steps","console"):
        return steps(rows,n,now,action=="console")
    if action=="memory":
        by=groups(rows,n,now,"ts",1e6)
        return allocator({k:[r for r in rr if now-r["ts"]/1e6<=CONF["window_s"]] for k,rr in by.items()},True)
    if action=="pulse":
        by=groups(rows,n,now,'captured')
        stopped={}
        for k,rr in by.items():
            r=rr[-1]
            if type(r['iteration'])!=int or r['iteration']<0:
                raise Incomplete("pulse counter")
            if r['phase'] not in ('fetch','compute','dispatch','collective','checkpoint','idle','other'):
                raise Incomplete("unknown phase")
            age=r['captured']-number(r['since'])
            if age<0 or now-r["captured"]>5:
                raise Incomplete("stale pulse")
            if (len(rr)>=2 and age>=stall and r["captured"]-rr[-2]["captured"]<=5 and r["captured"]-rr[-2]["captured"]>=.25
                and all(r[f]==rr[-2][f] for f in ("iteration","since","phase")) and r['phase']!='idle'):
                stopped[k]=r
        if not stopped:
            return []
        origin={k:r for k,r in stopped.items() if r['phase']!='collective'}
        kind="hang" if origin else "collective_block"
        return [fact(kind,origin or stopped,phases={str(k):v['phase'] for k,v in stopped.items()},
                     min_seconds=round(min(r['captured']-r['since'] for r in stopped.values()),2))]
    if action=="flight":
        by=groups(rows,n,now,'snapshot_id',1e9)
        pending=defaultdict(dict)
        for k,rr in by.items():
            for r in rr:
                if (r['snapshot_id']==rr[-1]['snapshot_id'] and r['world_size']==n
                    and r['state'] in ('started','scheduled') and 0<number(r['time_created_ns'])<=r['snapshot_id']-stall*1e9):
                    if not r['profiling_name'] or r["pg_id"] is None:
                        raise Incomplete("incomplete collective identity")
                    key=(str(r['pg_id']),number(r['collective_seq_id']))
                    if k in pending[key]:
                        raise Incomplete("ambiguous collective")
                    pending[key][k]=str(r['profiling_name'])
        for (pg,seq),ops in sorted(pending.items()):
            if len(ops)==n and n>1:
                mismatch=len(set(ops.values()))>1
                return [fact('collective_mismatch' if mismatch else 'collective_block',ops,
                             pg=pg,sequence=seq,distinct_ops=len(set(ops.values())))]
        return []
    if action=="profile":
        by=groups(rows,n,now,'ended_at_us',1e6)
        evidence=[]
        for k,rr in by.items():
            captures={r["capture_id"] for r in rr if now-r["ended_at_us"]/1e6<=CONF["window_s"]
                      and "dataloader" in str(r['bucket_name']).lower() and "next" in str(r['bucket_name']).lower()
                      and number(r['self_us'])>=max(20000,.5*number(r['wall_us']))}
            if len(captures)>=2:
                evidence.append(fact('dataloader',[k],slow_profiles=len(captures)))
        return evidence
    raise ValueError("unknown source")


def sync_comparison(rows,reference,n):
    """Compare matched workers to an explicitly supplied, known-normal period."""
    try:
        if n<2 or len(reference)%n or not 5<=len(reference)//n<=64:
            return
        end=max(r['iteration'] for r in rows)
        start=min(r['iteration'] for r in reference)
        before,after,prep=[],[],[]
        for k in range(n):
            old=sorted([r for r in reference if r['rank']==k],key=lambda r:r['iteration'])
            cur=sorted([r for r in rows if r['rank']==k and r['iteration']>end-5],key=lambda r:r['iteration'])
            if ([r['iteration'] for r in old]!=list(range(start,start+len(reference)//n))
                or [r['iteration'] for r in cur]!=list(range(end-4,end+1))
                or old[-1]['iteration']>=end-4
                or max(number(r['captured']) for r in old)>=cur[0]['captured']):
                return
            if (not cur[0]['_host'] or not cur[0]['_addr'] or
                len({(r['_host'],r['_addr']) for r in old+cur})!=1):
                return
            before.append(median(number(r['ar_ms']) for r in old))
            after.append(median(r['ar_ms'] for r in cur))
            if any(median(r[key] for r in cur)>15 for key in ('fetch_ms','dispatch_ms')):
                return
            prep.append(median(sum(r[f] for f in ('fetch_ms','compute_ms','dispatch_ms')) for r in cur))
        if min(before)<20 or max(before)>1.35*min(before) or max(prep)-min(prep)>=.25*min(after):
            return
        return dict(normal_ms=round(median(before),2),current_ms=round(median(after),2),
                    max_ratio=round(max(x/y for x,y in zip(after,before)),3),
                    min_ratio=round(min(x/y for x,y in zip(after,before)),3))
    except (ValueError,KeyError,TypeError,ArithmeticError):
        return
