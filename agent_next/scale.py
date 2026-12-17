"""Independent checks on aligned measurements, never model text or task IDs."""
from collections import defaultdict
from statistics import median as med
from agent.reasoning.training import number
from agent.verifier.completeness import Incomplete

PHASES = {'fetch_ms':'dataloader', 'compute_ms':'compute', 'dispatch_ms':'dispatch'}


def align(rows, n):
    frames = defaultdict(dict)
    members = {}
    for r in rows:
        k, i = r['rank'], r['iteration']
        identity = (r.get('_host'), r.get('_addr'))
        if (type(k) is not int or not 0 <= k < n or type(i) is not int or i < 0
            or r.get('_rank', k) != k or k in frames[i] or members.setdefault(k,identity) != identity):
            raise Incomplete('invalid rank, step or worker')
        for f in (*PHASES, 'ar_ms', 'captured'):
            number(r[f])
        if 'allocated_mb' in r:
            if not number(r['allocated_mb']) <= number(r['reserved_mb']) <= number(r['total_mb']):
                raise Incomplete('allocator range')
        frames[i][k] = r
    keys = sorted(frames)
    if not keys or keys != list(range(keys[0],keys[-1]+1)) or any(len(g)!=n for g in frames.values()):
        raise Incomplete('missing step or peer')
    groups = [frames[i] for i in keys]
    for a,b in zip(groups,groups[1:]):
        for k in a:
            if b[k]['captured'] < a[k]['captured'] or b[k].get('ooms',0)<a[k].get('ooms',0):
                raise Incomplete('clock or allocator reset')
    return groups


def growth_signal(groups):
    for k in groups[-1]:
        a = [g[k].get('allocated_mb') for g in groups[-10:]]
        if None not in a and len(a)>=5 and sum(y>x for x,y in zip(a,a[1:]))>=2 and a[-1]>a[0]:
            return True
    return False


def trends(groups):
    for k in groups[-1]:
        for width in (96,48,24,16):
            if len(groups)<width:
                continue
            a = [g[k].get('allocated_mb') for g in groups[-width:]]
            if None in a:
                continue
            changes = [y-x for x,y in zip(a,a[1:])]
            slope = med(changes)
            if width>=48 and min(changes)>=0 and a[-1]-a[0]>=4:
                # Slow, batched retention requires increases throughout the horizon.
                blocks=[changes[i*len(changes)//4:(i+1)*len(changes)//4] for i in range(4)]
                if (all(sum(v>0 for v in part)>=2 for part in blocks)
                    and max(changes)<=.25*(a[-1]-a[0]) and a[-1]>a[-9]):
                    yield 'memory_growth',[k],dict(test='long_retention',steps=width,rank=k,
                        net_mib=round(a[-1]-a[0],3),increases=sum(v>0 for v in changes))
                    break
            if slope < .125 or a[-1]-a[0] < 3 or min(changes)<-max(.5,slope):
                continue
            # A new high-water mark or a finite warm-up alone is insufficient.
            blocks = [changes[i*len(changes)//3:(i+1)*len(changes)//3] for i in range(3)]
            if (all(med(b)>0 and sum(x>0 for x in b)>=.6*len(b) for b in blocks)
                and a[-1]-a[-5]>=2*slope and max(changes)<=.4*(a[-1]-a[0])):
                yield 'memory_growth',[k],dict(test='persistent_allocations',steps=width,
                    net_mib=round(a[-1]-a[0],3),slope_mib=round(slope,3),rank=k)
                break


def delays(groups):
    # The slow stage and the extra wait of its peers must occur on the same step.
    hits = defaultdict(list)
    for g in groups:
        if len(g)<2:
            continue
        pre = {k:sum(r[f] for f in PHASES) for k,r in g.items()}
        for k,r in g.items():
            others = [j for j in g if j!=k]
            wait = med(g[j]['ar_ms'] for j in others)-r['ar_ms']
            late = pre[k]-med(pre[j] for j in others)
            if late<25 or not .45*late<=wait<=1.7*late:
                continue
            for f,label in PHASES.items():
                base = med(g[j][f] for j in others)
                diff = r[f]-base
                if diff>=max(30,.45*base) and .65*late<=diff<=1.5*late:
                    hits[(label,k)].append((r['iteration'],round(diff,2),round(wait,2)))
    return hits


def episodes(groups):
    end = groups[-1][0]['iteration']
    for (kind,k),hits in delays(groups[-48:]).items():
        recent = [x for x in hits if x[0]>end-10]
        spaced=[]
        for t,_,_ in hits:
            if not spaced or t-spaced[-1]>=5:
                spaced.append(t)
        if len(recent)>=2 or (recent and len(spaced)>=3 and med(x[1] for x in hits)>=50):
            yield kind,[k],dict(test='paired_wait',rank=k,steps=min(48,len(groups)),
                recent_hits=len(recent),events=hits,columns=['step','excess_ms','peer_wait_ms'])


def collective(groups, reference):
    """Minimum wait per shared step reduces bias from different arrival times."""
    if not reference or len(groups)<5 or len(groups[-1])<2:
        return None
    try:
        ref = align(reference,len(groups[-1]))
        if not 5<=len(ref)<=64:
            return None
        for k,x in groups[-5].items():
            old = ref[-1][k]
            if old['iteration']>=x['iteration'] or old['captured']>=x['captured']:
                return None
            if any(not x.get(key) or old.get(key)!=x[key] for key in ('_host','_addr')):
                return None
        def common(g):
            return min(x['ar_ms'] for x in g.values())
        normal = list(map(common,ref))
        cur = list(map(common,groups[-5:]))
        base = med(normal)
        mad = med(abs(x-base) for x in normal)
        if base<1 or mad>.25*base:
            return None
        limit = base+max(18,.5*base,6*mad)
        return dict(test='common_wait',normal_ms=round(base,2),current_ms=round(med(cur),2),
                    limit_ms=round(limit,2),hits=sum(x>limit for x in cur),steps=5)
    except (ValueError,KeyError,TypeError,ArithmeticError):
        return None
