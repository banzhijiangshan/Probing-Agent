"""Offline-only bounded enumerator. Never imported by the policy or training process."""
from itertools import combinations
from functools import lru_cache


def enumerate_paths(worlds,remaining,budget,deadline,ttl,*,measured=(),elapsed=0):
    """Each world provides the same actions, public costs and label-free visible signatures.

    signature is the visible response under that world. duration is the realized
    latency. pin is time to capture before transfer. Expired queries reveal only
    their fallback signature. Signatures include statuses and any public timing.
    """
    ids = tuple(range(len(worlds)))
    names = tuple(sorted(remaining))
    if not worlds or min(deadline,ttl,budget,elapsed)<0:
        raise ValueError('invalid finite experiment')
    for a in names:
        entries = [w[a] for w in worlds]
        if len({t['cost'] for t in entries})!=1 or any(
                not 0<=t.get('pin',t['duration'])<=t['duration'] or t['cost']<0 for t in entries):
            raise ValueError('action contract')
    @lru_cache(None)
    def search(group,actions,left,t):
        best = {}
        for a in actions:
            price = worlds[group[0]][a]['cost']
            if price>left or t>=deadline:
                continue
            bins = {}
            for i in group:
                r = worlds[i][a]
                span = r['duration']
                if t+span>=deadline:
                    sig = ('deadline',)
                else:
                    valid = t+r.get('pin',span)<ttl
                    sig = (span,r['signature'] if valid else r['fallback'])
                bins.setdefault(sig,[]).append(i)
            for b,c in combinations(bins.values(),2):
                for i in b:
                    for j in c:
                        k = tuple(sorted((i,j)))
                        if k not in best or best[k][0]>price:
                            best[k] = price,(a,)
            for sig,b in bins.items():
                if sig==('deadline',) or len(b)<2:
                    continue
                for k,(more,path) in search(tuple(b),tuple(z for z in actions if z!=a),
                                             left-price,t+sig[0]).items():
                    if k not in best or best[k][0]>more+price:
                        best[k] = price+more,(a,)+path
        return best
    return search(ids,tuple(a for a in names if a not in measured),budget,elapsed)


def classify(worlds,actions,budget,deadline,ttl):
    legal = enumerate_paths(worlds,actions,budget,deadline,ttl)
    total = sum(worlds[0][a]['cost'] for a in actions)
    relaxed = enumerate_paths(worlds,actions,total,deadline,ttl)
    possible = enumerate_paths(worlds,actions,total,float('inf'),float('inf'))
    return {pair:('reachable' if pair in legal else 'loss_limit' if pair in relaxed else
                  'time_limit' if pair in possible else 'indistinguishable')
            for pair in combinations(range(len(worlds)),2)}
