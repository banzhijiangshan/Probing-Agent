"""Per-event evidence. A later sample has a separate scope even if waits match."""
from itertools import combinations
from ..evidence import STAGES, valid
from ..v2.verify import check, pair

FIELDS = dict(summary=(), phases=STAGES[:2], submit=STAGES[2:], fused=STAGES)
CASES = [list(h) for n in (1,2,3) for h in combinations(STAGES, n)]


def discriminate(cases, fields):
    """Unordered pairs separated by observing the membership of these stages."""
    keys = [set(h).intersection(fields) for h in cases]
    return sum(x != y for x,y in combinations(keys, 2))


def index(rows, segment):
    pair(rows, 'ar_ms')
    if any(type(r[k]) is not int for r in rows for k in ('rank','tick','segment','captured')):
        raise ValueError('nonintegral event identity')
    if rows[0]['segment'] != segment or any(r['captured'] < 0 for r in rows):
        raise ValueError('wrong segment')
    return {(r['rank'], r['tick']):r for r in rows}


def vote(diff):
    """A dominant effect with contrary evidence is not a stable observation."""
    if sum(x>=25 for x in diff)>=5 and min(diff)>=-10:
        return True
    if sum(abs(x)<=10 for x in diff)>=5 and max(map(abs,diff))<25:
        return False
    return None


class Event:
    def __init__(self, segment, reference):
        self.segment, self.reference = segment, reference
        self.first = None
        self.base = dict(stages=[], late=None, waiter=None)
        self.snapshot = {}
        self.absent = set()
        self.cases = [list(h) for h in CASES]
        self.gap = []

    def add(self, rows, fields):
        obs = index(rows, self.segment)
        if self.first is None:
            self.first = [{k:r[k] for k in ('rank','tick','segment','captured','ar_ms')} for r in rows]
            self.base = check(rows, self.reference)
        old = index(self.first, self.segment)
        if any((old[k]['ar_ms'], old[k]['captured']) != (r['ar_ms'], r['captured'])
               for k,r in obs.items()):
            raise ValueError('unaligned views')
        k = self.base['late']
        if k is None:
            return
        self.gap = [obs[1-k,t]['ar_ms'] - obs[k,t]['ar_ms'] for t in range(6)]
        for s in fields:
            key = s + '_ms'
            if not all(valid(r.get(key)) for r in rows):
                if s not in self.snapshot:
                    self.absent.add(s)
                continue
            self.absent.discard(s)
            diff = [obs[k,t][key] - obs[1-k,t][key] for t in range(6)]
            if s in self.snapshot and self.snapshot[s]['delta_ms'] != diff:
                raise ValueError('changed readings for immutable event')
            sign = vote(diff)
            self.snapshot[s] = dict(delta_ms=diff, vote=sign)
            if sign is not None:
                self.cases = [h for h in self.cases if (s in h) == sign]

    def verdict(self):
        if self.first is None:
            return None, 'unknown', self.base
        if self.base['late'] is None:
            reason = self.base['reason']
            if reason in ('quiet','shared_wait'):
                both = index(self.first, self.segment)
                ref = min(pair(self.reference, 'ar_ms'))
                def same(t):
                    a,b = (both[r,t]['ar_ms'] for r in (0,1))
                    return abs(a-b)<25 and (max(a,b)<20 and min(a,b)-ref<18
                        if reason=='quiet' else min(a,b)-ref>=18)
                if sum(map(same,range(6))) >= 5:
                    return reason, 'verified', self.base
                reason = 'unstable'
            return reason, 'unknown', dict(stages=[], late=None, waiter=None)
        if vote(self.gap) is not True:
            return 'unstable','unknown',dict(stages=[],late=None,waiter=None)
        if any(min(x['delta_ms']) < -10 and max(x['delta_ms'])>=25 for x in self.snapshot.values()):
            return 'mixed_direction','rank',self.base
        if not self.cases:
            return 'conflict', 'rank', self.base
        yes = [s for s in STAGES if s in self.snapshot and self.snapshot[s]['vote']]
        def explains(t, g):
            delta = [self.snapshot[s]['delta_ms'][t] for s in yes]
            return g>=25 and min(delta)>=25 and abs(sum(delta)-g)<=max(10., .15*g)
        if yes and sum(explains(t,g) for t,g in enumerate(self.gap))>=5:
            answer = dict(self.base, stages=yes+self.base['stages'], reason='aligned')
            if all(s in self.snapshot and self.snapshot[s]['vote'] is not None for s in STAGES):
                return 'supported','verified',answer
            return None,'partial',answer
        if all(s in self.snapshot for s in STAGES):
            return 'conflict','rank',self.base
        return None,'rank',self.base

    def later(self, rows):
        index(rows, self.segment+1)
        if any(min(r['captured'] for r in rows if r['rank']==k) <
               max(r['captured'] for r in self.first if r['rank']==k) for k in (0,1)):
            raise ValueError('non-monotone sample')
        if any(r.get('sampled') != 1 for r in rows):
            raise ValueError('incomplete sampler')
        d = check(self.first, self.reference, samples=rows)
        if d['reason'] != 'supported':
            return None
        stages = [s for s in STAGES if s in d['stages']]
        return dict(segment=self.segment+1, stages=d['stages'], late=d['late'],
                    compatible=stages in self.cases, confirms_original=False)
