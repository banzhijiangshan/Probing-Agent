"""Per-job online calibration, with one joint mask for all timer projections."""
from collections import deque
from itertools import product, combinations
from statistics import median
from .evidence import STAGES, FIELDS, discriminate, valid


class Planner:
    def __init__(self, profile):
        loss, latency = profile['loss'], profile['durations']
        self.prior = profile['sample_prior']
        self.arm = median(latency['arm'])
        self.prices = {a:loss.get(a, loss['reserve'] if a=='summary' else loss['inspect'])
                       for a in FIELDS}
        self.prices.update(sample=max(loss['audit'],loss['reserve']), reserve=loss['reserve'])
        self.times = {a:deque(latency.get(a, latency['timers']),maxlen=24) for a in FIELDS}
        if (not all(valid(x) for x in (*self.prices.values(),self.prior,self.arm)) or self.prior>1
                or any(not q or not all(map(valid,q)) for q in self.times.values())):
            raise ValueError('invalid profile')
        self.masks = deque(maxlen=24)
        self.samples = deque(maxlen=16)
        self.transport = {a:deque(maxlen=16) for a in FIELDS}
        self.paired = {a:deque(maxlen=24) for a in self.prices}

    def calibrate(self, action, baseline_ms, measured_ms):
        """Only use matched training intervals that isolate this action."""
        if action not in self.prices or not all(valid(x) and x>0 for x in (baseline_ms,measured_ms)):
            raise ValueError('invalid paired timing')
        self.paired[action].append(measured_ms-baseline_ms)

    def price(self, a):
        history = self.paired[a]
        # Keep the initial cost as a floor; do not use a negative training cost.
        return max(self.prices[a], sorted(history)[3*len(history)//4]) if len(history)>=4 else self.prices[a]

    def distribution(self, event):
        # Fit availability jointly. Marginalize unobserved fields in each past window.
        prior = {frozenset(s for s,b in zip(STAGES,bits) if b):
                 3*.85**sum(bits)*.15**(3-sum(bits)) for bits in product((0,1),repeat=3)}
        likelihood = prior
        for _ in range(4):
            new = prior.copy()
            for seen,missing in self.masks:
                group = [h for h in prior if seen<=h and not missing.intersection(h)]
                denom = sum(likelihood[h] for h in group)
                for h in group:
                    new[h] += likelihood[h]/denom
            likelihood = new
        usable = {h:v for h,v in likelihood.items() if set(event.snapshot)<=h
                  and not event.absent.intersection(h)}
        return {h:v/sum(usable.values()) for h,v in usable.items()}

    def menu(self, event, available, now, ttl, deadline, left, scale):
        distribution = self.distribution(event)
        need = set(STAGES)-set(event.snapshot)
        pairs = len(event.cases)*(len(event.cases)-1)//2
        menu = {}
        for a in FIELDS:
            fields = set(FIELDS[a]) & need
            if a not in available or (event.first and not fields):
                continue
            history = self.transport[a]
            p = (9+sum(history))/(10+len(history))
            durations = self.times[a]
            timely = sum(now+t < min(ttl,deadline) for t in durations)/len(durations)
            cost = self.price(a)*scale
            delay = median(durations)
            separated = sum(w*discriminate(event.cases, fields & h) for h,w in distribution.items())
            effective = p*timely*separated
            # With only one candidate, still purchase its missing positive evidence.
            discovery = sum(w for h,w in distribution.items() if h & fields)
            gain = effective/max(1,pairs) + .12*p*timely*discovery
            if event.first is None:
                gain += p*sum(now+t<deadline for t in durations)/len(durations)
            blocked = None
            if event.first and fields<=event.absent:
                blocked = 'source_missing'
            elif now+delay>=deadline:
                blocked = 'deadline'
            elif fields and not timely and (event.first or 'summary' in available):
                blocked = 'expired'
            elif cost>left:
                blocked = 'loss_limit'
            menu[a] = dict(pairs=discriminate(event.cases,fields), effective_pairs=effective,
                           availability=discovery, timely=timely, delay_ms=delay, cost=cost,
                           value=gain-.035*cost-.00012*delay, blocked=blocked)
        return menu


def frontier(event, menu, left, time_left):
    """Optimistic separability under the public contract, never an oracle on hidden data."""
    cases = event.cases
    remaining = set(STAGES)-set(event.snapshot)-event.absent
    tools = [a for a in menu if remaining.intersection(FIELDS[a])]
    best, cheapest, feasible = 0, None, 0
    for n in range(1,len(tools)+1):
        for subset in combinations(tools,n):
            fields = remaining.intersection(set().union(*(FIELDS[a] for a in subset)))
            count = discriminate(cases,fields)
            cost = sum(menu[a]['cost'] for a in subset)
            duration = sum(menu[a]['delay_ms'] for a in subset)
            if count>best or (count==best and count and cost<cheapest[0]):
                best, cheapest = count, (cost,list(subset))
            if cost<=left and duration<time_left:
                feasible = max(feasible,count)
    return dict(pairs=len(cases)*(len(cases)-1)//2, distinguishable=best, within_limits=feasible,
                cheapest=cheapest[1] if cheapest else [],
                shortfall_pct=max(0.,cheapest[0]-left) if cheapest else None)


def stopping_reason(event, menu, calls, now, ttl):
    if event.absent and not set(STAGES)-event.absent-set(event.snapshot):
        return 'source_missing'
    if event.first and now>=ttl:
        return 'expired'
    reasons = {m['blocked'] for m in menu.values()}
    for reason in (None,'loss_limit','deadline','expired','source_missing'):
        if reason in reasons:
            return reason or 'low_gain'
    if event.absent:
        return 'source_missing'
    if any(e['action'] in FIELDS and e['status'] not in ('ok','partial') for e in calls):
        return 'source_failure'
    return 'no_discriminator'
