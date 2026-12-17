"""Source-aware decision model. Only previously attempted observations update it."""
from collections import deque
from statistics import median
from ..v5.planner import Planner, frontier
from ..v5.evidence import FIELDS, STAGES, valid, discriminate

DIRECT = (*FIELDS,'retain')
ORDERS = ('adaptive','fused_first','phases_first','cheapest','information','independent',
          'no_retention','no_sampling')


def exposure(source, segment):
    """Observer activity can invalidate causal attribution even on correctly aligned data."""
    try:
        d = source.exposure(segment)
        if set(d)!={(k,t) for k in (0,1) for t in range(6)} or not all(map(valid,d.values())):
            return 'exposure_unknown'
        return 'observer_exposure' if any(d.values()) else 'clear'
    except (AttributeError,KeyError,OSError,ValueError,TypeError,RuntimeError):
        return 'exposure_unknown'


class Policy(Planner):
    def __init__(self,profile,*,scope,policy='adaptive'):
        super().__init__(profile)
        if not scope or policy not in ORDERS:
            raise ValueError('scope or policy')
        self.scope,self.policy = scope,policy
        self.prices['retain'] = profile['loss'].get('retain',self.price('reserve'))
        if not valid(self.prices['retain']):
            raise ValueError('invalid pin cost')
        self.paired['retain'] = deque(maxlen=24)
        self.pins = deque(maxlen=24)
        self.activation = deque(maxlen=16)
        self.pin_times = deque([max(.5,self.arm)]*4,maxlen=16)
        self.delivery = deque(maxlen=24)

    def conditional(self, a, seen):
        # Use only co-observed attempts. Back off to the marginal with four pseudo-trials.
        hist = self.transport[a]
        marginal = (9+sum(hist))/(10+len(hist))
        if self.policy=='independent' or not seen:
            return marginal
        matched = [r[a] for r in self.delivery if a in r and all(r.get(k)==v for k,v in seen.items())]
        return (sum(matched)+4*marginal)/(len(matched)+4+sum(not v for v in seen.values()))

    def propose(self, event, left, seen, now, ttl, end, budget, scale):
        menu = self.menu(event,left,now,ttl,end,budget,scale)
        for a,m in menu.items():
            hist = self.transport[a]
            ratio = self.conditional(a,seen)/((9+sum(hist))/(10+len(hist)))
            m['delivery'] = self.conditional(a,seen)
            m['effective_pairs'] *= ratio
            penalty = .035*m['cost']+.00012*m['delay_ms']
            m['value'] = (m['value']+penalty)*ratio-penalty
            if a!='summary' and now+m['delay_ms']>=ttl:
                m['blocked'] = m['blocked'] or 'expired'
        if 'retain' in left:
            dt = median(self.pin_times)
            p = (8+sum(self.pins))/(10+len(self.pins))
            timely = sum(now+t<ttl for t in self.pin_times)/len(self.pin_times)
            # Pin + validate with an independent live summary. No new sensor fields.
            base = self.menu(event,{'fused'},now+dt,end,end,budget,scale).get('fused')
            if base:
                cost = (self.price('retain')+self.price('summary'))*scale
                transfer = base['delay_ms'] = dt+median(self.times['summary'])
                blind = set(STAGES)-set(event.snapshot)<=event.absent
                blocked = ('source_missing' if blind else 'expired' if now+dt>=ttl else
                           'deadline' if now+transfer>=end else 'loss_limit' if cost>budget else None)
                hist = self.transport['fused']
                scale_p = p*timely/((9+sum(hist))/(10+len(hist)))
                pairs = base['effective_pairs']*scale_p
                n = len(event.cases)
                gain = pairs/max(1,n*(n-1)//2)+p*timely*(.12*base['availability']+int(not event.first))
                dist = discriminate(event.cases,set(STAGES)-event.absent-set(event.snapshot))
                menu['retain'] = dict(base, cost=cost, pairs=dist, effective_pairs=pairs, timely=timely,
                                      delivery=p, blocked=blocked, value=gain-.035*cost-.00012*transfer)
        feasible = [a for a,m in menu.items() if not m['blocked']]
        if self.policy in ('fused_first','phases_first'):
            seq = ('fused','phases','submit') if self.policy=='fused_first' else ('phases','submit','fused')
            pick = next((a for a in (*seq,'retain','summary') if a in feasible),None)
        elif self.policy=='cheapest':
            pick = min(feasible,key=lambda a:menu[a]['cost'],default=None)
        elif self.policy=='information':
            pick = max(feasible,key=lambda a:menu[a]['pairs']/max(.001,menu[a]['cost']),default=None)
        else:
            pick = max((a for a in feasible if menu[a]['value']>0),
                       key=lambda a:menu[a]['value'],default=None)
        paths = frontier(event,{a:m for a,m in menu.items() if a in FIELDS},
                         budget,min(ttl,end)-now)
        pin = menu.get('retain')
        if pin and pin['pairs']:
            if not pin['blocked']:
                paths['within_limits'] = max(paths['within_limits'],pin['pairs'])
            if pin['pairs']>paths['distinguishable'] or (pin['pairs']==paths['distinguishable']
                    and pin['cost']<sum(menu[a]['cost'] for a in paths['cheapest'])):
                paths.update(distinguishable=pin['pairs'],cheapest=['retain'],
                             shortfall_pct=max(0.,pin['cost']-budget))
        return pick, menu, paths
