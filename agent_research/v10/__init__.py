"""Opt-in, job-local decision policy over the two read-only evidence routes."""
from statistics import median
from ..v92.robust import Investigator as Previous, Resident, investigate as execute
from ..v5.evidence import STAGES, CASES, discriminate

def availability(pred, history, policy):
    """Marginalize *next delivery* over possible modes. An untried route has no label."""
    old=(pred['live'],pred['slot'])
    if policy=='filter' or len(history)<2 or not history[-1]:
        return old
    seen=history[-1]
    if len(seen)==2 and len(set(seen.values()))==1:
        return old
    scores=pred['mechanism_scores']
    if policy=='hard':
        best=max(scores,key=scores.get)
        scores={k:float(k==best) for k in scores}
    sign=sum((1-2*k)*(2*v-1) for k,v in seen.items())/len(seen)
    rates=[]
    for i in (0,1):
        # Independent-loss expert: six pseudo-observations, four successful.
        random_rate=(4+sum(x.get(i,0) for x in history))/(6+sum(i in x for x in history))
        stay=.5+.4*sign*(1-2*i)
        mixed=(scores['persistent']*stay+scores['reversal']*(1-stay)+scores['random']*random_rate)
        rates.append(.25*old[i]+.75*mixed)
    return tuple(rates)

def estimate(engine,plan,limits,retention,detail):
    """Score first action and affordable fallback using the same evidence contract."""
    p=plan['prediction']
    scale=100/(16*limits['step_ms'])
    budget,end=limits['max_loss'],limits['deadline_ms']
    ttl=min(limits['timer_ms'],end)
    live,slot=availability(p,engine.history,engine.routing)
    # Bound correlated failure by the two marginals, never assume independence.
    down=max(0.,1-live-slot,min(p['joint_down'],1-live,1-slot))
    direct=engine.times['fused']
    anchor=engine.times['summary']
    pins=engine.pin_times
    duration=[median(direct),median(pins)+median(anchor)]
    timely=[sum(t<ttl for t in direct)/len(direct),
            sum(t<ttl and t+q<end for t in pins for q in anchor)/(len(pins)*len(anchor))]
    cost=[scale*engine.price('fused'),scale*(engine.price('retain')+engine.price('summary'))]
    routes=('fused','retain')
    menu={}
    for i,key in enumerate(routes):
        reason=('contract' if not detail or i and not retention else
                'budget' if cost[i]>budget else 'time' if not timely[i] else None)
        menu[key]=dict(blocked=reason,cost=cost[i],delivery=(live,slot)[i],timely=timely[i])
    feasible=[i for i,k in enumerate(routes) if not menu[k]['blocked']]
    for i in feasible:
        alt=1-i
        m=menu[routes[i]]
        fallback=(alt in feasible and sum(cost)<=budget and sum(duration)<end
                  and duration[i]+(median(pins) if alt else median(direct))<ttl)
        first=m['delivery']
        # A late response cannot reopen the original capture window.
        rescued=max(0.,1-first-down)*timely[alt] if fallback else 0.
        hit=timely[i]*(first+rescued)
        extra=(1-first) if fallback else 0.
        value=hit-.08*(cost[i]+extra*cost[alt])-.0005*(duration[i]+extra*duration[alt])
        m.update(value=value,expected_pairs=len(CASES)*(len(CASES)-1)/2*hit,
                 rescue=rescued,fallback=fallback)
    if not feasible:
        return ('summary' if scale*engine.price('summary')<=budget else None),'single',menu
    pick=max(feasible,key=lambda i:menu[routes[i]]['value'])
    if engine.routing in routes and routes.index(engine.routing) in feasible:
        pick=routes.index(engine.routing)
    if pick:
        mode='early'
    elif 1 not in feasible or sum(cost)>budget:
        mode='single'
    else:
        # Allow a safe point for deferred publication only with sufficient slack.
        pending=2*limits['step_ms']
        late_ok=(duration[0]+pending+median(pins)<ttl and sum(duration)+pending<end)
        wait=live*median(engine.work['poll'])+(1-live)*median(engine.work['late'])
        mode='late' if late_ok and wait<plan['early_ms'] else 'early'
    return routes[pick],mode,menu

class Investigator(Previous):
    def __init__(self,*args,routing='soft',**kwargs):
        super().__init__(*args,**kwargs)
        if routing not in ('soft','hard','filter','fused','retain'):
            raise ValueError('unknown decision policy')
        self.routing=routing

    def plan(self,*,retention=True,detail=True,**limits):
        if limits.get('followup_weight',0.) or 'selector' in limits:
            raise ValueError('use the current-window contract')
        p=super().plan(**limits)
        first,mode,routes=estimate(self,p,limits,retention,detail)
        self.eager=mode=='early'
        self.committed=(self.revision,first,mode,retention,detail,limits.copy())
        return dict(p,previous=p['forecast'],forecast=first,mode=mode,eager=self.eager,
                    pending_ms=limits['step_ms'] if mode=='late' else 0.,current_only=True,
                    routes=routes,detail=detail,retention_allowed=retention,
                    routing=self.routing,limits=limits.copy())

def explain(d,plan):
    """Separate temporary unavailability, resource limits and contract ambiguity."""
    status=d.get('conflict',{}).get('status')
    observed=d['snapshot']
    missing=[s for s in STAGES if s not in observed or observed[s]['vote'] is None]
    cases=[] if d["level"]=="verified" else d["candidates"]
    pairs=len(cases)*(len(cases)-1)//2
    blocked={m['blocked'] for m in plan['routes'].values()}
    if d['level']=='verified':
        stop='sufficient'
    elif d['over_time'] or status in ('expired','deadline'):
        stop='time'
    elif d['reason'] in ('bad_reference','invalid_evidence','observer_exposure','missing_receipt'):
        stop='invalid'
    elif status=='budget':
        stop='budget'
    elif status:
        stop='conflicting'
    elif not plan['detail'] and pairs:
        stop='indistinguishable'
    elif d['reason']=='loss_limit' or (None not in blocked and 'budget' in blocked):
        stop='budget'
    elif d['reason']=='expired' or (None not in blocked and 'time' in blocked):
        stop='time'
    else:
        stop='insufficient'
    return dict(stop=stop,required_fields=missing,pairs=pairs,
                potential_pairs=discriminate(cases,missing) if plan['detail'] else 0,
                left_pct=max(0.,plan['limits']['max_loss']-d['spent_pct']))

def investigate(engine,source,reference,*,plan,store=None,ready=None,**limits):
    key=(plan['revision'],plan['forecast'],plan['mode'],plan['retention_allowed'],plan['detail'],limits)
    if (key!=getattr(engine,'committed',None) or plan['limits']!=limits
            or plan['routing']!=engine.routing):
        raise ValueError('changed limits or policy')
    if plan['forecast']=='retain' and store is None:
        raise ValueError('retention not provided, plan with retention=False')
    d=execute(engine,source,reference,plan=plan,store=store,
              ready=ready if plan['detail'] else None,**limits)
    d['resolution']=explain(d,plan)
    return d
