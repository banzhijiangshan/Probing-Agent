"""V10.1. Only a successful early pin requires a live receipt."""
from statistics import median
from . import Investigator as Base,Resident,investigate as first,execute,explain

class Investigator(Base):
    pending=None

    def plan(self,**options):
        p=super().plan(**options)
        cfg=p['limits']
        scale=100/(16*cfg['step_ms'])
        pin=scale*self.price('retain')
        slot,live=(p['routes'][key] for key in ('retain','fused'))
        if slot['blocked'] or live['blocked'] or pin+live['cost']>cfg['max_loss']:
            return p
        # On a lost pin, the fallback only waits for pin rejection, never for a receipt.
        ttl=min(cfg['timer_ms'],cfg['deadline_ms'])
        timely=sum(t+z<ttl for t in self.pin_times for z in self.times['fused'])
        timely/=len(self.pin_times)*len(self.times['fused'])
        q,r=slot['delivery'],live['delivery']
        down=max(0.,1-q-r,min(p['prediction']['joint_down'],1-q,1-r))
        rescued=max(0.,1-q-down)*timely
        hit=q*slot['timely']+rescued
        expected=pin+q*scale*self.price('summary')+(1-q)*live['cost']
        delay=median(self.pin_times)+q*median(self.times['summary'])+(1-q)*median(self.times['fused'])
        slot.update(rescue=rescued,expected_pairs=21*hit,value=hit-.08*expected-.0005*delay,
                    fallback=bool(timely),failed_pin_path=pin+live['cost'])
        if self.routing in ('fused','retain'):return p
        if slot['value']>live['value']:
            p.update(forecast='retain',mode='early',eager=True,pending_ms=0.)
            self.eager=True
            self.committed=(self.revision,'retain','early',True,True,cfg.copy())
        return p

    def observe(self,events):
        if self.pending is not None:
            events=[self.pending,*events]
        super().observe(events)

class PinUnavailable(Exception):
    """An explicit negative receipt, before any SQL request or feedback commit."""

class Reservation:
    def __init__(self,store):
        self.scope,self.recover,self.release=store.scope,store.recover,store.release
        self.reserve=store.pin

    def pin(self,segment,clock,by):
        start=clock()
        status,size=self.reserve(segment,clock,by)
        if status=='unavailable':
            raise PinUnavailable(clock()-start,size)
        return status,size

def investigate(engine,source,reference,*,plan,store=None,ready=None,**limits):
    early=plan['forecast']=='retain' and store is not None
    try:
        return first(engine,source,reference,plan=plan,store=Reservation(store) if early else store,
                     ready=ready,**limits)
    except PinUnavailable as miss:
        duration,size=miss.args
    # The first executor checked scope, reference, lease, plan and credit. Its
    # finally block already released the store. Keep the original wall clock.
    spent=engine.price('retain')*100/(16*limits['step_ms'])
    engine.pin_times.append(duration)
    event=dict(action='retain',status='unavailable')
    engine.pending=event
    try:
        retry=dict(plan,forecast='fused',mode='single')
        d=execute(engine,source,reference,plan=retry,store=None,ready=ready,
                  **dict(limits,max_loss=limits['max_loss']-spent))
    finally:
        engine.pending=None
    d['events'].insert(0,event)
    d['retention']=dict(used=False,status='unavailable',bytes=size)
    d['spent_pct']+=spent
    d['resolution']=explain(d,plan)
    return d
