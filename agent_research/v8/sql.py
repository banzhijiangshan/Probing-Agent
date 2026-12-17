"""Read a bounded signed-off window from the public @table contract."""
from time import monotonic, time
from agent.verifier.completeness import complete, Incomplete
from ..v5.evidence import STAGES,index,valid
from ..v6.evidence import ScopedEvent
from ..v2.verify import pair

class Contaminated(Incomplete):
    pass

class Resident:
    """One instance per investigation, with membership checked by the job owner."""
    def __init__(self,client,scope,segment,*,age=60.):
        if type(segment)!=int or segment<1 or not scope or not valid(age):
            raise ValueError('invalid event')
        self.client,self.scope,self.segment,self.age=client,scope,segment,age
        self.start=monotonic()
        self.requests=0

    def elapsed(self):
        return 1000*(monotonic()-self.start)

    def read(self,kind):
        if kind not in ('fused','summary'):raise ValueError(kind)
        columns='rank,segment,tick,captured,ar_ms,observer_ms,job_scope'
        if kind=='fused':
            columns+=',fetch_ms,compute_ms,dispatch_ms'
        sql=f'SELECT {columns} FROM python.investigate_steps WHERE segment={self.segment}'
        self.requests+=1
        reply=self.client.call('cluster_query',sql=sql,cluster=True,limit=13)
        complete(reply)
        if reply['meta']['nodes_queried']!=2 or reply['meta']['partial'] is not False:
            raise Incomplete('membership')
        rows=reply['dataframe']['rows']
        index(rows,self.segment)
        now=time()
        for r in rows:
            if (r['job_scope']!=self.scope or r['_rank']!=r['rank']
                    or not -1<=now-r['captured']<=self.age or not valid(r['observer_ms'])):
                raise Incomplete('stale window or bad receipt')
            if r['observer_ms']>0:
                raise Contaminated('observer exposure')
        return rows

def investigate(engine,source,reference,*,plan,store=None,step_ms,timer_ms,
                deadline_ms,max_loss,followup_weight=0.,**unused):
    """Current event only. A failed SQL projection never justifies a stage guess."""
    if source.scope!=engine.scope or (store and store.scope!=engine.scope) or followup_weight:
        raise ValueError('use a matching job scope and current-only policy')
    if not all(valid(v) and v>0 for v in [step_ms,timer_ms,deadline_ms,max_loss]):
        raise ValueError('bad limits')
    seg=source.segment
    event=ScopedEvent(seg,reference)
    log=[]
    spent=0.
    pin=dict(used=False)
    fields=()
    scale=100/(16*step_ms)
    mode=plan['mode']
    primary=plan['forecast']
    fallback=store is not None and mode!='single'
    order=['retain','fused'] if primary=='retain' else ['fused','retain']
    if not fallback:order=['fused']
    if primary in ('summary',None):order=[]
    def read(kind):
        start=source.elapsed()
        try:
            rows=source.read(kind)
        except TimeoutError:
            log.append(dict(action=kind,status='timeout'))
            return None
        engine.times[kind].append(source.elapsed()-start)
        log.append(dict(action=kind,status='ok'))
        return rows

    def close(reason,level='unknown',answer=None):
        dt=source.elapsed()
        if dt>=deadline_ms:
            reason,level,answer='deadline','unknown',None
        engine.observe(log)
        return dict(segment=seg,reason=reason,level=level,answer=answer or dict(stages=[],late=None,waiter=None),
                    snapshot=event.snapshot,wait_gap_ms=event.gap,missing=sorted(event.absent),
                    candidates=event.cases if event.base['late'] is not None else [],
                    retention=pin,events=log,spent_pct=spent,elapsed_ms=dt,over_time=dt>=deadline_ms,
                    followup=None,requests=source.requests)
    try:
        index(reference,reference[0]['segment'])
        if reference[0]['segment']>=seg or max(pair(reference,'ar_ms'))>=20:
            return close('bad_reference')
        reason='source_failure'
        for a in order+['summary']:
            if source.elapsed()>=deadline_ms:return close('deadline')
            if a!='summary' and source.elapsed()>=timer_ms:
                reason='expired'
                continue
            cost=scale*(engine.price(a)+(engine.price('summary') if a=='retain' else 0))
            if spent+cost>max_loss:
                reason='loss_limit'
                continue
            spent+=cost
            if a=='retain':
                start=source.elapsed()
                status,n=store.pin(seg,source.elapsed,min(timer_ms,deadline_ms))
                dt=source.elapsed()-start
                (engine.pin_times if mode=='early' else engine.deferred).append(dt)
                log.append(dict(action=a,status=status))
                pin.update(status=status,bytes=n)
                if status!='ok':continue
                if source.elapsed()>=deadline_ms:return close('deadline')
                anchor=read('summary')
                if anchor is None:return close('missing_receipt')
                data=store.recover(seg,anchor)
                pin.update(used=True,anchor='ok')
                fields=STAGES
            else:
                data=read(a)
                if data is None:continue
                if a=='fused':
                    if source.elapsed()<timer_ms:
                        fields=STAGES
                    else:
                        log[-1]['status']='expired'
                        reason='expired'
            # A complete view already includes the summary. Never fetch it twice.
            event.add(data,fields)
            stop,level,answer=event.verdict()
            if stop:return close(stop,level,answer)
            return close('source_missing' if event.absent else reason,level,answer)
        return close(reason)
    except Contaminated:
        return close('observer_exposure')
    except (ValueError,IndexError,TypeError,KeyError,OverflowError,RuntimeError,OSError):
        return close('invalid_evidence')
    finally:
        if store is not None:store.release()
