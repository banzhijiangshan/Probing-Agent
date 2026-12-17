"""One finite investigation per alert. The job owns the online calibration state."""
from statistics import median
from .policy import Policy, DIRECT, exposure
from .evidence import ScopedEvent
from ..v5.evidence import index, pair, valid, FIELDS, STAGES
from ..v5.planner import stopping_reason


class Investigator(Policy):
    def run(self,reference,source,*,segment,step_ms,store=None,actions=(*DIRECT,'sample'),
            arm_ms=200.,timer_ms=180.,deadline_ms=2300.,max_loss=2.5,followup_weight=.25):
        allowed = set(actions)
        if (type(segment)!=int or segment<1 or source.scope!=self.scope
                or store is not None and store.scope!=self.scope
                or not allowed<=set(DIRECT)|{'sample'}
                or not all(map(valid,(step_ms,max_loss,timer_ms,arm_ms,deadline_ms,followup_weight)))
                or step_ms<=0 or followup_weight>1):
            raise ValueError('invalid source or limits')
        left = allowed.intersection(getattr(source,'actions',allowed))
        if (store is not None and 'retain' in allowed and {'summary','fused'}<=left
                and self.policy!='no_retention'):
            left.add('retain')
        else:
            left.discard('retain')
        if self.policy=='no_sampling' or not followup_weight:
            left.discard('sample')
        e = ScopedEvent(segment,reference)
        clock = source.elapsed
        scale = 100/(16*step_ms)
        live_step,spent = step_ms,0.
        calls,trace,seen = [],[],{}
        retention = dict(used=False,bytes=0)
        reserved = False
        future,future_status = None,'not_requested'
        original = None

        def call(a):
            t = clock()
            try:
                status, rows = source(a)
            except TimeoutError:
                status, rows = 'timeout',[]
            except (OSError,RuntimeError,AssertionError,KeyError,ValueError):
                status, rows = 'error',[]
            end = clock()
            if end>=deadline_ms and a not in ('arm','cancel'):
                status,rows = 'deadline',[]
            calls.append(dict(action=a,status=status,start=t,end=end))
            return status,rows

        def finish(reason,level='unknown',answer=None):
            nonlocal reserved
            if reserved:
                reserved = False
                call('cancel')
            if seen:
                self.delivery.append(seen)
            if (e.snapshot or e.absent) and reason!='invalid_evidence':
                self.masks.append((set(e.snapshot),e.absent.copy()))
            empty = dict(stages=[],late=None,waiter=None)
            duration = clock()
            if duration>=deadline_ms and level!='unknown':
                reason,level,answer,future_result = 'deadline','unknown',empty,None
            else:
                future_result = future
            return dict(segment=segment,scope=self.scope,answer=answer or empty,reason=reason,level=level,
                followup=future_result,followup_status=future_status,retention=retention,
                wait_gap_ms=e.gap,snapshot=e.snapshot,missing=sorted(e.absent),
                candidates=e.cases if e.base['late'] is not None else [],
                needed=[s for s in STAGES if s not in e.snapshot or e.snapshot[s]['vote'] is None]
                       if level in ('rank','partial') else [],
                trace=trace,events=calls,spent_pct=spent,elapsed_ms=duration,over_time=duration>=deadline_ms)

        try:
            index(reference,reference[0]['segment'])
            if reference[0]['segment']>=segment or max(pair(reference,'ar_ms'))>=20:
                return finish('bad_reference')
            guard = exposure(source,segment)
            if guard!='clear':
                return finish(guard)
            while True:
                stop,level,answer = e.verdict()
                if stop:
                    return finish(stop,level,answer)
                now = clock()
                if now>=deadline_ms:
                    return finish('deadline')
                pick,menu,paths = self.propose(e,left,seen,now,timer_ms,deadline_ms,max_loss-spent,scale)
                row = dict(candidates=e.cases,at_ms=now,menu=menu,choice=pick,frontier=paths,
                           remaining_pct=max_loss-spent)
                trace.append(row)
                if not pick and not original:
                    original = stopping_reason(e,menu,calls,now,timer_ms)
                now = clock()
                if now>=deadline_ms:
                    return finish('deadline')
                if e.base['late'] is not None and 'sample' in left:
                    # Value only a separate future finding. Never sell it as a current pair split.
                    cap = min(arm_ms,4*live_step)
                    deposit = self.price('reserve')*scale
                    full = max(deposit,self.price('sample')*scale)
                    extra = full - (deposit if reserved else 0)
                    end = max(now,10*live_step)+median(self.times['fused'])
                    p = (3*self.prior+sum(self.samples))/(3+len(self.samples))
                    safe = (4+sum(self.activation))/(4+len(self.activation))
                    value = followup_weight*p*safe-.035*extra-.00012*(end-now)
                    feasible = (end<deadline_ms and extra+spent<=max_loss and
                                (reserved or now+self.arm<cap))
                    if pick:
                        m = menu[pick]
                        risk = 1-m['delivery']*m['availability']*m['timely']
                        value = risk*value-.035*deposit
                        feasible &= (not reserved and pick!='retain' and
                                     cap<=now+self.arm+m['delay_ms']<min(timer_ms,deadline_ms)
                                     and spent+full+m['cost']<=max_loss)
                    row['sample'] = dict(value=value,feasible=feasible,p_clear=safe,p_recur=p,
                                         extra_pct=extra,finish_ms=end,arm_by=cap)
                    if feasible and value>0:
                        if not reserved:
                            row['choice'] = 'arm'
                            spent += deposit
                            reserved = True
                            status,_ = call('arm')
                            if status!='ok' or clock()>=cap:
                                reserved = False
                                call('cancel')
                                future_status = 'admission_failed'
                                left.remove('sample')
                            continue
                        row['choice'] = 'collect'
                        spent += extra
                        status,data = call('collect')
                        future_status = status
                        if status=='ok':
                            reserved = False
                            future_status = exposure(source,segment+1)
                            self.activation.append(future_status=='clear')
                            if future_status=='clear':
                                try:
                                    future = e.later(data)
                                    future_status = 'observed' if future else 'unmatched'
                                except (ValueError,KeyError,IndexError,TypeError,OverflowError):
                                    future_status = 'invalid'
                        if future_status not in ('observer_exposure','exposure_unknown'):
                            self.samples.append(future is not None)
                if not pick:
                    return finish(original,level,answer)
                left.remove(pick)
                if clock()>=deadline_ms:
                    return finish('deadline')
                if pick!='summary' and clock()>=timer_ms:
                    row.update(choice=None,blocked='expired')
                    continue
                spent += menu[pick]['cost']
                start = clock()
                if pick=='retain':
                    state,n = store.pin(segment,clock,min(timer_ms,deadline_ms))
                    end = clock()
                    self.pin_times.append(end-start)
                    retention.update(status=state,bytes=n,pinned_ms=end)
                    calls.append(dict(action='retain',status=state,start=start,end=end))
                    if state!='ok':
                        self.pins.append(False)
                        continue
                    status,anchor = call('summary')
                    left.discard('summary')
                    if status=='deadline':
                        return finish('deadline')
                    if status not in ('ok','timeout','unavailable'):
                        return finish('invalid_evidence')
                    try:
                        data = store.recover(segment,anchor if status=='ok' else None)
                    except (KeyError,ValueError,TypeError,IndexError) as exc:
                        retention['failure'] = str(exc)[:90]
                        self.pins.append(False)
                        return finish('invalid_evidence')
                    finally:
                        retention['roundtrip_ulp'] = store.transport_delta
                    retention.update(used=True,digest=store.digest,anchor=status,restored_ms=clock())
                    store.release()
                    self.pins.append(True)
                    fields = STAGES
                else:
                    status,data = call(pick)
                    if status=='deadline':
                        return finish('deadline')
                    usable = status in ('ok','partial') and bool(data)
                    if status!='expired':
                        seen[pick] = bool(usable)
                        self.transport[pick].append(bool(usable))
                    if not usable:
                        continue
                    self.times[pick].append(clock()-start)
                    fields = FIELDS[pick] if clock()<timer_ms else ()
                    if FIELDS[pick] and not fields:
                        calls[-1]['status'] = 'expired'
                e.add(data,fields)
                if all(valid(r.get('wall_ms')) and r['wall_ms']>0 for r in data):
                    live_step = median(max(r['wall_ms'] for r in data if r['tick']==t) for t in range(6))
        except (ValueError,IndexError,KeyError,TypeError,OverflowError):
            return finish('invalid_evidence')
        finally:
            if store is not None:
                store.release()
            if reserved:
                call('cancel')
