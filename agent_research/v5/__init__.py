"""Opt-in investigator for two-rank synchronous training. No benchmark imports."""
from statistics import median
from .planner import Planner, frontier, stopping_reason
from .evidence import Event, FIELDS, STAGES, discriminate, valid, index, pair


class Investigator(Planner):
    def run(self, reference, source, *, segment, step_ms, actions=(*FIELDS,'sample'),
            arm_ms=200., timer_ms=180., deadline_ms=2300., max_loss=2.5, followup_weight=.25):
        if (type(segment) is not int or segment<1 or not set(actions)<=set(FIELDS)|{'sample'}
                or not all(map(valid,(arm_ms,timer_ms,deadline_ms,max_loss,step_ms,followup_weight)))
                or step_ms<=0 or followup_weight>1):
            raise ValueError('invalid task or limits')
        event = Event(segment, reference)
        trace, calls = [], []
        left = set(actions).intersection(getattr(source,'actions',actions))
        live_step = step_ms
        spent = 0.
        reserved = False
        followup = None
        original_stop = None
        scale = 100/(16*step_ms)
        elapsed = source.elapsed

        def issue(a):
            t = elapsed()
            try:
                status, rows = source(a)
            except TimeoutError:
                status, rows = 'timeout', []
            except (OSError,RuntimeError,ValueError,KeyError,AssertionError):
                status, rows = 'error', []
            end = elapsed()
            if a not in ('arm','cancel') and end>=deadline_ms:
                status, rows = 'deadline', []
            calls.append(dict(action=a, status=status, start=t, end=end))
            return status, rows, end

        def finish(reason, level=None, answer=None):
            nonlocal reserved
            if reserved:
                issue('cancel')
                reserved = False
            if reason!='invalid_evidence' and (event.snapshot or event.absent):
                self.masks.append((set(event.snapshot),event.absent.copy()))
            return dict(segment=segment, level=level or 'unknown', reason=reason,
                        answer=answer or dict(late=None,waiter=None,stages=[]),
                        snapshot=event.snapshot, wait_gap_ms=event.gap, missing=sorted(event.absent),
                        candidates=event.cases if event.base['late'] is not None else [],
                        needed=[s for s in STAGES if s not in event.snapshot or
                                event.snapshot[s]['vote'] is None] if level in ('rank','partial') else [],
                        trace=trace, events=calls, spent_pct=spent, followup=followup,
                        elapsed_ms=elapsed(), over_time=elapsed()>=deadline_ms)

        try:
            index(reference, reference[0]['segment'])
            if reference[0]['segment']>=segment or max(pair(reference,'ar_ms'))>=20:
                return finish('bad_reference')
            while True:
                stop,level,answer = event.verdict()
                if stop:
                    return finish(stop,level,answer)
                now = elapsed()
                if now>=deadline_ms:
                    return finish('deadline',level,answer)
                menu = self.menu(event,left,now,timer_ms,deadline_ms,max_loss-spent,scale)
                viable = [a for a,v in menu.items() if not v['blocked'] and v['value']>0]
                pick = max(viable,key=lambda a:menu[a]['value'], default=None)
                row = dict(candidates=event.cases, at_ms=now, menu=menu, remaining_pct=max_loss-spent,
                           choice=pick)
                row['frontier'] = frontier(event,menu,max_loss-spent,min(timer_ms,deadline_ms)-now)
                if not pick and original_stop is None:
                    original_stop = stopping_reason(event,menu,calls,now,timer_ms)
                trace.append(row)
                now = elapsed()
                if now>=deadline_ms:
                    return finish('deadline',level,answer)
                if event.first and 'sample' in left and followup_weight:
                    # A second objective: learn the NEXT window. Never counts as
                    # direct information about the first window.
                    admission = min(arm_ms,4*live_step)
                    finish_by = max(10*live_step,now)+median(self.times['fused'])
                    deposit = self.price('reserve')*scale
                    cost = max(deposit,self.price('sample')*scale)
                    extra = cost-(deposit if reserved else 0)
                    prob = (3*self.prior+sum(self.samples))/(3+len(self.samples))
                    benefit = followup_weight*prob-.035*extra-.00012*(finish_by-now)
                    blocked = ('expired' if not reserved and now+self.arm>=admission else
                               'deadline' if finish_by>=deadline_ms else
                               'loss_limit' if extra+spent>max_loss else None)
                    row['sample'] = dict(value=benefit,blocked=blocked,p_recur=prob,
                                         extra_pct=extra,arm_by=admission,finish_ms=finish_by)
                    # Preserve a fallback only if waiting would lose admission,
                    # and reservation itself will not displace a timely direct read.
                    if not reserved and pick:
                        delay = menu[pick]['delay_ms']
                        missed = now+delay+self.arm>=admission
                        failure = 1-menu[pick]['availability']*menu[pick]['timely']
                        benefit = max(.1,failure)*benefit-.035*deposit
                        row['reserve_value'] = benefit
                        if (not missed or now+delay+self.arm>=min(timer_ms,deadline_ms)
                                or cost+spent+menu[pick]['cost']>max_loss):
                            benefit = 0.
                    if not blocked and benefit>0 and (not reserved or not pick):
                        if not reserved:
                            row['choice'] = 'arm'
                            if elapsed()+self.arm>=admission:
                                left.discard('sample')
                                continue
                            spent += deposit
                            status,_,end = issue('arm')
                            reserved = True
                            if status!='ok' or end>=admission:
                                issue('cancel')
                                reserved = False
                                left.discard('sample')
                            continue
                        row['choice'] = 'collect'
                        spent += extra
                        status,rows,_ = issue('collect')
                        if status=='ok':
                            reserved = False
                            try:
                                followup = event.later(rows)
                            except (TypeError,KeyError,ValueError,IndexError,OverflowError):
                                status = calls[-1]['status'] = 'invalid'
                        self.samples.append(followup is not None)
                        row['sample']['result'] = 'observed' if followup else status if status!='ok' else 'unmatched'
                if not pick:
                    return finish(original_stop,level,answer)
                if elapsed()>=deadline_ms:
                    return finish('deadline',level,answer)
                if event.first and elapsed()>=timer_ms:
                    left.difference_update(FIELDS)
                    row.update(choice=None, blocked='expired')
                    continue
                left.remove(pick)
                spent += menu[pick]['cost']
                status,rows,end = issue(pick)
                if status=='deadline':
                    return finish(status,level,answer)
                usable = status in ('ok','partial') and bool(rows)
                if status!='expired':
                    self.transport[pick].append(bool(usable))
                if not usable:
                    continue
                self.times[pick].append(end-calls[-1]['start'])
                fields = FIELDS[pick] if end<timer_ms else ()
                if FIELDS[pick] and not fields:
                    calls[-1]['status'] = 'expired'
                event.add(rows,fields)
                if all(valid(r.get('wall_ms')) and r['wall_ms']>0 for r in rows):
                    live_step = median(max(r['wall_ms'] for r in rows if r['tick']==t) for t in range(6))
        except (KeyError,IndexError,TypeError,ValueError,OverflowError):
            return finish('invalid_evidence')
        finally:
            if reserved:
                issue('cancel')
