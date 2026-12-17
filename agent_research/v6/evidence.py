"""Guard a quiet collective against hidden or offsetting preparation delays."""
from ..v5.evidence import Event, index, STAGES, vote, valid


class ScopedEvent(Event):
    def add(self,rows,fields):
        super().add(rows,fields)
        if self.base['late'] is not None:
            return
        obs = index(rows,self.segment)
        for stage in fields:
            field = stage+'_ms'
            if not all(valid(r.get(field)) for r in rows):
                if stage not in self.snapshot:
                    self.absent.add(stage)
                continue
            delta = [obs[0,t][field]-obs[1,t][field] for t in range(6)]
            if stage in self.snapshot and self.snapshot[stage]['delta_ms']!=delta:
                raise ValueError('different timings for the same event')
            self.absent.discard(stage)
            self.snapshot[stage] = dict(delta_ms=delta,vote=vote(delta))

    def verdict(self):
        stop,level,answer = super().verdict()
        if stop not in ('quiet','shared_wait'):
            return stop,level,answer
        if any(x['vote'] is not False for x in self.snapshot.values()):
            return 'unexplained_stage_difference','unknown',dict(late=None,waiter=None,stages=[])
        if len(self.snapshot)!=len(STAGES):
            return None,('partial' if stop=='shared_wait' else 'unknown'),dict(
                late=None,waiter=None,stages=['collective'] if stop=='shared_wait' else [])
        return stop,level,answer
