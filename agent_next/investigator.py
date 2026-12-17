"""Bounded multiscale investigation with a frozen first pass."""
from time import monotonic
from agent.config import CONF
from agent.planner.investigator import GUIDE, investigate
from agent.tools.signals import LiveSignals, Snapshot, QUERIES
from agent.verifier.completeness import complete, Incomplete
from .scale import align, collective, growth_signal, trends, delays, episodes


class Live(LiveSignals):
    rows = None

    def read(self, name):
        rows = super().read(name)
        if name == 'steps':
            self.rows = rows
        return rows

    def history(self, end):
        # Pin the cut even when training advances during inference.
        if type(end) is not int or end<0 or self.expected>42:
            raise Incomplete('history outside query bounds')
        fields = QUERIES['steps'].split(' ORDER BY')[0]
        sql = f'{fields} WHERE iteration <= {end} ORDER BY iteration DESC LIMIT 96'
        reply = self.client.call('cluster_query',sql=sql,cluster=True,limit=96*self.expected)
        complete(reply)
        meta = reply['meta']
        if meta.get('partial') is not False or meta.get('nodes_queried')!=self.expected:
            raise Incomplete('incomplete history')
        return reply['dataframe']['rows']


def joint(state, groups, ref, trace):
    decision = state['result']['verified']
    causes = {}
    def add(kind,ranks,proof):
        item = causes.setdefault(kind,dict(kind=kind,ranks=[],evidence=[],advice=GUIDE[kind][1]))
        item['ranks'] = sorted(set(item['ranks']).union(ranks))
        item['evidence'].append(proof)

    # Keep the verified first pass. Additional classes require their own evidence.
    for f in state['findings']:
        if f['kind']==decision and decision not in ('abstain','healthy'):
            add(decision,f['ranks'],dict(test=f['source'],ranks=f['ranks'],metrics=f['metrics']))
    if not groups:
        return list(causes.values())

    reasons = []
    if growth_signal(groups):
        reasons.append('allocation trend')
        for item in trends(groups):
            add(*item)
    if delays(groups[-10:]):
        reasons.append('rank skew')
        for item in episodes(groups):
            add(*item)
    if reasons:
        trace.append(dict(action='expand',reasons=reasons,available_steps=len(groups)))
    sync = collective(groups, ref)
    if sync:
        trace.append(sync)
        if sync['hits']>=4:
            add('communication',list(groups[-1]),sync)
        elif sync['hits']==0 and sync['current_ms']<=1.25*sync['normal_ms']:
            causes.pop('communication',None)
    # A sustained stall and a slower earlier completed step are distinct evidence.
    return sorted(causes.values(),key=lambda x:list(GUIDE).index(x['kind']))


class Investigator:
    def __init__(self,model=None):
        self.model=model

    def diagnose(self,observer,*,reference=None,budget=6,stall=30,question='检查训练状态'):
        if not isinstance(observer,(Snapshot,Live)):
            raise TypeError('use Live or Snapshot')
        start=observer.now()
        state=investigate(observer,question=question,budget=budget,stall=stall,
                          model=self.model,reference=reference)
        result=state['result']
        trace=[]
        output=dict(status='abstain',causes=[],first_pass=state,trace=trace,
                    reason=result['reason'],cost=result['cost'])
        if result['reason'] in ('invalid_or_partial','expired_or_changed','model_error'):
            return output
        try:
            rows=None
            if 'steps' in result['used'] and 'steps' not in result['missing']:
                rows=observer.rows if isinstance(observer,Live) else observer.read('steps')
                event=next(e for e in reversed(state['events']) if e['action']=='steps')
                if 'through' in event:
                    rows=[r for r in rows if r['iteration']<=event['through']]
            groups=align(rows,observer.expected) if rows else []
            if groups:
                end=groups[-1][0]['iteration']
                trace.append(dict(action='screen',steps=min(len(groups),10),end=end))
                if (growth_signal(groups) or delays(groups[-10:])) and end>len(groups):
                    history=getattr(observer,'history',None)
                    if history and output['cost']<budget and observer.expected<=42:
                        output['cost']+=1
                        t=monotonic()
                        older=align(history(end),observer.expected)
                        if older[-len(groups):]!=groups:
                            raise Incomplete('history conflicts with observed steps')
                        groups=older
                        trace.append(dict(action='history',steps=len(groups),end=end,
                                          ms=round((monotonic()-t)*1000)))
                    else:
                        trace.append(dict(action='history',status='budget' if history else 'snapshot_only'))
            causes=joint(state,groups,reference,trace)
            observer.check()
            if not 0<=observer.now()-start<=CONF['window_s']:
                raise Incomplete('expired')
        except (ValueError,KeyError,TypeError,IndexError,ArithmeticError,OSError,RuntimeError) as exc:
            output['reason']=str(exc) if isinstance(exc,Incomplete) else type(exc).__name__
            return output
        if causes:
            output.update(status='diagnosed',causes=causes,reason='verified_evidence')
        elif result['verified']=='healthy':
            output.update(status='healthy',reason='no_sustained_signal')
        elif result['verified']=='communication':
            output['reason']='reference_conflict'
        return output
