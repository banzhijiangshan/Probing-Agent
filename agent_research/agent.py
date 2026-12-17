"""Policy gets only public measurements, action callable and remaining budget."""
import random
import time
from copy import deepcopy
from .evidence import assess, normalize, valid, COST, STAGES
from .planner import choose, options, POLICIES


class Investigator:
    def __init__(self,policy='adaptive',seed=0,clock=time.monotonic,adviser=None):
        if policy not in POLICIES or (policy=='model' and not callable(adviser)):
            raise ValueError('unsupported policy')
        self.policy,self.seed,self.clock,self.adviser=policy,seed,clock,adviser

    def run(self,initial,read,budget=6,deadline_ms=None):
        if type(budget)!=int or budget<0 or (deadline_ms is not None and not valid(deadline_ms)):
            raise ValueError('invalid limits')
        wait=initial.get('allreduce_ms_rounded')
        if (not valid(wait) or initial.get('steps')!=5 or initial.get('rank')!=0
            or initial.get('resolution_ms')!=40 or wait%40):
            raise ValueError('requires a five-step two-rank summary')
        clock=self.clock
        start=clock()
        def expired():
            return deadline_ms is not None and 1000*(clock()-start)>=deadline_ms
        ledger={k:normalize(k,v) for k,v in initial.get('visible',{}).items() if k in COST}
        left=budget
        rng=random.Random(self.seed)
        events=[]
        while True:
            answer=assess(wait,ledger)
            menu=options(answer,ledger,left,self.policy=='independent')
            if expired():
                reason='deadline'
                break
            if (answer['unique'] in STAGES and 'peer' in menu and menu['peer']['affordable']
                and self.policy!='initial'):
                action='peer'  # check the direction of wait propagation, if possible
            elif answer['unique']:
                reason='sufficient'
                break
            else:
                action=choose(menu,self.policy,rng,self.adviser,deepcopy(answer),left)
            if expired():
                reason='deadline'
                break
            if action is None:
                if answer['conflict']:
                    reason='conflict'
                elif self.policy=='initial':
                    reason='no_investigation'
                elif any(v['value']>0 and not v['affordable'] for v in menu.values()):
                    reason='budget'
                elif answer['missing']:
                    reason='unavailable'
                else:
                    reason='insufficient'
                break
            if action not in menu or not menu[action]['affordable']:
                reason='invalid_action'
                break
            left-=COST[action]
            try:
                obs=read(action)
            except TimeoutError:
                obs={'status':'timeout'}
            except (OSError,RuntimeError):
                obs={'status':'error'}
            if expired():
                obs={'status':'deadline'}
            ledger[action]=normalize(action,obs)
            events.append(dict(before=answer,menu=menu,action=action,cost=COST[action],
                               remaining=left,observation=deepcopy(obs),
                               after=assess(wait,ledger)))
        if reason!='sufficient' and answer['unique']:
            answer.update(unique=None,level='unknown',stage_rank=None)
        status=('diagnosed' if answer['unique'] else 'partial' if answer['level']=='rank' else 'abstain')
        return dict(status=status,reason=reason,answer=answer,initial=deepcopy(initial),events=events,
                    cost=budget-left,remaining=left,untried=menu)
