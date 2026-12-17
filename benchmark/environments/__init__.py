from copy import deepcopy
from ..observation_masks import COST, BUDGET, observe

class Episode:
    def __init__(self,summary,mask,budget=BUDGET):
        if type(budget)!=int or budget<0:
            raise ValueError("nonnegative integer budget required")
        self.initial,self._source=observe(summary,mask)
        self.remaining=budget
        self.log=[]
        self._seen=set(self.initial.get("visible",{}))

    def step(self,action):
        if action not in COST or action in self._seen:
            raise ValueError("unknown or previously observed action")
        if COST[action]>self.remaining:
            raise ValueError("insufficient budget")
        self.remaining-=COST[action]
        self._seen.add(action)
        obs=deepcopy(self._source[action])
        self.log.append(dict(action=action,cost=COST[action],remaining=self.remaining,observation=obs))
        return deepcopy(obs)



