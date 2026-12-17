"""Update using previously attempted actions only. Each snapshot is independent."""
from collections import deque
from .policy import Policy, TOOLS


class Recent:
    def __init__(self,profile,pilot,*,priced=True,independent=False):
        self.profile=profile
        self.pilot=pilot
        self.priced=priced
        self.independent=independent
        self.rows=deque(maxlen=12)

    def observe(self,statuses):
        if not set(statuses)<=set(TOOLS) or any(x not in
          ('ok','unavailable','partial','timeout','error') for x in statuses.values()):
            raise ValueError('expected only observed statuses')
        self.rows.append({TOOLS.index(a):v=='ok' for a,v in statuses.items()})

    def snapshot(self):
        p=Policy(self.profile,self.pilot,priced=self.priced,independent=self.independent)
        # Discounted likelihood over eight joint availability patterns. Unknown
        # outcomes are marginalized, never filled in as a timeout or a success.
        mass=sum(p.history.values())
        prior={s:n/mass for s,n in p.history.items()}
        # All-success audits cannot establish a common failure domain.
        # Shrink to independent marginals when failures are scarce.
        from math import prod
        failures=sum(any(v!='ok' for v in row.values()) for row in self.pilot)
        weight=failures/(failures+4)
        marg=[p.chance(a,{}) for a in TOOLS]
        prior={s:weight*n+(1-weight)*prod(m if ok else 1-m for m,ok in zip(marg,s))
               for s,n in prior.items()}
        current=prior.copy()
        for _ in range(8):
            nxt=prior.copy()
            for i,row in enumerate(reversed(self.rows)):
                if not row:continue
                matches=[s for s in current if all(s[j]==v for j,v in row.items())]
                den=sum(current[s] for s in matches)
                for s in matches:
                    nxt[s]+=(.65**i)*current[s]/den
            current=nxt
        for s,n in current.items():p.history[s]=n
        return p
