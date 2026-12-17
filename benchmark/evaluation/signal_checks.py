"""Non-destructive protocol and evidence controls. These are not real incident estimates."""
from collections import Counter
import json,random
from agent.planner.investigator import investigate
from agent.tools.signals import Snapshot


def cases():
    rng=random.Random(19082)
    for n in [2,4,8]:
        ids=list(range(n))
        for _ in range(4):
            k=rng.randrange(n)
            now=1000
            def memory(free):
                return {'memory':[dict(ts=t*1000000,device_id=i,rank=i,
                    allocated_bytes=300000000,reserved_bytes=(t-970)*20000000,
                    free_bytes=free if i==k else 800000000,total_bytes=2048000000)
                    for i in ids for t in range(990,1000)]}
            yield n,'memory_pressure',[k],memory(rng.randint(1000000,97000000))
            yield n,'abstain',[],memory(800000000)  # reserved increases alone
            def pulse(phase,delay):
                return {'pulse':[dict(rank=i,captured=t,phase=phase if i==k else "collective",
                    since=now-delay,iteration=105) for i in ids for t in (998,999)]}
            yield n,'hang',[k],pulse(rng.choice(['fetch','compute','checkpoint']),rng.randint(40,100))
            yield n,'collective_block',ids,pulse('collective',rng.randint(40,100))
            yield n,'abstain',[],pulse('compute',rng.randint(3,18))
            yield n,'abstain',[],dict(pulse('compute',60),partial=True)
            seq=rng.randrange(10,1000)
            def flight(skip=False):
                return {'flight':[dict(rank=i,snapshot_id=999*10**9,pg_id=1,
                    collective_seq_id=seq+int(skip and i==k),world_size=n,
                    state='started',profiling_name='reduce' if i==k else 'broadcast',
                    time_created_ns=940*10**9) for i in ids]}
            yield n,'collective_mismatch',ids,flight()
            yield n,'abstain',[],flight(True)
            d={'steps':[dict(rank=i,iteration=t,captured=t,fetch_ms=1,ar_ms=2,dispatch_ms=1,
                 compute_ms=6,allocated_mb=500,total_mb=5000,reserved_mb=600,free_mb=3900,
                 ooms=int(i==k and t>995)) for i in ids for t in range(990,1000)]}
            yield n,'oom',[k],d
            yield n,'abstain',[],dict(d,ranks=ids[:-1])


if __name__=='__main__':
    c=Counter()
    for n,kind,targets,data in cases():
        s=investigate(Snapshot(data,n,1000))
        assert (s['result']['verified'],s['result']['ranks'])==(kind,targets), s
        c[kind]+=1
    print(json.dumps(dict(total=sum(c.values()),matched=c)))
