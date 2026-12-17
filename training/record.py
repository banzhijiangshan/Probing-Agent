"""Optional train-side adapter for the public Probing @table API. Import only in workers."""
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from probing.core import table


@table("training_steps")
@dataclass
class Sample:
    rank: int = 0
    iteration: int = 0
    captured: float = 0.
    fetch_ms: float = 0.
    compute_ms: float = 0.
    dispatch_ms: float = 0.
    ar_ms: float = 0.
    allocated_mb: float = 0.
    reserved_mb: float = 0.
    total_mb: float = 0.
    free_mb: float = 0.
    ooms: int = 0


@table("training_pulse")
@dataclass
class Pulse:
    rank: int = 0
    iteration: int = 0
    captured: float = 0.
    phase: str = ""
    since: float = 0.


class Recorder:
    """Time synchronous training regions. No barrier, device sync, or distributed call added."""
    def __init__(self,rank,accelerator):
        self.rank,self.accel=rank,accelerator
        self.closed=threading.Event()
        self.phase=(0,'idle',time.time())
        self.thread=threading.Thread(target=self.heartbeat,daemon=True)
        self.thread.start()

    def heartbeat(self):
        while not self.closed.wait(.5):
            step,phase,since=self.phase
            Pulse.append_many([Pulse(self.rank,step,time.time(),phase,since)])

    def close(self):
        self.closed.set()
        self.thread.join(2)

    def begin(self,iteration):
        self.phase=(iteration,'other',time.time())
        self.times={}

    @contextmanager
    def stage(self,name):
        if name not in ('fetch','compute','dispatch','collective','checkpoint','other'):
            raise ValueError("invalid phase")
        self.phase=(self.phase[0],name,time.time())
        start=time.perf_counter()
        try:
            yield
        finally:
            self.times[name]=self.times.get(name,0.)+(time.perf_counter()-start)*1000
            self.phase=(self.phase[0],'other',time.time())

    def finish(self):
        accel=self.accel
        free,total=accel.mem_get_info()
        alloc,res=accel.memory_allocated(),accel.memory_reserved()
        oom=accel.memory_stats().get('num_ooms',0)
        i=self.phase[0]
        self.phase=(i,'idle',time.time())
        Sample.append_many([Sample(self.rank,i,time.time(),self.times['fetch'],self.times['compute'],
                                   self.times.get('dispatch',0.),self.times['collective'],
                                   alloc/1048576,res/1048576,total/1048576,free/1048576,int(oom))])
