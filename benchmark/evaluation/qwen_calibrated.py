"""Read observations only. Launch separately with frozen agent packages."""
import sys,json,time
from pathlib import Path
from agent.tools.signals import Snapshot
from agent.planner.investigator import investigate
from agent.models.local import Local
path=Path(sys.argv[1])
model=Local('runs/npu/model.sock') if sys.argv[2]=='model' else None
if model:assert model.info['device'].startswith('npu')
n=int(sys.argv[3])
def records():
    deadline=time.monotonic()+1200
    while not path.is_file():
        if time.monotonic()>deadline:raise TimeoutError('missing file')
        time.sleep(2)
    with path.open() as stream:
        count=0
        while count<n:
            pos=stream.tell()
            line=stream.readline()
            if not line.endswith('\n'):
                if time.monotonic()>deadline: raise TimeoutError(count)
                stream.seek(pos)
                time.sleep(1)
            elif line.startswith('BLIND '):
                count+=1
                yield json.loads(line[6:])
            elif 'Traceback (most recent' in line: raise RuntimeError('capture failed')
reference=None
for i,d in enumerate(records()):
    if reference is None:
        reference=[r for r in d['observations']['steps'] if 5<=r['iteration']<=10]
        if len(reference)!=6*d['n']: raise ValueError("missing warmup measurements")
    start=time.monotonic()
    state=investigate(Snapshot(d['observations'],d['n'],d['at']),stall=2,model=model,reference=reference)
    print(json.dumps(dict(i=i,elapsed=time.monotonic()-start,state=state),ensure_ascii=False),flush=True)
