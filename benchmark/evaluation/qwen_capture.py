"""Driver uses a separate MCP client and never sends the experiment schedule to the model."""
from agent.tools.signals import LiveSignals
from agent.models.local import Local
from agent.planner.investigator import investigate
from benchmark.fault_injection.qwen_plan import plan
from pathlib import Path
import time,json,os,subprocess

def wait(names):
    until=time.monotonic()+370
    while not all(Path('/tmp/'+n).exists() for n in names):
        if time.monotonic()>until: raise TimeoutError(str(names))
        time.sleep(.1)

reference=None
def capture(i):
    global reference
    with LiveSignals(os.environ['PROBING_MCP_URL'],4) as obs:
        obs.check()
        raw={a:obs.read(a) for a in ('pulse','steps')}
        obs.check()
        data={'at':time.time(),'observations':raw,'n':obs.expected}
        print('BLIND',json.dumps(data),flush=True)
        print('READ',i,len(raw['steps']),len(raw['pulse']),flush=True)
        if mode in ('live','field'):
            if mode=='field' and reference is None:
                reference=[r for r in raw['steps'] if 5<=r['iteration']<=10]
                assert len(reference)==24
            state=investigate(obs,stall=2,model=model,reference=reference)
            print('SESSION',json.dumps(state,ensure_ascii=False),flush=True)
            print('LIVE',i,state['result'],flush=True)
    if i==0: subprocess.run(['npu-smi','info'],check=True)

mode=os.environ['MODE']
if mode in ('live','field'):
    model=Local('/state/model.sock')
    print('LLM',model.info)
    assert model.info['device'].startswith('npu')
for i,(kind,_,_,_) in enumerate(plan(mode)):
    stuck=kind in ('compute','fetch_hang','checkpoint','block')
    if stuck:
        wait([f'pause{i}'])
        time.sleep(3.3)
        capture(i)
        Path(f'/tmp/resume{i}').touch()
    wait([f'end{i}.{k}' for k in range(4)])
    if not stuck:
        time.sleep(.7)
        capture(i)
    Path(f'/tmp/next{i}').touch()
print('PASS MCP',len(plan(mode)),flush=True)
