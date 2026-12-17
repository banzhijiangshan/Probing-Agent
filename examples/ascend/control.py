import json,os,random,time,sys
from pathlib import Path
from agent_next import Live
from agent_research.v12 import OnDemand
from agent_research.v11 import Investigator, Resident

def wait(tag):
    until=time.monotonic()+155
    while not all(Path(f'{tag}.{i}').exists() for i in (0,1)):
        os.kill(int(sys.argv[1]),0)
        if time.monotonic()>until:raise TimeoutError(tag)
        time.sleep(.002)

wait('done0')
scope=os.environ['JOB_SCOPE']
with Live(os.environ['PROBING_MCP_URL'],2) as obs:
    agent=OnDemand(obs,scope,'traces',window_ms=450,budget_ms=3600,cooldown_s=.4,mode='sample')
    engine=Investigator(json.loads((Path(__file__).resolve().parents[2]/'runs/q9/profile.json').read_text()),scope=scope)
    opts=dict(max_loss=4.5,step_ms=10.,deadline_ms=1800.,timer_ms=600.,followup_weight=0.)
    online=os.environ['MODE']=='paired1'
    if online:
        obs.check()
        ref=Resident(obs.client,scope,1).read('fused')
    for i in range(1,22):
        Path(f'go{i}').touch()
        if i%2:
            wait('done'+str(i))
            continue
        wait('on'+str(i))
        if online:
            plan=engine.plan(retention=False,**opts)
            d=agent.investigate(engine,Resident(obs.client,scope,i+1),ref,plan=plan,**opts)
        else:
            d=agent.diagnose(1,i+1)
        wait('done'+str(i))
        ms=[float(Path(f'trace{i+2}.{r}').read_text()) for r in (0,1)]
        excluded=False
        if any(ms):
            excluded=agent.diagnose(1,i+2)['reason']=='observer_exposure'
        print('CASE',json.dumps(dict(i=i//2-1,d=d,ms=ms,excluded=excluded)),flush=True)
