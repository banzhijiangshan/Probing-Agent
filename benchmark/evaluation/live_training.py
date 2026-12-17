import json,time,os
from pathlib import Path
from agent.tools.signals import LiveSignals
from agent.planner.investigator import investigate

def wait(paths):
    for _ in range(700):
        if all(Path('/tmp/'+p).exists() for p in paths):
            return
        time.sleep(.1)
    raise TimeoutError(str(paths))

class Capture(LiveSignals):
    def read(self,name):
        out=super().read(name)
        self.saved[name]=out
        return out

def run(i):
    with Capture('http://127.0.0.1:18216/mcp',2) as observer:
        observer.saved={}
        state=investigate(observer,stall=2)
        record=dict(id=i,at=time.time(),observations=observer.saved,result=state['result'],evidence=state['findings'])
        print('WINDOW',json.dumps(record,ensure_ascii=False),flush=True)

validation=os.getenv("TRIAL_SET")=="validation"
holdout=os.getenv("TRIAL_SET")=="holdout"
for i in range(1,17 if holdout else 16 if validation else 11):
    if i==(6 if holdout else 8 if validation else 7):
        wait(['paused'])
        time.sleep(3.5)
        run(i)
        Path('/tmp/resume').touch()
    wait([f'ready{i}.0',f'ready{i}.1'])
    if i!=(6 if holdout else 8 if validation else 7):
        time.sleep(1.15)
        run(i)
        if i==1 and validation:
            import subprocess,sys
            from server.client import invoke
            response=invoke("investigate",dict(source="training",mode="rule",budget=6))
            assert response["source"]=="training" and response["status"]=="done"
            assert response["result"]["title"] in invoke("report",dict(id=response["id"]))["markdown"]
            request=dict(jsonrpc="2.0",id=1,method="tools/call",params=dict(name="investigate",arguments=dict(source="training",mode="rule")))
            answer=json.loads(subprocess.check_output([sys.executable,"-m","server","mcp"],input=json.dumps(request)+"\n",text=True))
            assert json.loads(answer["result"]["content"][0]["text"])["source"]=="training"
            print("PASS service and MCP stdio",flush=True)
    Path(f'/tmp/next{i}').touch()
