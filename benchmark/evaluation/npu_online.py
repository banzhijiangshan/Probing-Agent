"""Live integration, with truth used only by the external scorer."""
import json,os,subprocess,sys,time
from pathlib import Path
from server.client import invoke
from agent.tools.signals import LiveSignals
from benchmark.evaluation.training import HOLDOUT,VALIDATION
from statistics import median

def wait(*names):
    for _ in range(1100):
        if all(Path('/tmp/'+n).exists() for n in names): return
        time.sleep(.1)
    raise TimeoutError(names)

def diagnose(i):
    with LiveSignals(os.environ['PROBING_MCP_URL'],2) as live:
        live.check()
        data=live.read("steps")
        pulse=live.read("pulse")
        assert {r['rank'] for r in data}=={0,1}
        before=max(r['iteration'] for r in data)
        started=time.time()
        body={"source":"training","mode":"baseline","budget":6,"question":"检查训练状态"}
        if i==1:
            req=dict(jsonrpc="2.0",id=1,method="tools/call",params=dict(name="investigate",arguments=body))
            answer=json.loads(subprocess.check_output([sys.executable,"-m","server","mcp"],input=json.dumps(req)+"\n",text=True))
            state=json.loads(answer["result"]["content"][0]["text"])
        else:
            state=invoke('investigate',body)
        elapsed=time.time()-started
        live.check()
        after=max(r['iteration'] for r in live.read('steps'))
        if os.getenv('TRIAL_SET')=='stream':
            assert after>before,(before,after)
        result=state['result']
        assert state['mode']=='hybrid' and state['source']=='training' and state['status']=='done'
        assert state['events'][0]['by']=='model' and result['raw'] is not None, result
        assert result['title'] in invoke('report',dict(id=state['id']))['markdown']
        print("MEASURE",json.dumps(dict(i=i,t0=started,elapsed=elapsed,ranks=[n[0] for n in live.identity],
              before=before,after=after,data=data,pulse=pulse,session=state),ensure_ascii=False),flush=True)
        return result,elapsed

def main():
    health=invoke('health',{})
    assert health['worker']['device'].startswith('npu')
    print('BACKEND',health,flush=True)
    print('CATALOG',invoke('catalog',{})['live'],flush=True)
    valid=os.getenv('TRIAL_SET')=='validation'
    plan=VALIDATION if valid else HOLDOUT
    if os.getenv('TRIAL_SET')=='limits':
        wait('paused')
        time.sleep(3.5)
        block,_=diagnose(1)
        Path('/tmp/resume').touch()
        wait('ready2.0','ready2.1')
        time.sleep(1.25)
        oom,_=diagnose(2)
        Path('/tmp/next2').touch()
        for r,kind,ranks in [(block,'collective_block',[0,1]),(oom,'oom',[1])]:
            print('CASE',kind,ranks,r,(r['verified'],r['ranks'])==(kind,ranks),flush=True)
        return
    durations=[]
    correct=raw=abstain=fp=0
    for i,(label,target) in enumerate(plan,1):
        paused=i==(8 if valid else 6)
        if paused:
            wait('paused')
            time.sleep(3.25)
            result,elapsed=diagnose(i)
            Path('/tmp/resume').touch()
        wait(f'ready{i}.0',f'ready{i}.1')
        if not paused:
            time.sleep(1.15)
            result,elapsed=diagnose(i)
        if i==1:
            from agent.planner.investigator import investigate
            with LiveSignals(os.environ['PROBING_MCP_URL'],3) as live:
                failed=investigate(live)['result']
                assert failed['verified']=='abstain' and 'membership' in failed['missing']
                print('MISSING_RANK_PASS',failed,flush=True)
            subprocess.run(['npu-smi','info'],check=True)
        Path(f'/tmp/next{i}').touch()
        durations.append(elapsed)
        ok=(label,target)==(result['verified'],result['ranks'])
        correct+=ok
        raw+=result['raw']==label
        abstain+=result['verified']=='abstain'
        fp+=label=='healthy' and result['verified'] not in ('healthy','abstain')
        print("CASE",i,label,target,'->',result["raw"],result["verified"],result["ranks"],round(elapsed,3),ok,flush=True)
    print("SCORE",json.dumps(dict(n=len(plan),rank_type=correct,model_type=raw,abstain=abstain,
        wrong=len(plan)-correct-abstain,normal_fp=fp,p50=median(durations),max=max(durations))),flush=True)

if __name__=='__main__': main()
