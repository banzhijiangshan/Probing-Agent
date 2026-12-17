"""Probe the same pinned segment on both ranks. No injection labels in agent input."""
import os,json,time,sys
from pathlib import Path
from statistics import median
from agent_next import Live
from agent.verifier.completeness import complete
from agent_research.v2 import Planner,Availability
from agent_research.evidence import STAGES
from agent_research.v2.verify import check
from agent_research.v2.session import investigate

def wait(cut):
    until=time.monotonic()+170
    while not all(Path(f'/tmp/done{cut}.{k}').exists() for k in (0,1)):
        os.kill(int(sys.argv[1]),0)
        if time.monotonic()>until: raise TimeoutError(cut)
        time.sleep(.003)


def read(client,cut,columns):
    sql=f'SELECT rank,segment,tick,captured,{columns} FROM python.investigate_steps WHERE segment={cut}'
    r=client.call('cluster_query',sql=sql,cluster=True,limit=40)
    complete(r)
    assert r['meta']['nodes_queried']==2 and r['meta']['partial'] is False
    rows=r['dataframe']['rows']
    assert sorted((x['rank'],x['tick']) for x in rows)==[(i,j) for i in (0,1) for j in range(6)]
    for x in rows:
        assert x['segment']==cut and x['rank']==x['_rank'] and -1<=time.time()-x['captured']<=60
    return [{k:v for k,v in row.items() if not k.startswith('_')} for row in rows]

def emit(name,data):
    print(name,json.dumps(data,separators=(',',':')),flush=True)


def main():
    base=Path('runs/q7/'+os.environ['MODE'])
    arms=json.loads((base/'arms.json').read_text())
    planner=Planner(Availability(json.loads(Path('runs/q7/dev/availability.json').read_text())))
    wait(0)
    with Live(os.environ['PROBING_MCP_URL'],2) as obs:
        obs.check()
        Path('/tmp/go1').touch()
        wait(1)
        allcols='fetch_ms,compute_ms,dispatch_ms,ar_ms,fetch_hits,compute_hits,dispatch_hits,sampled,wall_ms'
        ref=read(obs.client,1,allcols)
        emit('REF',ref)
        for i,arm in enumerate(arms,1):
            cut=2*i
            Path(f'/tmp/go{cut}').touch()
            wait(cut)
            obs.check()
            start=time.perf_counter()
            first=read(obs.client,cut,'ar_ms')
            def times(rows):
                return [median(x['ar_ms'] for x in rows if x['rank']==k) for k in (0,1)]
            ar=times(first)
            if isinstance(arm,dict):
                # The harness emulates source errors. Only the called tool's response crosses the API.
                requested=False
                def followup(action):
                    nonlocal requested
                    if action in arm['fail']:
                        return 'timeout',[]
                    if action!='sample':
                        fields='fetch_ms,compute_ms' if action=='phases' else 'dispatch_ms'
                        return 'ok',read(obs.client,cut,fields)
                    requested=True
                    Path(f'/tmp/sample{cut+1}').touch()
                    Path(f'/tmp/go{cut+1}').touch()
                    wait(cut+1)
                    return 'ok',read(obs.client,cut+1,'ar_ms,sampled,fetch_hits,compute_hits,dispatch_hits')
                session=investigate(planner,first,ref,followup,arm['budget'])
                latency=(time.perf_counter()-start)*1000
                if not requested:
                    Path(f'/tmp/go{cut+1}').touch()
                    wait(cut+1)
                obs.check()
                before=read(obs.client,cut,allcols)
                after=read(obs.client,cut+1,allcols)
                assert all(x['sampled']==int(requested) for x in after)
                emit('CUT',dict(i=i,mode='live',requested=requested,online=session['answer'],
                     session=session,latency=latency,before=before,after=after))
                continue
            order,menu=planner.choose({},STAGES,3)
            requested=arm=='sample' and abs(ar[0]-ar[1])>25 and order=='sample'
            if arm=='audit': requested=True
            # Arm is the intervention, not the fault type.
            if requested: Path(f'/tmp/sample{cut+1}').touch()
            Path(f'/tmp/go{cut+1}').touch()
            calls=0
            if arm!='base':
                for _ in range(3):
                    read(obs.client,cut,'ar_ms')
                    calls+=1
                    time.sleep(.015)
            wait(cut+1)
            follow=read(obs.client,cut+1,'ar_ms,sampled,fetch_hits,compute_hits,dispatch_hits')
            assert all(x['sampled']==int(requested) for x in follow)
            online=check(first,ref,samples=follow if requested else None)
            latency=(time.perf_counter()-start)*1000
            obs.check()
            # Extra reads for offline audit are outside the timed interval.
            before=read(obs.client,cut,allcols)
            after=read(obs.client,cut+1,allcols)
            seconds=max(float(Path(f'/tmp/end{cut+1}.{k}').read_text()) for k in (0,1))
            emit('CUT',dict(i=i,mode=arm,ar=ar,action=order,requested=requested,menu=menu,
                 online=online,calls=calls,latency=latency,seconds=seconds,before=before,after=after))
        obs.check()
    Path('/tmp/exit').touch()
    print('COMPLETE',len(arms),flush=True)

if __name__=='__main__':main()
