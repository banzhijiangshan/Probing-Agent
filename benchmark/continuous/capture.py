"""MCP reads inside the training interval. No pause between symptom and follow-up."""
import os,sys,json,time
from pathlib import Path
from agent_next import Live
from benchmark.inquiry.capture import wait, read, emit

from agent_research.v3 import investigate,Policy
from agent_research.v3.online import Recent

ROOT=Path('runs/q8')
COLUMNS=dict(phases='fetch_ms,compute_ms',submit='dispatch_ms',
             sample='ar_ms,sampled,fetch_hits,compute_hits,dispatch_hits')


class Source:
    def __init__(self,client,cut):
        self.client=client
        self.cut=cut
        self.trace=[]
        self.raw={}

    def __call__(self,action):
        assert action not in self.raw
        t=time.monotonic()
        cut=self.cut
        if action=='sample':
            cut+=1
            Path(f'/tmp/sample{cut}').touch()
            wait(cut)
        try:
            rows=read(self.client,cut,COLUMNS[action])
            if action!='sample' and any(r[k]<0 for r in rows for k in COLUMNS[action].split(',')):
                self.raw[action]=[]
                self.trace.append(dict(tool=action,status='partial',ms=(time.monotonic()-t)*1000))
                return 'partial',[]
            state=('unavailable' if action=='sample' and not all(x['sampled'] for x in rows)
                   else 'ok')
        except (AssertionError,RuntimeError,OSError,ValueError,KeyError) as error:
            rows=[]
            state='error'
        self.raw[action]=rows
        self.trace.append(dict(tool=action,status=state,ms=(time.monotonic()-t)*1000))
        return state,rows


def capture(mode):
    arms=json.loads((ROOT/mode/'arms.json').read_text())
    if mode!='pilot':
        profile=json.loads((ROOT/'profile.json').read_text())
        recent=Recent(profile,profile['audit'])
        fixed=Policy(profile,profile['audit'],order=list(COLUMNS))
    wait(0)
    with Live(os.environ['PROBING_MCP_URL'],2) as obs:
        obs.check()
        Path('/tmp/go1').touch()
        wait(1)
        ref=read(obs.client,1,'ar_ms')
        emit('REF',ref)
        for i,label in enumerate(arms,1):
            cut=2*i
            obs.check()
            Path(f'/tmp/go{cut}').touch()
            wait(cut)
            src=Source(obs.client,cut)
            t=time.monotonic()
            first=[]
            decision=None
            if label!='base':
                first=read(obs.client,cut,'ar_ms')
                if label=='audit':
                    for a in COLUMNS: src(a)
                elif label in ('fixed','adaptive'):
                    policy=fixed if label=='fixed' else recent.snapshot()
                    decision=investigate(policy,first,ref,src,budget=3,max_loss=1.5,deadline_ms=2500)
                    if label=='adaptive':
                        recent.observe({e['tool']:e['status'] for e in src.trace})
                elif label in COLUMNS:
                    src(label)
                else:
                    raise ValueError(label)
            latency=(time.monotonic()-t)*1000
            wait(cut+1)
            obs.check()
            runs=[json.loads(Path(f'/tmp/duration{cut+1}.{r}').read_text()) for r in (0,1)]
            assert all(len(x['steps'])==16 for x in runs)
            emit('CUT',dict(i=i,arm=label,trace=src.trace,first=first,data=src.raw,
                 decision=decision,wall=max(x['seconds'] for x in runs),
                 tail=max(x['tail'] for x in runs),latency=latency,
                 steps=list(map(max,zip(*(x['steps'] for x in runs))))))
    Path('/tmp/exit').touch()
    print('COMPLETE',len(arms),flush=True)


if __name__=='__main__': capture(os.environ['MODE'])
