"""Container-local admission signal, with all measurements read via Probing MCP."""
import json,os,time
from pathlib import Path
from agent_next import Live
from agent_research.batch import COLUMNS
from benchmark.continuous.capture import COLUMNS as FIELDS
from benchmark.inquiry.capture import emit,wait,read
from .draw import ROOT

class Source:
    def __init__(self,client,cut,limits):
        self.client,self.cut,self.limits=client,cut,limits
        self.start=time.monotonic()
        self.history=[]
        self.payload={}
        self.called=set()

    def elapsed(self):
        return 1000*(time.monotonic()-self.start)

    def __call__(self,action):
        if action in self.called:raise ValueError('repeated request')
        self.called.add(action)
        t=self.elapsed()
        status,data='ok',[]
        next_cut=self.cut+1
        if action=='arm':
            if t>=self.limits['arm_ms']:status='expired'
            elif Path(f'/tmp/done{next_cut}.0').exists():status='unavailable'
            else:Path(f'/tmp/sample{next_cut}').touch()
        elif action=='cancel':
            Path(f'/tmp/cancel{next_cut}').touch()
        elif action=='timers':
            if t>=self.limits['timer_ms']:status='expired'
            elif hasattr(self,'cached'):
                data=self.cached
                if any(x[k]<0 for x in data for k in ('fetch_ms','compute_ms','dispatch_ms')):
                    status='partial'
            else:
                data=read(self.client,self.cut,COLUMNS)
                if self.elapsed()>self.limits['timer_ms']:status,data='expired',[]
                elif any(x[k]<0 for x in data for k in ('fetch_ms','compute_ms','dispatch_ms')):
                    status='partial'
        elif action=='collect':
            while not all(Path(f'/tmp/done{next_cut}.{r}').exists() for r in (0,1)):
                if self.elapsed()+3>=self.limits['deadline_ms']:
                    status='timeout'
                    break
                time.sleep(.002)
            if status=='ok':
                data=read(self.client,next_cut,FIELDS['sample'])
                if not all(x['sampled']==1 for x in data):status='unavailable'
        else:raise ValueError(action)
        self.history.append(dict(action=action,status=status,start=t,end=self.elapsed()))
        self.payload[action]=data
        return status,data


def main():
    mode=os.environ['MODE']
    arms=json.loads((ROOT/mode/'arms.json').read_text())
    if mode!='pilot':
        from agent_research.v4 import Investigator
        profile=json.loads((ROOT/'profile.json').read_text())
        engines={k:Investigator(profile,policy=k) for k in ('timers_first','reserve_first','dynamic')}
        import copy
        cached=copy.deepcopy(profile)
        cached['durations']['timers']=[0.]
        engines['fused']=Investigator(cached,policy='timers_first')
    wait(0)
    with Live(os.environ['PROBING_MCP_URL'],2) as obs:
        obs.check()
        Path('/tmp/go1').touch()
        wait(1)
        ref=read(obs.client,1,'ar_ms')
        emit('REF',ref)
        for i,arm in enumerate(arms,1):
            cut=2*i
            name=arm['policy']
            obs.check()
            Path(f'/tmp/go{cut}').touch()
            wait(cut)
            source=Source(obs.client,cut,arm)
            first=[]
            result=None
            if name!='base':
                if name=='fused':
                    source.cached=read(obs.client,cut,COLUMNS+',wall_ms')
                    first=[{k:v for k,v in x.items() if k not in ('fetch_ms','compute_ms','dispatch_ms')}
                           for x in source.cached]
                else:first=read(obs.client,cut,'ar_ms,wall_ms')
                if mode=='pilot':
                    if name!='inspect':source('arm')
                    if name!='reserve':source('timers')
                    if name=='audit':source('collect')
                    if name=='reserve':source('cancel')
                else:
                    result=engines[name].run(first,ref,source,elapsed=source.elapsed,
                        **{k:v for k,v in arm.items() if k!='policy'})
            duration=source.elapsed()
            wait(cut+1)
            obs.check()
            measures=[json.loads(Path(f'/tmp/duration{cut+1}.{r}').read_text()) for r in (0,1)]
            emit('CUT',dict(i=i,arm=arm,first=first,decision=result,trace=source.history,
                 readings=source.payload,latency=duration,wall=max(x['seconds'] for x in measures),
                 sampled=sum(x['sampled'] for x in measures),steps=list(map(max,zip(*(x['steps'] for x in measures))))))
    Path('/tmp/exit').touch()
    print('COMPLETE',len(arms),flush=True)

if __name__=='__main__': main()
