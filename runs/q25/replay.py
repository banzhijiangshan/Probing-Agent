"""End-to-end finite replay. Policy receives only the selected observations."""
import json,random,multiprocessing
from collections import Counter,defaultdict
from pathlib import Path
from agent_research.v10 import Investigator as Old,investigate as bundled
from agent_research.v10.branch import Investigator,Resident,investigate
from runs.q24.audit import profile,opts,data,cases

ARMS=('soft','hard','filter','retain','fused','bundled')

class Step(Resident):
    def read(self,kind):
        self.requests+=1
        self.ms+=8.
        if kind=='fused' and self.loss:
            raise TimeoutError()
        self.anchor=self.rows if kind=='fused' else self.summary
        return self.anchor

    def elapsed(self):
        return self.ms

class Slot:
    scope='job'
    def pin(self,segment,clock,by):
        self.step.ms+=.5
        return ('unavailable',0) if self.loss else ('ok',512)
    def recover(self,segment,anchor):
        return self.step.rows
    def release(self):pass

def simulate(seed):
    rng=random.Random(seed)
    c=defaultdict(Counter)
    for noisy in (False,True):
        for repeat in range(2):
            engines={k:Old(profile,scope='job') if k=='bundled' else
                     Investigator(profile,scope='job',routing=k) for k in ARMS}
            modes=['persistent','random','reversal']*2
            rng.shuffle(modes)
            seg=1
            for m in modes:
                t=rng.randint(1,2)
                skew=rng.choice([1,2])
                for i in range(20):
                    seg+=1
                    if m=='random':t=rng.choice([0,1,2,skew] if noisy else [0,1,2])
                    elif m=='reversal' and (not noisy or rng.random()<.89):t=3-t
                    elif m=='persistent' and (rng.random()<.13 if noisy else i==10):t=3-t
                    state=3 if noisy and rng.random()<.04 else t
                    cfg=dict(opts,max_loss=rng.choice([.65,.75]))
                    stages,late=rng.choice(cases),rng.randrange(2)
                    rows=data(late,stages)
                    for row in rows:row['segment']=seg
                    ref=[dict(r,segment=1,ar_ms=1.) for r in rows]
                    summary=[{k:v for k,v in r.items() if k not in ('fetch_ms','compute_ms','dispatch_ms')} for r in rows]
                    for k,a in engines.items():
                        plan=a.plan(**cfg)
                        src=Step(None,'job',seg)
                        src.ms,src.loss,src.rows,src.summary=0.,state in (1,3),rows,summary
                        slot=Slot()
                        slot.loss,slot.step=state in (2,3),src
                        run=bundled if k=='bundled' else investigate
                        d=run(a,src,ref,plan=plan,store=None if plan['mode']=='single' else slot,**cfg)
                        assert d['spent_pct']<=cfg['max_loss']+1.e-10
                        if k!='bundled':
                            bill=sum(3.906 if e['action']=='fused' else 2.874 for e in d['events'])/9.6
                            assert abs(d['spent_pct']-bill)<1e-8
                        issued=d['level']=='verified'
                        assert not issued or (d['answer']['late']==late and set(d['answer']['stages'])==set(stages))
                        for group in ('all','noisy' if noisy else 'clean',str(cfg['max_loss']),m,
                                      'early' if i<6 else 'later'):
                            v=c[group]
                            v['n']+=k=='soft'
                            v[k]+=issued
                            v[k+'_actions']+=len(d['events'])
                            v[k+'_cost']+=d['spent_pct']
                            v[k+'_rescue']+=issued and d['events'][0]['status']=='unavailable'
    return dict(c)

def score(batch):
    result={}
    rng=random.Random(47221)
    for g in sorted(batch[0]):
        c=sum((b[g] for b in batch),Counter())
        out=result[g]=dict(c)
        for k in ARMS[1:]:
            pairs=[(b[g]['n'],b[g]['soft']-b[g][k]) for b in batch]
            samples=[]
            for _ in range(2000):
                n,h=map(sum,zip(*rng.choices(pairs,k=len(pairs))))
                samples.append(100*h/n)
            out['vs_'+k]=[round(sorted(samples)[i],3) for i in (49,1949)]
    return result
if __name__=='__main__':
    seed=int(Path('runs/q25/seed').read_text())
    with multiprocessing.Pool(3) as pool:
        results=pool.map(simulate,range(seed,seed+48))
    print(json.dumps(score(results),sort_keys=True,indent=1))
