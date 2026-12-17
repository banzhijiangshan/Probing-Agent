"""External experiment schedule. No labels, seeds or indices passed into the agent."""
import random, json
from pathlib import Path

def plan(mode):
    if mode=='dev':
        return [['normal',0,0,128],['grow',0,16,128],['compute',1,0,128],
                ['cache',2,24,128],['block',3,0,128],['fetch',1,130,128]]
    if mode=='live':
        return [['normal',1,0,160],['grow',0,19,160],['fetch_hang',3,0,160],
                ['compute',1,0,160],['grow',2,23,160],['plateau',0,26,160]]
    if mode=='field':
        return [['normal',0,0,152],['grow',3,0,152],['fetch_hang',0,0,152],
                ['plateau',1,0,136],['checkpoint',2,0,136],['grow',1,0,136],
                ['traffic',0,0,136],['normal',3,0,136]]
    if mode=='confirm':
        rng=random.Random(591337)
        out=[[kind,r,amount, rng.choice([112,144,176])] for r in range(4) for kind,amount in [
             ('grow',17+r*3),(['checkpoint','compute','fetch_hang','compute'][r],0),
             ('traffic',2),('normal',0),('plateau',33+r),('spike',137+r)]]
        rng.shuffle(out)
        return out
    assert mode=='hold'
    rng=random.Random(9813721)
    out=[]
    for r in range(4):
        for kind,amount in [('grow',12+r),('grow',26+r),('grow',42+r),
                           ('compute',0),('fetch_hang',0),('checkpoint',0),
                           ('block',0),('fetch',116+13*r),('normal',0),('spike',110+r),
                           ('cache',25+r),('plateau',29+r)]:
            out.append([kind,r,amount,rng.choice([96,128,192,256])])
    rng.shuffle(out)
    return out

def truth(row):
    kind,r,_,_=row
    if kind in ('normal','spike','cache','plateau'):return 'healthy',[]
    if kind=='traffic':return 'communication',[0,1,2,3]
    if kind=='block':return 'collective_block',[0,1,2,3]
    if kind=='grow':return 'memory_growth',[r]
    if kind=='fetch':return 'dataloader',[r]
    return 'hang',[r]

if __name__=='__main__':
    for key in ['dev','hold','live','confirm']:
        print(json.dumps({key:plan(key)}))
