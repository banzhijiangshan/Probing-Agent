"""Independent schedule, pilot-free blind evaluation and isolated post-run scoring."""
from pathlib import Path
from collections import defaultdict
from statistics import median,mean
from agent_research.v6.policy import ORDERS
import json, os, random, secrets, sys

ROOT = Path('runs/q11')
ARMS = ('base','v5',*ORDERS)


def draw(seed,blocks=12):
    rng = random.Random(seed)
    cases,public,channel = [],[],[]
    stages = [[],['fetch'],['dispatch'],['compute'],['fetch','compute'],
              ['dispatch','fetch'],['compute','dispatch'],['compute','dispatch','fetch']]
    mechanisms = [i%6 for i in range(blocks)]
    budgets = [(.75,350.),(.75,2300.),(1.5,350.),(1.5,2300.),(2.5,350.),(2.5,2300.)]
    grid = [budgets[i%6] for i in range(blocks)]
    rng.shuffle(grid)
    rng.shuffle(mechanisms)
    for block in range(blocks):
        role = rng.randrange(2)
        stage = rng.choice(stages)
        stress = mechanisms[block]
        masks = rng.choice([[],['submit'],['phases'],['phases','submit']])
        case = dict(block=block,stages=stage,rank=role,ms=rng.randint(42,60),
                    traffic=rng.choice([0,68]) if len(stage)<2 else 0,
                    missing=masks if stress in (2,3,4) else [],transient=stress==3,
                    probe_direct=stress==5,probe_sample=stress==4)
        if stress==2 and stage:
            case['changed'] = [rng.choice([s for s in ('compute','fetch','dispatch') if [s]!=stage])]
        limits = dict(max_loss=grid[block][0],deadline_ms=grid[block][1],
                      arm_ms=rng.choice([18.,80.]),timer_ms=rng.choice([5.,25.,100.]),step_ms=60.)
        order = list(ARMS)
        rng.shuffle(order)
        for arm in order:
            public.append(dict(policy=arm,limits=limits))
            cases.append(case)
            channel.append('lost' if stress==1 else 'ok')
    return dict(plan=cases,arms=public,channel=channel)


def prepare(name):
    import hashlib
    if name not in ('blinda','blindb','blindc','pilotdry'):
        raise ValueError('unknown cohort')
    dest = ROOT/name
    dest.mkdir()
    pilot = name=='pilotdry'
    seed = 1729 if pilot else secrets.randbits(63)
    data = dict(draw(seed,1 if pilot else 12),seed=seed)
    if pilot:
        for t in data['plan']:
            t.update(stages=['fetch'],rank=1,traffic=0,missing=['phases','submit'])
        for a in data['arms']:
            a['limits'].update(max_loss=2.5,deadline_ms=2300.,arm_ms=180.,timer_ms=160.)
    for key,value in data.items():
        f = dest/(key+'.json')
        f.write_text(json.dumps(value,sort_keys=True))
        f.chmod(0o400)
    with (dest/'manifest.sha256').open('x') as out:
        for p in sorted(dest.glob('*.json')):
            out.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n')


def evidence_margin(d):
    """Outcome-free ordering, never interpret as a calibrated probability."""
    if d['level']!='verified':
        return -1.
    votes = d['snapshot']
    stages = [s for s in d['answer']['stages'] if s in votes]
    if not stages or not d['wait_gap_ms']:
        return 0.
    err = [abs(sum(votes[s]['delta_ms'][t] for s in stages)-g)/max(10.,.15*g)
           for t,g in enumerate(d['wait_gap_ms'])]
    return round(1-median(err),4)


def matched(rows):
    """Common coverage per budget stratum. Average over ties at the threshold."""
    issued = {k:[x for x in group if x['issued']] for k,group in rows.items()}
    n = min(len(v) for v in issued.values())
    out = dict(n=n,coverage=n/len(next(iter(rows.values()))),risk={})
    for k,items in issued.items():
        if not n:
            out['risk'][k] = None
            continue
        threshold = sorted((x['margin'] for x in items),reverse=True)[n-1]
        head = [x for x in items if x['margin']>threshold]
        tied = [x for x in items if x['margin']==threshold]
        errors = sum(not x['correct'] for x in head)+(n-len(head))*mean(not x['correct'] for x in tied)
        out['risk'][k] = errors/n
    return out


def quality(rows):
    strict = [x for x in rows if x['issued']]
    return dict(n=len(rows),coverage=len(strict)/len(rows),
                risk=sum(not x['correct'] for x in strict)/len(strict) if strict else None,
                exact=sum(x['issued'] and x['correct'] for x in rows),
                partial=sum(x['partial'] for x in rows),
                unsafe=sum(x['tainted'] and x['issued'] for x in rows),
                reversed=sum(x['reversed'] for x in rows),
                over=sum(x['over'] for x in rows),late=sum(x['late'] for x in rows),
                median_loss=median(x['loss'] for x in rows),mean_loss=mean(x['loss'] for x in rows),
                median_ms=median(x['latency'] for x in rows),
                sampled=sum(x['sampled'] for x in rows),
                retained=sum(x['retained'] for x in rows))


def score(data,runs):
    arms,cases = data['arms'],data['plan']
    if not runs or len(runs)!=len(arms) or len(cases)!=len(arms) or len(arms)%len(ARMS):
        raise ValueError('incomplete run')
    by = defaultdict(list)
    for start in range(0,len(runs),len(ARMS)):
        group = range(start,start+len(ARMS))
        if ({arms[i]['policy'] for i in group}!=set(ARMS) or any(
                arms[i]['limits']!=arms[start]['limits'] or cases[i]!=cases[start] or
                runs[i]['i']!=i or runs[i]['arm']!=arms[i] or not runs[i]['wall']>0 for i in group)):
            raise ValueError('unpaired block')
        t = cases[start]
        target = set(t['stages'])
        if t['traffic']:target.add('collective')
        rank = t['rank'] if t['stages'] else None
        base = next(runs[i]['wall'] for i in group if arms[i]['policy']=='base')
        for i in group:
            name = arms[i]['policy']
            if name=='base':continue
            r = runs[i]
            d = r['decision']
            a = d['answer']
            loss = 100*(1-base/r['wall'])
            limits = arms[i]['limits']
            # Never treat an observation made under known intervention as clean proof.
            tainted = r['exposure'][0]>0
            correct = set(a['stages'])==(target or {'healthy'}) and a['late']==rank and not tainted
            by[name].append(dict(block=t['block'],issued=d['level']=='verified',correct=correct,
                margin=evidence_margin(d),tainted=tainted,partial=d['level']=='partial',late=d['elapsed_ms']>=limits['deadline_ms'],
                reversed=rank is not None and a['late']==1-rank,over=loss>limits['max_loss'],
                sampled=bool(r['sampled']),retained=d.get('retention',{}).get('used',False),
                loss=loss,latency=d['elapsed_ms'],budget=limits['max_loss'],deadline=limits['deadline_ms']))
    strata = {(x['budget'],x['deadline']) for x in by['adaptive']}
    equal = {str(key):matched({k:[x for x in rows if (x['budget'],x['deadline'])==key]
                              for k,rows in by.items()}) for key in sorted(strata)}
    return dict(stats={k:quality(v) for k,v in by.items()},matched=equal,records=by)


def stamp(name):
    import hashlib
    return 'MANIFEST '+hashlib.sha256((ROOT/name/'manifest.sha256').read_bytes()+
                (ROOT/'comparison.sha256').read_bytes()).hexdigest()


def grade(name,log):
    lines = Path(log).read_text().splitlines()
    data = {k:json.loads((ROOT/name/(k+'.json')).read_text()) for k in ('arms','plan')}
    runs = [json.loads(x[4:]) for x in lines if x.startswith('DEC ')]
    proof = [x.split() for x in lines if x.startswith('PROOF ')]
    if stamp(name) not in lines:
        raise ValueError('unexpected job manifest')
    expected = (ROOT/name/'manifest.sha256').read_text().splitlines()
    import hashlib
    for line in expected:
        digest, filename = line.split('  ',1)
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest()!=digest:
            raise ValueError('task changed')
    if (sorted(int(p[1]) for p in proof)!=[0,1] or f'COMPLETE {len(runs)}' not in lines
            or any(int(p[2])!=16*(len(runs)+1) or float(p[4])>=1e-5 or float(p[5])<=0
                   or p[6]!='hccl' for p in proof)):
        raise ValueError('unconfirmed training')
    if any(len(r['steps'])!=16 or len(r['exposure'])!=2 for r in runs):
        raise ValueError('missing measurements')
    result = score(data,runs)
    with (ROOT/name/'results.json').open('x') as f:
        json.dump(result,f,indent=1)


def live():
    from agent_next import Live
    from agent_research.v5 import Investigator as Previous
    from agent_research.v6 import Investigator
    from agent_research.v6.live import Source
    from agent_research.v6.retention import Store
    from benchmark.inquiry.capture import wait,read,emit
    from benchmark.dynamic.capture import Source as Sampler

    dest = ROOT/os.environ['MODE']
    print(stamp(os.environ['MODE']),flush=True)
    arms = json.loads((dest/'arms.json').read_text())
    transport = json.loads((dest/'channel.json').read_text())

    class Delivery(Source):
        def __call__(self,a):
            result = super().__call__(a)
            if a in ('phases','submit','fused') and transport[self.segment//2-1]=='lost':
                raise TimeoutError('controlled read failure')
            return result

    scope = os.environ['JOB_SCOPE']
    store = Store('/dev/shm',scope)
    profile = json.loads(Path('runs/q9/profile.json').read_text())
    engines = {k:Investigator(profile,scope=scope,policy=k) for k in ORDERS}
    engines['v5'] = Previous(profile)
    wait(0)
    with Live(os.environ['PROBING_MCP_URL'],2) as obs:
        obs.check()
        Path('/tmp/go1').touch()
        wait(1)
        ref = read(obs.client,1,'ar_ms')
        emit('REF',ref)
        for i,arm in enumerate(arms):
            cut = 2*(i+1)
            name,opts = arm['policy'],arm['limits']
            obs.check()
            Path(f'/tmp/go{cut}').touch()
            wait(cut)
            sampler = Sampler(obs.client,cut,opts)
            src = Delivery(obs.client,cut,sampler=sampler,root='/dev/shm',scope=scope)
            src.start = sampler.start
            extra = {} if name=='v5' else {'store':store}
            result = None if name=='base' else engines[name].run(ref,src,segment=cut,**opts,**extra)
            wait(cut+1)
            obs.check()
            timings = [json.loads(Path(f'/tmp/duration{cut+1}.{k}').read_text()) for k in (0,1)]
            emit('DEC',dict(i=i,arm=arm,decision=result,sampled=sum(x['sampled'] for x in timings),
                 exposure=[max(src.exposure(s).values()) for s in (cut,cut+1)],
                 steps=[max(t) for t in zip(*(x['steps'] for x in timings))],
                 wall=max(x['seconds'] for x in timings)))
    Path('/tmp/exit').touch()
    print('COMPLETE',len(arms),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='grade':grade(sys.argv[2],sys.argv[3])
    elif sys.argv[1].isdigit():live()
    else:raise ValueError('expected prepare or grade')
