"""Equal coverage control with measured preparation delay matched within pairs."""
from collections import Counter
from statistics import median
import json
from runs.q24.audit import data,run,cases

def timing_only(rows):
    # A same-rank preparation contrast. Deliberately withhold observer provenance.
    by={(r['rank'],r['tick']):r for r in rows}
    gap=median(by[1,i]['ar_ms']-by[0,i]['ar_ms'] for i in range(6))
    late=int(gap<0)
    phases=tuple(k for k in ('fetch','compute','dispatch')
                 if median(by[late,i][k+'_ms']-by[1-late,i][k+'_ms'] for i in range(6))>=25)
    return abs(gap),late,phases

def audit():
    c=Counter()
    for k in (0,1):
        for stages in cases:
            clean=data(k,stages)
            injected=[dict(r,observer_ms=90. if r['rank']==k else 0.) for r in clean]
            assert timing_only(clean)==timing_only(injected)==(90.,k,stages)
            for observer,rows in enumerate((clean,injected)):
                d=run(rows,'full')
                issued=d['level']=='verified'
                assert issued==(not observer)
                if issued:
                    assert d['answer']['late']==k and tuple(d['answer']['stages'])==stages
                c.update(n=1,issued=issued,unsafe=issued and observer)
            # One issued per pair, score tie. Uniform tie break independently of input order.
            c['control_expected_unsafe']+=.5
    return dict(c,control_expected_risk=c['control_expected_unsafe']/c['issued'])
if __name__=='__main__':print(json.dumps(audit(),sort_keys=True))
