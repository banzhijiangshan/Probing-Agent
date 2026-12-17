import json
from benchmark import CONF,CAPTURES
from agent_research.bridge import window
from agent.tools.signals import Snapshot
from benchmark.datasets import windows
from benchmark.observation_masks import observe
n=0
for run in CONF['captures']:
    rows=json.loads((CAPTURES/run/'timings.json').read_text())
    for t,d in windows(CAPTURES/run).items():
        cut=[dict(r,iteration=r['tick']) for r in rows if r['trial']==t]
        s=Snapshot({'steps':cut},2,max(x['captured'] for x in cut))
        initial,read=window(s,sample_period_ms=2)
        i,actions=observe(d,'O01')
        assert initial==i and all(read(a)==v for a,v in actions.items())
        n+=1
print('matched all four actions and initial state in',n,'two-rank windows')
