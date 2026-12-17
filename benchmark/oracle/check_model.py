"""Replay each model decision using only cached NPU replies. Fail on new prompts."""
import json
from pathlib import Path
from benchmark import CONF,CAPTURES
from benchmark.datasets import windows
from benchmark.environments import Episode
from agent_research import Investigator
from agent_research.model import QwenPolicy


def verify(dest):
    replies=json.loads((dest/'calls.json').read_text())
    policy=QwenPolicy(lambda q:replies[q['prompt']])
    data={r:windows(CAPTURES/r) for r in CONF['captures']}
    n=0
    with (dest/'traces.jsonl').open() as stream:
        for x in map(json.loads,stream):
            ep=Episode(data[x['run']][x['t']],x['mask'],x['budget'])
            s=Investigator('model',adviser=policy).run(ep.initial,ep.step,x['budget'])
            old=x['state']
            # Selection utilities of the heuristic are not inputs to the model.
            assert s['answer']==old['answer'] and s['cost']==old['cost']
            assert s['status']==old['status'] and s['reason']==old['reason']
            assert [e['action'] for e in s['events']]==[e['action'] for e in old['events']]
            n+=1
    assert policy.cache==replies
    print('model decisions reproduced:',n,'unique prompts:',len(replies))

if __name__=='__main__':
    verify(Path('runs/q6/model'))
