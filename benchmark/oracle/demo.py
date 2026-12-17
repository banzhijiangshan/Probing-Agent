"""Inspect one archived two-rank investigation. Does not fetch ground truth."""
import argparse
import json
from agent_research import Investigator
from .. import CAPTURES,CONF
from ..datasets import windows,TRIALS
from ..environments import Episode
from ..observation_masks import MASKS


def investigate(trial,mask,budget):
    data=windows(CAPTURES/CONF['captures'][-1])
    ep=Episode(data[trial],mask,budget)
    return Investigator().run(ep.initial,ep.step,budget)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial',type=int,choices=TRIALS,default=4)
    parser.add_argument('--mask',choices=MASKS,default='O04')
    parser.add_argument('--budget',type=int,choices=range(8),default=6)
    args=parser.parse_args()
    print(json.dumps(investigate(**vars(args)),indent=2))
