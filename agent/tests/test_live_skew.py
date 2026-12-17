"""Regression for asynchronous cluster reads during continuous training."""
from unittest import TestCase
from agent.planner.investigator import investigate
from agent.tools.signals import LiveSignals
from agent.tests.test_investigation import sample
from agent.verifier.completeness import Incomplete

class Moving(LiveSignals):
    def __init__(self,permanent=False,partial=False):
        self.permanent,self.partial=permanent,partial
        self.calls=0
        self.expected=2
    def check(self): pass
    def now(self): return 110
    def read(self,action):
        if action!='steps': return []
        self.calls+=1
        if self.partial: raise Incomplete("partial or truncated")
        rows=sample()['steps']
        return rows[:-1] if self.permanent or self.calls==1 else rows

class Alignment(TestCase):
    def test_retry_charged(self):
        s=investigate(Moving())
        self.assertEqual(s['result']['verified'],'healthy')
        self.assertEqual(s['events'][1]['action'],'steps')
        self.assertEqual(s['events'][0]['observation']['status'],'unaligned steps')
        self.assertEqual(s['remaining'],s['budget']-len(s['events']))
        self.assertNotIn('steps',s['result']['missing'])

    def test_incomplete_still_abstains(self):
        for obs,n,b in [(Moving(True),2,6),(Moving(),1,1),(Moving(partial=True),1,6)]:
            s=investigate(obs,budget=b)
            self.assertEqual(s['result']['verified'],'abstain')
            self.assertEqual(obs.calls,n)

    def test_both_peers_progress_with_different_latest_steps(self):
        class Progress(Moving):
            def read(self,action):
                rows=super().read(action)
                if action=='steps' and self.calls==1:
                    for row in rows: row['iteration']+=2
                if action=='steps' and self.calls==2:
                    for row in rows: row['iteration']+=5
                    rows.pop()
                return rows
        s=investigate(Progress())
        self.assertEqual(s['result']['verified'],'healthy')
        self.assertEqual(s['events'][1]['through'],13)
        self.assertEqual(s['findings'][0]['metrics']['end'],13)
