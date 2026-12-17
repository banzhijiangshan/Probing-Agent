import unittest
from benchmark import STATE,CAPTURES,CONF
from benchmark.datasets import windows
from benchmark.environments import Episode
from benchmark.observation_masks import MASKS
from benchmark.evaluation.truth import labels
from benchmark.evaluation.grade import audit
from agent.agent import begin,step
from agent.planner.planner import ask
from agent.config import digest


class TestIntegration(unittest.TestCase):
    @unittest.skipUnless(all((STATE/("bench-"+n)).is_dir() for n in
                             ("1797217202335807046","1797217123990317129","1797217744821302637")),
                         "external historical benchmark archives not installed")
    def test_legacy(self):
        for name,n in [("1797217202335807046",1120),("1797217123990317129",224),("1797217744821302637",112)]:
            self.assertEqual(len(audit(STATE/("bench-"+name))[1]),n)

    def test_blind(self):
        prompts=set()
        for name in CONF["captures"]:
            data=windows(CAPTURES/name)
            for t,cause in labels(CAPTURES/name).items():
                if cause=="healthy":
                    continue
                for m in list(MASKS)[1:]:
                    ep=Episode(data[t],m)
                    prompts.add(digest(ask(begin(ep.initial,source="replay"))))
        self.assertEqual(len(prompts),1)

    def test_scenarios(self):
        for name in CONF["captures"]:
            data=windows(CAPTURES/name)
            for t,cause in labels(CAPTURES/name).items():
                if cause=="healthy":
                    continue
                for m in ("O02","O04","O05","O06"):
                    ep=Episode(data[t],m)
                    s=begin(ep.initial,source="replay")
                    for a in ("phases","sample",cause):
                        step(s,ep.step,manual=a)
                    self.assertEqual(s["remaining"],1)
                    self.assertEqual(s["result"]["verified"],cause if m=="O04" else "abstain")
