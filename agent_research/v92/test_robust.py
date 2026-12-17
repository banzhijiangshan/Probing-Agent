from . import test_mechanism
from .robust import Investigator

class Robust(test_mechanism.Mechanism):
    def setUp(self):
        super().setUp()
        self.agent=Investigator(self.profile,scope='job')

    def test_alternating(self):
        for i in range(14):
            self.agent.observe([dict(action='fused',status='ok' if i%2 else 'timeout')])
        self.assertEqual(self.agent.plan(**self.opts)['prediction']['regime'],'reversal')

    def test_quiet_cannot_erase_missing(self):
        for _ in range(12):
            self.agent.observe([dict(action='retain',status='unavailable')])
        self.agent.observe([dict(action='fused',status='partial')])
        self.assertEqual(self.agent.plan(**self.opts)['prediction']['regime'],'uncertain')
