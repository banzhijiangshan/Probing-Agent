import unittest
from agent_research.readiness import Readiness

class ReadinessTests(unittest.TestCase):
    def test_ticket(self):
        r=Readiness()
        quick,slow=r.predict(8,37),r.predict(60,37)
        self.assertEqual(quick['band'],'late')
        self.assertEqual(slow['band'],'early')
        r.record(quick,'unavailable')
        self.assertLess(r.predict(8,37)['p'],r.predict(60,37)['p'])
        self.assertEqual(slow['p'],r.predict(60,37)['p'])
        with self.assertRaises(ValueError):r.record(quick,'not_called')

    def test_limits(self):
        r=Readiness()
        for ms in [-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):r.predict(ms,5)
