import unittest
from agent_research.calibration import AuditWindow

class AuditTests(unittest.TestCase):
    def test_forget(self):
        w=AuditWindow(32)
        x=dict(phases='timeout',submit='timeout',peer='ok',sample='ok')
        for _ in range(32): w.observe(x)
        frozen=w.snapshot()
        for _ in range(32): w.observe(dict(x,submit='ok'))
        query=lambda p:p.availability.p('submit',dict(phases='timeout'))
        self.assertLess(query(frozen),.05)
        self.assertGreater(query(w.snapshot()),.95)

    def test_reject_partial_history(self):
        w=AuditWindow()
        for row in ({'submit':'ok'},dict(phases='unknown',submit='ok',sample='ok',peer='ok'),
                     dict(phases='ok',submit='ok',sample='ok',peer='ok',label='dispatch')):
            with self.assertRaises(ValueError):w.observe(row)
        self.assertEqual(len(w),0)
        with self.assertRaises(ValueError):AuditWindow(0)
