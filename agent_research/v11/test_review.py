import unittest
from agent.verifier.completeness import Incomplete
from .test_windows import Job
from .review import review


class Review(unittest.TestCase):
    def test_combined_and_conflict(self):
        job = Job()
        for row in job.rows[::2]:
            if row['rank'] == 0:
                row.update(fetch_ms=42., compute_ms=43.)
            else:
                row.update(ar_ms=81.)
        d = review(job, 'A', reference=2, segments=[7])[7]
        self.assertEqual(d['level'], 'verified')
        self.assertEqual(d['answer']['stages'], ['fetch', 'compute'])
        self.assertEqual((d['answer']['late'], d['answer']['waiter']), (0, 1))
        self.assertEqual(len(job.events), 2)
        job.rows[0]['ar_ms'] = 140.
        d = review(job, 'A', reference=2, segments=[7])[7]
        self.assertEqual(d['level'], 'unknown')
        self.assertFalse(d['answer']['stages'])

    def test_bad_reference_and_missing_details(self):
        job = Job()
        with self.assertRaises(ValueError):
            review(job, 'A', reference=7, segments=[2])
        job.rows[0].pop('compute_ms')
        self.assertNotEqual(review(job, 'A', reference=2, segments=[7])[7]['level'], 'verified')
        for row in job.rows[1::2]:
            row['ar_ms'] = 32.
        with self.assertRaises(Incomplete):
            review(job, 'A', reference=2, segments=[7])
