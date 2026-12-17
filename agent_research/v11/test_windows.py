import time
import unittest
from agent.verifier.completeness import Incomplete
from ..v8.sql import Contaminated
from .windows import read_windows


class Job:
    expected = 2

    def __init__(self):
        self.client = self
        self.events = []
        self.rows = [dict(rank=r, _rank=r, tick=t, segment=s, job_scope='A',
                          captured=int(time.time()), ar_ms=1., observer_ms=0.,
                          fetch_ms=2., compute_ms=3., dispatch_ms=1.)
                     for r in (1, 0) for t in range(6) for s in (7, 2)]
        self.reply = dict(meta=dict(nodes_queried=2, partial=False), dataframe=dict(rows=self.rows))

    def check(self):
        self.events.append('check')

    def call(self, method, **opts):
        self.events.append((method, opts))
        return self.reply


class TestWindows(unittest.TestCase):
    def test_one_fanout(self):
        job = Job()
        data = read_windows(job, 'A', [7, 2, 7])
        self.assertEqual(list(data), [7, 2])
        self.assertEqual(data[7], job.rows[::2])
        check, (method, opts) = job.events
        self.assertEqual((check, method, opts['limit'], opts['cluster']), ('check', 'cluster_query', 25, True))
        self.assertIn('WHERE segment IN (7,2)', opts['sql'])

    def test_bounds(self):
        job = Job()
        for ids in ([], [0], [True], [1.0], ['2);'], range(1, 18), [2**63]):
            with self.assertRaises(ValueError):
                read_windows(job, 'A', ids)
        job.expected = 3
        with self.assertRaises(ValueError):
            read_windows(job, 'A', [2, 7])
        self.assertFalse(job.events)

    def test_reject_partial(self):
        for change in (dict(nodes_queried=1), dict(partial=True), dict(nodes_failed=1),
                       dict(peer_batches_dropped=1)):
            job = Job()
            job.reply['meta'].update(change)
            with self.assertRaises(Incomplete):
                read_windows(job, 'A', [7, 2])
        job = Job()
        job.rows[-1] = job.rows[1]
        with self.assertRaises(Incomplete):
            read_windows(job, 'A', [7, 2])
        job.rows.pop()
        with self.assertRaises(Incomplete):
            read_windows(job, 'A', [7, 2])

    def test_bad_receipt_in_either_window(self):
        for key, val in [('_rank', 0), ('segment', 3), ('job_scope', 'B'), ('rank', True),
                         ('captured', 0), ('captured', int(time.time())+5), ('ar_ms', float('nan')),
                         ('observer_ms', -1), ('tick', 7)]:
            job = Job()
            job.rows[1][key] = val
            with self.assertRaises(Incomplete, msg=key):
                read_windows(job, 'A', [7, 2])
        job = Job()
        job.rows[0]['observer_ms'] = 1.
        with self.assertRaises(Contaminated):
            read_windows(job, 'A', [7, 2])
