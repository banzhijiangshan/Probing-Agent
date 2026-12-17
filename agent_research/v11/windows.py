"""Batch explicit, already closed Probing windows for the paired rank verifier."""
from time import time
from agent.verifier.completeness import Incomplete, complete
from ..v5.evidence import index, valid
from ..v8.sql import Contaminated

COLUMNS = 'rank,segment,tick,captured,ar_ms,observer_ms,job_scope,fetch_ms,compute_ms,dispatch_ms'


def read_windows(live, scope, segments, *, age=60.):
    """One membership check and one fan-out. Never reuse evidence between calls."""
    if live.expected != 2 or not isinstance(scope, str) or not scope or not valid(age):
        raise ValueError('invalid paired job or freshness limit')
    windows = {}
    for s in segments:
        if type(s) is not int or not 1 <= s < 2**63:
            raise ValueError('invalid segment')
        windows.setdefault(s, [])
        if len(windows) > 16:
            raise ValueError('at most 16 distinct windows')
    if not windows:
        raise ValueError('empty selection')
    ids = ','.join(map(str, windows))
    sql = f'SELECT {COLUMNS} FROM python.investigate_steps WHERE segment IN ({ids})'
    live.check()
    n = 12 * len(windows)
    reply = live.client.call('cluster_query', sql=sql, cluster=True, limit=n + 1)
    try:
        complete(reply)
        meta = reply['meta']
        rows = reply['dataframe']['rows']
        if meta['nodes_queried'] != 2 or meta['partial'] is not False or len(rows) != n:
            raise Incomplete('incomplete batch')
        now = time()
        for row in rows:
            if (row['job_scope'] != scope or type(row['_rank']) is not int
                    or row['rank'] != row['_rank'] or not -1 <= now - row['captured'] <= age
                    or not valid(row['observer_ms'])):
                raise Incomplete('stale window or bad receipt')
            if row['observer_ms'] > 0:
                raise Contaminated('observer exposure')
            windows[row['segment']].append(row)
        for segment, group in windows.items():
            index(group, segment)
    except Incomplete:
        raise
    except (AttributeError, KeyError, IndexError, ValueError, TypeError, OverflowError) as error:
        raise Incomplete('malformed distributed evidence') from error
    return windows
