"""Read only public Probing SQL. Signal support is opt-in and job-specific."""
from time import time, monotonic
from agent.verifier.completeness import complete, Incomplete
from .evidence import FIELDS, index, valid


class ProbingSource:
    def __init__(self, client, segment, *, sampler=None, max_age_s=60):
        if type(segment) is not int or segment<1 or not valid(max_age_s):
            raise ValueError('invalid segment or age')
        self.client, self.segment = client, segment
        self.sampler = sampler
        self.actions = set(FIELDS) | ({'sample'} if sampler else set())
        self.max_age_s = max_age_s
        self.start = monotonic()

    def elapsed(self):
        return 1000*(monotonic()-self.start)

    def __call__(self, action):
        if action in ('arm','cancel','collect'):
            if not self.sampler:
                return 'unavailable', []
            return self.sampler(action)
        fields = [s+'_ms' for s in FIELDS[action]]
        columns = ','.join(['rank','segment','tick','captured','ar_ms','wall_ms']+fields)
        sql = f'SELECT {columns} FROM python.investigate_steps WHERE segment={self.segment}'
        r = self.client.call('cluster_query', sql=sql, cluster=True, limit=40)
        complete(r)
        if r['meta']['nodes_queried']!=2 or r['meta']['partial'] is not False:
            raise Incomplete('expected both ranks')
        rows = r['dataframe']['rows']
        index(rows, self.segment)
        now = time()
        if any(x['_rank']!=x['rank'] or not -1<=now-x['captured']<=self.max_age_s for x in rows):
            raise Incomplete('stale or incorrect membership')
        missing = any(not valid(x.get(f)) for f in fields for x in rows)
        return ('partial' if missing else 'ok'), rows
