"""One private producer slot per rank, one bounded copy per investigation."""
from pathlib import Path
from time import monotonic_ns
from math import ulp
import hashlib
import json
import os
from ..v5.evidence import STAGES, index, valid

KEYS = ('rank','segment','tick','captured','ar_ms')+tuple(s+'_ms' for s in STAGES)


class Store:
    def __init__(self, root, scope, *, max_bytes=8192, max_age_ms=2000.):
        if not scope or type(max_bytes)!=int or max_bytes<=0 or not valid(max_age_ms):
            raise ValueError('invalid retention settings')
        self.root, self.scope = Path(root), scope
        self.cap, self.age = max_bytes, max_age_ms
        self.release()

    def path(self, rank):
        return self.root/f'latest.{rank}'

    def publish(self, rank, segment, rows):
        """Publish only measured fields after source-side drops, in a job-private directory."""
        if rank not in (0,1) or len(rows)!=6:
            raise ValueError('invalid rank or length')
        payload = [self.scope,segment,monotonic_ns(),[{k:r[k] for k in KEYS} for r in rows]]
        raw = json.dumps(payload,separators=(',',':'),allow_nan=False).encode()
        if len(raw)>self.cap//2:
            raise ValueError('slot capacity exceeded')
        path = self.path(rank)
        tmp = path.with_suffix(f'.{rank}.new')
        tmp.write_bytes(raw)
        os.replace(tmp,path)

    def release(self):
        self.held = ()

    def pin(self, segment, clock, by):
        self.release()
        self.transport_delta = None
        if clock()>=by:
            return 'expired',0
        items = []
        try:
            for rank in (0,1):
                with self.path(rank).open('rb') as f:
                    raw = f.read(self.cap//2+1)
                if len(raw)>self.cap//2:
                    return 'capacity',0
                items.append(raw)
            if clock()>=by:
                return 'expired',0
            self.held = tuple(items)
            self.pinned_at = monotonic_ns()
            self.digest = hashlib.sha256(b''.join(items)).hexdigest()
            self.segment = segment
            return 'ok',sum(map(len,items))
        except OSError:
            return 'unavailable',0

    def recover(self, segment, anchor):
        if not self.held or self.segment!=segment:
            raise ValueError('missing pin')
        if hashlib.sha256(b''.join(self.held)).hexdigest()!=self.digest:
            raise ValueError('copy mismatch')
        rows = []
        for rank,raw in enumerate(self.held):
            scope,cut,at,batch = json.loads(raw)
            if (scope!=self.scope or cut!=segment or not 0<=self.pinned_at-at<=self.age*1e6
                    or len(batch)!=6 or any(r['rank']!=rank for r in batch)):
                raise ValueError('wrong owner or stale slot')
            rows.extend(batch)
        data = index(rows,segment)
        if anchor is not None:
            live = index(anchor,segment)
            if any(r['captured']!=live[k]['captured'] for k,r in data.items()):
                raise ValueError('capture identity')
            self.transport_delta = max(abs(r['ar_ms']-live[k]['ar_ms'])/ulp(float(r['ar_ms']))
                                       for k,r in data.items())
            # Preserve the exact public value after checking for round-trip conversion.
            if self.transport_delta>2:
                raise ValueError('measurement mismatch')
            for k,r in data.items():
                r['ar_ms'] = live[k]['ar_ms']
        return rows
