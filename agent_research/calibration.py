"""Refit between investigations using complete, outcome-independent audit windows."""
from collections import deque
from threading import Lock
from .v2.plan import Planner, Availability, TOOLS

STATUS=frozenset(('ok','timeout','error','stale','rank_unreachable','partial','unavailable','masked'))


class AuditWindow:
    def __init__(self,limit=512):
        if type(limit)!=int or limit<1:
            raise ValueError('expected a positive audit count')
        self._rows=deque(maxlen=limit)
        self._lock=Lock()
        self._planner=None

    def __len__(self):
        with self._lock:
            return len(self._rows)

    def observe(self,record):
        row=dict(record)
        if set(row)!=set(TOOLS) or any(v not in STATUS for v in row.values()):
            raise ValueError('supply only statuses for all four tools, no untried actions')
        with self._lock:
            self._rows.append(row)
            self._planner=None

    def snapshot(self):
        with self._lock:
            if self._planner is None:
                self._planner=Planner(Availability(self._rows))
            return self._planner
