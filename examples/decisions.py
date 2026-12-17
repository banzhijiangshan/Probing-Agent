"""Use synthetic SQL replies to show how evidence changes a V12 verdict."""
import json
import time
from agent_research.v12 import OnDemand


class Replay:
    expected = 2

    def __init__(self, hide=False, exposed=False):
        self.client = self
        self.hide, self.exposed = hide, exposed

    def check(self):
        # Membership is fixed in this fixture. Live.check() uses Probing.
        pass

    def call(self, method, **params):
        assert method == "cluster_query" and params["cluster"]
        rows = []
        for segment in (1, 2):
            for rank in (0, 1):
                slow = segment == 2 and rank == 1
                for tick in range(6):
                    rows.append(dict(
                        _rank=rank, rank=rank, segment=segment, job_scope="demo",
                        tick=tick, captured=int(time.time()),
                        ar_ms=81 if segment == 2 and rank == 0 else 1,
                        observer_ms=15 if self.exposed and segment == 2 else 0,
                        fetch_ms=-1 if self.hide and segment == 2 else (82 if slow else 2),
                        compute_ms=3, dispatch_ms=1,
                    ))
        return dict(meta=dict(nodes_queried=2, partial=False), dataframe=dict(rows=rows))


for case, replay in [("full", Replay()), ("missing", Replay(hide=True)),
                     ("exposed", Replay(exposed=True))]:
    # No directory is authorized for live stack capture in this example.
    decision = OnDemand(replay, "demo").diagnose(reference=1, segment=2)
    print(json.dumps(dict(case=case, level=decision["level"], reason=decision["reason"],
                          answer=decision["answer"], burst=decision["burst"]["status"])))
