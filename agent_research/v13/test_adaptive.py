"""Behavior at the safety and measurement boundaries, without importing torch."""

import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent.verifier.completeness import Incomplete

from . import Adaptive, Limits, Worker
from .policy import choose, overhead
from .rates import private, publish, read


def timing(start=1, end=80, rate=0.05):
    for k in range(2):
        for i in range(start, end + 1):
            shadow = int(i % 5 == 0)
            sampled = int((i - 1) % round(1 / rate) == 0)
            yield {
                "_rank": k,
                "rank": k,
                "world_size": 2,
                "local_step": i,
                "is_shadow": shadow,
                "sampled": sampled,
                "step_duration_sec": 1 if shadow else 1.25 if sampled else 1.01,
                "sample_rate": rate,
            }


class Live:
    expected = 2

    def __init__(self):
        self.client = self
        self.rows = list(timing())
        self.calls = []
        self.partial = False
        self.spans = []

    def call(self, method, **args):
        assert method == "cluster_query" and args["cluster"]
        self.calls.append(args)
        rows = self.rows if "torch_step_timing" in args["sql"] else self.spans
        return {
            "meta": {"nodes_queried": 2, "partial": self.partial},
            "dataframe": {"rows": rows},
        }

    def check(self):
        pass


class Feedback(unittest.TestCase):
    def test_median_and_worst_rank(self):
        live = Live()
        live.rows[3]["step_duration_sec"] = 100.0
        stats = overhead(live, 80)
        self.assertAlmostEqual(stats[0]["dispatch_pct"], 1)
        self.assertAlmostEqual(stats[0]["effective_pct"], 2.2)

        def pick(**kwargs):
            return choose(stats, Limits(**kwargs), need_modules=True)

        self.assertEqual(pick(), ("sample", 0.1))
        self.assertEqual(pick(overhead_pct=3.0), ("cost_limit", None))
        self.assertEqual(pick(peak_rate=0.05), ("cost_limit", None))
        stats[1]["effective_pct"] = 9
        self.assertEqual(pick(), ("backoff", 0.025))
        stats[1]["dispatch_pct"] = 8
        self.assertEqual(pick(), ("dispatch_high", None))

    def test_low_rate_expands_bounded_projection(self):
        live = Live()
        live.rows = list(timing(end=400, rate=0.01))
        stats = overhead(live, 400, 0.01)
        self.assertEqual(stats[1]["counts"]["sampled"], 4)
        self.assertEqual(live.calls[0]["limit"], 801)

    def test_partial_corrupt_and_stale(self):
        live = Live()
        live.partial = True
        with self.assertRaises(Incomplete):
            overhead(live, 80)
        live.partial = False
        with self.assertRaises(Incomplete):
            overhead(live, 81)
        for bad in (
            {"_rank": 2},
            {"sampled": 0},
            {"step_duration_sec": float("nan")},
            {"local_step": 2},
            {"world_size": 3},
        ):
            live.rows = list(timing())
            live.rows[0].update(bad)
            with self.assertRaises(Incomplete):
                overhead(live, 80)
        for kw in [
            {"peak_rate": 2},
            {"steps": True},
            {"cooldown_s": -1},
            {"ttl_ms": 0},
        ]:
            with self.assertRaises(ValueError):
                Limits(**kw)


def gap():
    return {
        "level": "rank",
        "reason": "source_missing",
        "segment": 2,
        "missing": ["compute"],
        "answer": {"late": 1, "waiter": 0, "stages": []},
        "wait_gap_ms": [52] * 6,
        "snapshot": {},
    }


class Probe:
    def __init__(self):
        self.count = 80
        self.state = {
            "rate": 0.05,
            "layer_rate": 0.4,
            "adaptive": False,
            "ready": True,
            "cycle": 78,
            "revision": 0,
            "shadow_normal": 4,
            "shadow_baseline": 1,
        }

    def sampling_state(self):
        return self.state.copy()

    @contextmanager
    def sampling_window(self, current, **options):
        assert current == self.state
        self.state.update(options)
        try:
            yield True
        finally:
            self.state.update(rate=current["rate"], layer_rate=current["layer_rate"])


class Controller(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.live = Live()
        self.limits = Limits(steps=30, total_steps=30, layer_cap=0.3)
        self.agent = Adaptive(
            self.live, "job", tmp.name, sampling=True, limits=self.limits
        )
        self.probes = [Probe(), Probe()]
        self.workers = []
        ext = SimpleNamespace(optimizer_probe=lambda x: x)
        with patch.dict(
            "sys.modules",
            {
                "probing.ext": SimpleNamespace(torch=ext),
                "probing": SimpleNamespace(step=None),
            },
        ):
            for k, p in enumerate(self.probes):
                w = Worker(tmp.name, "job", k, p, limits=self.limits)
                w.clock = lambda p=p: p.count
                w.seal(2)
                self.workers.append(w)

    def start(self):
        self.assertEqual(self.agent.escalate(gap())["status"], "sample")
        for w in self.workers:
            w.prepare(3)

    def test_stop_and_disabled_paths(self):
        for d in (
            dict(gap(), level="verified"),
            dict(gap(), reason="conflict"),
            dict(gap(), wait_gap_ms=[1] * 6),
        ):
            self.agent.escalate(d)
        self.assertFalse(self.live.calls)
        self.assertEqual(
            Adaptive(self.live, "job", self.path).escalate(gap())["status"], "disabled"
        )
        self.live.partial = True
        self.assertEqual(self.agent.escalate(gap())["status"], "unavailable")
        self.assertFalse((self.path / "rate-plan.json").exists())

    def test_existing_samples_avoid_sampling(self):
        self.live.spans = [
            {
                "rank": r,
                "_rank": r,
                "local_step": 79,
                "module": "Block",
                "seconds": 0.1 + r,
            }
            for r in (0, 1)
        ]
        self.assertEqual(self.agent.escalate(gap())["status"], "existing_modules")
        self.assertEqual(self.agent.remaining, 30)

    def test_high_cost_reduces_density(self):
        for row in self.live.rows:
            if row["sampled"]:
                row["step_duration_sec"] = 3.0
        r = self.agent.escalate(gap())
        self.assertEqual(
            (r["status"], r["rate"], r["layer_rate"]), ("backoff", 0.025, 0.2)
        )

    def test_deadline_and_budget(self):
        self.agent._deadline = time.monotonic() + 0.05
        self.assertEqual(self.agent.escalate(gap())["status"], "deadline")
        self.agent._deadline = None
        self.agent.remaining = 0
        self.assertEqual(self.agent.escalate(gap())["status"], "budget")

    def test_changed_job_and_native_owner(self):
        for rank in (0, 1):
            path = self.path / f"rate-{rank}.json"
            state = read(path)
            state["state"]["adaptive"] = True
            publish(path, state)
            status = self.agent.escalate(gap())["status"]
            self.assertEqual(status, "unavailable" if rank == 0 else "native_control")
        self.path.chmod(0o755)
        with self.assertRaises(PermissionError):
            private(self.path)

    def test_missing_peer(self):
        self.agent.escalate(gap())
        w = self.workers[0]
        w.prepare(3)
        with w.step():
            self.assertEqual(self.probes[0].state["rate"], 0.05)
        self.assertEqual(w.receipt["status"], "not_paired")
        self.assertEqual(self.agent.followup()["status"], "unconfirmed")
        self.assertEqual(self.agent.remaining, 0)

    def test_expiry(self):
        self.start()
        w = self.workers[0]
        w.plan["until"] = time.monotonic() - 1
        with w.step():
            self.assertEqual(self.probes[0].state["rate"], 0.05)
        self.assertEqual(w.receipt["status"], "expired")

    def test_user_update_and_interrupted_work(self):
        self.start()
        self.probes[0].state.update(revision=1, rate=0.15)
        with self.workers[0].step():
            self.assertEqual(self.probes[0].state["rate"], 0.15)
        self.assertEqual(self.workers[0].receipt["status"], "changed")
        with self.assertRaises(ArithmeticError), self.workers[1].step():
            raise ArithmeticError()
        self.assertEqual(self.probes[1].state["rate"], 0.05)
        self.assertIsNone(self.workers[1].plan)

    def run_window(self):
        self.start()
        self.assertEqual(self.agent.escalate(gap())["status"], "cooldown")
        for w, p in zip(self.workers, self.probes):
            for _ in range(30):
                with w.step():
                    self.assertEqual(
                        (p.state["rate"], p.state["layer_rate"]), (0.1, 0.3)
                    )
                    p.state["cycle"] += 1
                    p.count += 1
                self.assertEqual((p.state["rate"], p.state["layer_rate"]), (0.05, 0.4))
            self.assertGreater(w.seal(3), 0.0)
        self.live.rows = list(timing(81, 110, 0.1))
        self.live.spans = [
            {
                "rank": r,
                "_rank": r,
                "local_step": 80,
                "module": "Block",
                "seconds": 0.03 + r,
            }
            for r in (0, 1)
        ]

    def test_same_offset_receipts_and_post_cost(self):
        self.run_window()
        report = self.agent.followup()
        self.assertEqual(report["status"], "observed")
        self.assertTrue(report["restored"])
        self.assertEqual(report["sampled"], [81, 91, 101])
        self.assertEqual(report["spans"][0]["step"], 80)
        self.assertAlmostEqual(report["post_overhead"][1]["effective_pct"], 3.4)

    def test_realized_overrun_suspends_boost(self):
        self.run_window()
        for row in self.live.rows:
            if row["sampled"] and row["rank"]:
                row["step_duration_sec"] = 2
        self.agent.followup()
        self.assertEqual(self.agent.suspended, 190)

    def test_wrong_forward_coordinate_rejected(self):
        self.run_window()
        self.live.spans[0]["local_step"] = 81
        self.assertEqual(self.agent.followup()["status"], "unconfirmed")
