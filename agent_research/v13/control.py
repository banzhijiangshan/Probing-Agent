"""Bounded escalation from native step telemetry to targeted sampling."""

import time

from agent.verifier.completeness import Incomplete

from ..v12 import OnDemand, _target
from .policy import Limits, choose, fanout, measure, number, overhead
from .rates import pair, schedule

_FAILURE = (
    ValueError,
    OSError,
    RuntimeError,
    KeyError,
    TypeError,
    IndexError,
    AttributeError,
    OverflowError,
)


def modules(live, first, last, steps=None):
    """Compare like-named forward spans only on matching samples. No retroactive attribution."""
    if (
        type(first) is not int
        or type(last) is not int
        or not 0 <= first <= last < first + 64
    ):
        raise Incomplete("invalid module range")
    sql = (
        "SELECT rank,local_step,module,max(duration) AS seconds FROM python.torch_trace "
        f"WHERE local_step BETWEEN {first} AND {last} AND stage='post forward' "
        "GROUP BY rank,local_step,module ORDER BY seconds DESC LIMIT 48"
    )
    rows = fanout(live, sql, 97)
    values = [{}, {}]
    for row in rows:
        key = row["local_step"], row["module"]
        spans = values[row["_rank"]]
        if (
            type(key[0]) is not int
            or not first <= key[0] <= last
            or not isinstance(key[1], str)
            or key in spans
            or not number(row["seconds"])
            or row["seconds"] < 0
            or steps is not None
            and key[0] not in steps
        ):
            raise Incomplete("unexpected trace")
        if row["seconds"] > 0:
            spans[key] = row["seconds"]
    a, b = values
    return sorted(
        [
            {
                "step": i,
                "module": name[:180],
                "ms": [round(spans[i, name] * 1000, 3) for spans in values],
            }
            for i, name in a.keys() & b.keys()
        ],
        key=lambda x: (-abs(x["ms"][0] - x["ms"][1]), x["step"], x["module"]),
    )[:8]


class Adaptive(OnDemand):
    """Serial controller. Sampling and stack capture require separate opt-ins."""

    def __init__(
        self,
        live,
        scope,
        directory=None,
        *,
        sampling=False,
        trace=False,
        limits=None,
        **kwargs,
    ):
        super().__init__(live, scope, directory, **kwargs)
        limits = Limits() if limits is None else limits
        self.sampling, self.trace, self.limits = sampling, trace, limits
        self.remaining = limits.total_steps
        self.pending = self.previous = self.suspended = None
        self.last_request = self.resume = 0

    def escalate(self, d):
        target = _target(d)
        if type(target) is not int or self.directory is None:
            return super().escalate(d)
        if not self.sampling:
            return super().escalate(d) if self.trace else {"status": "disabled"}
        s = d["segment"]
        if (
            self.pending
            or s <= max(self.last_request, self.last)
            or time.monotonic() < max(self.resume, self.next)
        ):
            return {"status": "cooldown"}
        if self._deadline is not None and time.monotonic() >= self._deadline:
            return {"status": "deadline"}
        report = {"status": "unavailable", "remaining_steps": self.remaining}
        try:
            self.live.check()
            states = pair(self.directory, self.scope, s)
            st = states[0]["state"]
            if st["adaptive"] or not st["ready"]:
                return dict(report, status="native_control")
            end = states[0]["step"]
            if self.suspended is not None and end < self.suspended:
                return dict(report, status="recalibrating")
            stats = overhead(self.live, end, st["rate"])
            report["overhead"] = stats
            if any(x["rate"] != st["rate"] for x in stats):
                return dict(report, status="rate_changed")
            compute = "compute" in d["missing"]
            reason, rate = choose(
                stats,
                self.limits,
                need_modules=compute,
                repeated=self.previous == target,
            )
            if compute and reason in ("sample", "cost_limit", "uncalibrated"):
                spans = modules(self.live, max(0, end - 6), end)
                if spans:
                    self.live.check()
                    return dict(report, status="existing_modules", spans=spans)
            self.live.check()
            if rate is None:
                if reason == "sufficient" and not compute and self.trace:
                    if (
                        self._deadline is not None
                        and time.monotonic() + self.window / 1000 > self._deadline
                    ):
                        return dict(report, status="deadline")
                    return dict(super().escalate(d), overhead=stats)
                return dict(report, status=reason)
            if self.remaining < self.limits.steps:
                return dict(report, status="budget")
            if (
                self._deadline is not None
                and time.monotonic() + self.limits.ttl_ms / 1000 > self._deadline
            ):
                return dict(report, status="deadline")
            if pair(self.directory, self.scope, s) != states:
                return dict(report, status="changed")
            self.last_request = s
            self.remaining -= self.limits.steps
            cmd = schedule(self.directory, self.scope, s, states, rate, self.limits)
            self.pending = (cmd, end)
            self.previous = None
            self.request_target = target if reason == "sample" else None
            report.update(
                status=reason,
                rate=rate,
                layer_rate=cmd["layer_rate"],
                segment=s + 1,
                steps=cmd["steps"],
                remaining_steps=self.remaining,
            )
        except _FAILURE as exc:
            report.update(
                error=type(exc).__name__,
                detail=str(exc)[:140] if isinstance(exc, Incomplete) else "",
            )
        return report

    _deadline = None

    def investigate(self, engine, source, reference, *, plan, **options):
        self._deadline = (
            time.monotonic() + (plan["limits"]["deadline_ms"] - source.elapsed()) / 1000
        )
        try:
            return super().investigate(engine, source, reference, plan=plan, **options)
        finally:
            self._deadline = None

    def followup(self):
        if not self.pending:
            return {"status": "idle"}
        cmd, end = self.pending
        self.pending = None
        self.resume = time.monotonic() + self.limits.cooldown_s
        first, last = end + 1, end + cmd["steps"]
        try:
            self.live.check()
            states = pair(self.directory, self.scope, cmd["segment"])
            offset = states[0]["receipt"]["offset"]
            for x, prior in zip(states, cmd["states"]):
                receipt = x["receipt"]
                if (
                    offset not in (0, 1)
                    or receipt["offset"] != offset
                    or receipt["token"] != cmd["token"]
                    or receipt["status"] != "complete"
                    or receipt["applied"] != cmd["steps"]
                    or (receipt["first"], receipt["last"]) != (first, last)
                    or x["step"] < last
                    or any(
                        prior[k] != x["state"][k]
                        for k in ("rate", "layer_rate", "adaptive", "ready")
                    )
                ):
                    raise Incomplete("unconfirmed sampling window")
            sql = (
                "SELECT rank,world_size,local_step,sample_rate,sampled,is_shadow,step_duration_sec FROM python.torch_step_timing "
                f"WHERE local_step BETWEEN {first} AND {last}"
            )
            evidence = [{}, {}]
            rows = fanout(self.live, sql, 2 * cmd["steps"] + 1)
            for row in rows:
                flags = evidence[row["_rank"]]
                i = row["local_step"]
                bit = row["sampled"], row["is_shadow"]
                if (
                    not number(row["step_duration_sec"])
                    or row["step_duration_sec"] <= 0
                    or type(i) is not int
                    or i in flags
                    or row["sample_rate"] != cmd["rate"]
                    or bit not in ((0, 0), (0, 1), (1, 0))
                ):
                    raise Incomplete("wrong cadence")
                flags[i] = bit
            if evidence[0] != evidence[1] or sorted(evidence[0]) != list(
                range(first, last + 1)
            ):
                raise Incomplete("inconsistent sample receipts")
            hits = sorted(i for i, b in evidence[0].items() if b[0])
            post = None
            shadow = sum(b[1] for b in evidence[0].values())
            if (
                shadow >= 5
                and cmd["steps"] - shadow - len(hits) >= 16
                and len(hits) >= 3
            ):
                post = measure(rows, 2, first, last)
            spans = (
                modules(
                    self.live, first - offset, last - offset, [i - offset for i in hits]
                )
                if hits
                else []
            )
            self.live.check()
            if post:
                if any(
                    max(x["dispatch_pct"], x["effective_pct"])
                    > self.limits.overhead_pct
                    for x in post
                ):
                    self.suspended = last + 80
                elif not spans:
                    self.previous = self.request_target
            return {
                "post_overhead": post,
                "status": "observed" if spans else "no_pairs",
                "scope": "followup_only",
                "segment": cmd["segment"],
                "sampled": hits,
                "forward_offset": offset,
                "spans": spans,
                "restored": True,
            }
        except _FAILURE as exc:
            self.suspended = last + 80
            return {
                "status": "unconfirmed",
                "error": type(exc).__name__,
                "detail": str(exc)[:140] if isinstance(exc, Incomplete) else "",
            }
