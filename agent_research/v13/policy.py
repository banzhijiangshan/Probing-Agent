"""Job-local feedback from actual per-rank TorchProbe wall times."""

from dataclasses import dataclass
from math import isfinite
from statistics import median

from agent.verifier.completeness import Incomplete, complete


def number(x):
    return type(x) in (float, int) and isfinite(x)


def fanout(live, sql, limit):
    if not 0 < limit <= 1000:
        raise Incomplete("MCP reply would be truncated")
    reply = live.client.call("cluster_query", sql=sql, cluster=True, limit=limit)
    complete(reply)
    meta = reply["meta"]
    if meta.get("nodes_queried") != live.expected or meta.get("partial") is not False:
        raise Incomplete("partial fan-out")
    rows = reply["dataframe"]["rows"]
    if not isinstance(rows, list) or len(rows) > limit:
        raise Incomplete("invalid response")
    for row in rows:
        r = row["_rank"]
        if (
            type(r) is not int
            or not 0 <= r < live.expected
            or row.get("rank", r) != r
            or row.get("world_size", live.expected) != live.expected
        ):
            raise Incomplete("rank disagreement")
    return rows


def overhead(live, last, rate=0.05):
    """Project 80–400 steps on each peer, never pool ranks or accept stale step IDs."""
    if type(last) is not int or not 0 <= last < 2**63:
        raise Incomplete("training step watermark required")
    if not number(rate) or not 0.001 <= rate <= 1:
        raise Incomplete("invalid base rate")
    span = max(80, min(400, 4 * round(1 / rate)))
    start = max(0, last - span + 1)
    sql = (
        "SELECT rank,world_size,local_step,is_shadow,sampled,step_duration_sec,"
        "sample_rate FROM python.torch_step_timing "
        f"WHERE local_step BETWEEN {start} AND {last}"
    )
    rows = fanout(live, sql, span * live.expected + 1)
    return measure(rows, live.expected, start, last)


def measure(rows, expected, start, last):
    ranks = [{} for _ in range(expected)]
    for row in rows:
        rank = ranks[row["_rank"]]
        k = row["local_step"]
        if type(k) is not int or k in rank or not start <= k <= last:
            raise Incomplete("duplicate or unexpected optimizer step")
        rank[k] = row
    keys = sorted(ranks[0])
    if not keys or keys[-1] != last or len(keys) != last - keys[0] + 1:
        raise Incomplete("stale or sparse timing")
    reports = []
    cadence = None
    for rank in ranks:
        if sorted(rank) != keys:
            raise Incomplete("unaligned step sets")
        groups = {"shadow": [], "dispatch": [], "sampled": []}
        flags = []
        for i in keys:
            row = rank[i]
            duration, rate = row["step_duration_sec"], row["sample_rate"]
            pair = row["is_shadow"], row["sampled"]
            if (
                not number(duration)
                or duration <= 0
                or not number(rate)
                or not 0 < rate <= 1
                or pair not in ((1, 0), (0, 0), (0, 1))
            ):
                raise Incomplete("invalid step")
            flags.append((*pair, rate))
            # A temporary override has a different rate. Use only the current regime.
            if rate == rank[last]["sample_rate"]:
                groups[
                    "shadow" if pair[0] else "sampled" if pair[1] else "dispatch"
                ].append(duration)
        if cadence is not None and flags != cadence:
            raise Incomplete("inconsistent sampling across ranks")
        cadence = flags
        counts = {name: len(xs) for name, xs in groups.items()}
        if counts["shadow"] < 5 or counts["dispatch"] < 16:
            raise Incomplete("insufficient shadow or dispatch samples")
        base = median(groups["shadow"])
        dispatch = 100 * (median(groups["dispatch"]) / base - 1)
        sampled = (
            100 * (median(groups["sampled"]) / base - 1) if counts["sampled"] else None
        )
        if not number(dispatch) or sampled is not None and not number(sampled):
            raise Incomplete("invalid ratios")
        r = rank[last]["sample_rate"]
        reports.append(
            {
                "rate": r,
                "counts": counts,
                "dispatch_pct": dispatch,
                "sampled_pct": sampled,
                "shadow_ms": base * 1000,
                "effective_pct": None
                if sampled is None
                else (1 - r) * dispatch + r * sampled,
            }
        )
    return reports


@dataclass(frozen=True)
class Limits:
    overhead_pct: float = 5.0
    peak_rate: float = 0.2
    layer_cap: float = 1.0
    steps: int = 20
    total_steps: int = 60
    ttl_ms: int = 1500
    cooldown_s: float = 1.0

    def __post_init__(self):
        if not (
            all(
                number(x)
                for x in (
                    self.overhead_pct,
                    self.peak_rate,
                    self.layer_cap,
                    self.cooldown_s,
                )
            )
            and self.overhead_pct > 0
            and 0 < self.peak_rate <= 0.5
            and 0 < self.layer_cap <= 1
            and self.cooldown_s >= 0
            and type(self.steps) is int
            and 1 <= self.steps <= 64
            and type(self.total_steps) is int
            and self.total_steps >= 0
            and type(self.ttl_ms) is int
            and 1 <= self.ttl_ms <= 5000
        ):
            raise ValueError("invalid sampling limits")


def choose(reports, limits, *, need_modules, repeated=False):
    """Give the most expensive rank a veto. A missing measurement never costs zero."""
    base = reports[0]["rate"]
    if any(r["rate"] != base for r in reports):
        return "unaligned", None
    if any(r["dispatch_pct"] > limits.overhead_pct for r in reports):
        return "dispatch_high", None
    if any(r["counts"]["sampled"] < 3 for r in reports):
        return "uncalibrated", None
    if max(r["effective_pct"] for r in reports) > limits.overhead_pct:
        return "backoff", min(base / 2, limits.peak_rate) if base >= 0.02 else None
    if not need_modules:
        return "sufficient", None
    # Bucketed rates match TorchProbe's deterministic period, even on non-round caps.
    for r in (0.2, 0.1, 0.05, 0.02):
        if not base < r <= min(limits.peak_rate, 0.2 if repeated else 0.1):
            continue
        forecast = max(
            (1 - r) * max(0.0, x["dispatch_pct"]) + r * max(0.0, x["sampled_pct"])
            for x in reports
        )
        if forecast <= limits.overhead_pct:
            return "sample", r
    return "cost_limit", None
