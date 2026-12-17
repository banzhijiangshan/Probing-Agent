"""Cooperative, same-host sampling at existing training boundaries.

Only the job owner writes here. No network writes, heap scans, training barriers
or background mutations. One shared plan, two readiness receipts, and a bounded
override around individual optimizer steps.
"""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from agent.verifier.completeness import Incomplete

from .policy import Limits, number


def private(directory):
    root = Path(directory)
    info = root.lstat()
    if (
        root.is_symlink()
        or not root.is_dir()
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise PermissionError("private job directory required")
    return root


def publish(path, obj):
    tmp = path.with_name("." + uuid4().hex)
    try:
        with tmp.open("x") as f:
            json.dump(obj, f, allow_nan=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read(path):
    with path.open() as f:
        return json.loads(f.read(16384))


def pair(directory, scope, segment, *, age=60):
    root = private(directory)
    states = []
    for rank in range(2):
        x = read(root / f"rate-{rank}.json")
        if (x["scope"], x["segment"], x["rank"]) != (
            scope,
            segment,
            rank,
        ) or not 0 <= time.monotonic() - x["time"] <= age:
            raise Incomplete("stale sampling receipt")
        states.append(x)
    a, b = states
    if a["step"] != b["step"] or a["step"] < 0:
        raise Incomplete("step watermark mismatch")
    for key in (
        "rate",
        "layer_rate",
        "cycle",
        "shadow_normal",
        "shadow_baseline",
        "adaptive",
        "ready",
    ):
        if a["state"][key] != b["state"][key]:
            raise Incomplete("inconsistent worker configuration")
    return states


def schedule(directory, scope, segment, states, rate, limits):
    """Called by one controller before the job hands off the next window."""
    token = uuid4().hex
    now = time.monotonic()
    if not number(rate) or not 0.001 <= rate <= limits.peak_rate:
        raise ValueError("rate outside job cap")
    layers = states[0]["state"]["layer_rate"]
    plan = {
        "token": token,
        "scope": scope,
        "segment": segment + 1,
        "rate": rate,
        "layer_rate": min(
            limits.layer_cap,
            layers / 2 if rate < states[0]["state"]["rate"] else layers,
        ),
        "states": [x["state"] for x in states],
        "steps": limits.steps,
        "issued": now,
        "until": now + limits.ttl_ms / 1000,
    }
    publish(private(directory) / "rate-plan.json", plan)
    return plan


class Worker:
    """Use prepare before the job's existing synchronization, then wrap full steps."""

    def __init__(self, directory, scope, rank, optimizer, *, limits=None):
        from probing import step
        from probing.ext import torch as extension

        if not scope or type(rank) is not int or rank not in (0, 1):
            raise ValueError("expected a two-rank job")
        limits = Limits() if limits is None else limits
        self.root, self.scope, self.rank = private(directory), scope, rank
        lookup = getattr(extension, "optimizer_probe", lambda _: None)
        self.probe = lambda: lookup(optimizer)
        self.clock = lambda: step.local_step
        self.limits, self.left = limits, limits.total_steps
        self.last = self.next = self.exposure = 0
        self.plan = self.receipt = None

    def prepare(self, segment):
        """Never wait for another rank. A missing/late command leaves the job alone."""
        if self.plan or self.receipt:
            return
        try:
            cmd = read(self.root / "rate-plan.json")
            probe = self.probe()
            if (
                not probe
                or cmd["scope"] != self.scope
                or cmd["segment"] != segment
                or segment != self.last + 1
            ):
                return
            state, now = probe.sampling_state(), time.monotonic()
            if (
                not state["ready"]
                or state["adaptive"]
                or state != cmd["states"][self.rank]
                or not self.next <= now
                or not cmd["issued"] <= now < cmd["until"]
                or cmd["until"] - cmd["issued"] > self.limits.ttl_ms / 1000 + 1e-6
                or type(cmd["steps"]) is not int
                or not 0 < cmd["steps"] <= min(self.left, self.limits.steps)
                or not number(cmd["rate"])
                or not 0.001 <= cmd["rate"] <= self.limits.peak_rate
                or not number(cmd["layer_rate"])
                or not 0
                < cmd["layer_rate"]
                <= min(state["layer_rate"], self.limits.layer_cap)
            ):
                return
            self.left -= cmd["steps"]
            self.plan = cmd
            self.receipt = {
                "token": cmd["token"],
                "applied": 0,
                "status": "prepared",
                "first": None,
                "last": None,
            }
            publish(self.root / f"armed-{self.rank}.json", cmd["token"])
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            self.plan = None

    def _admit(self, probe):
        cmd, log = self.plan, self.receipt
        if not cmd or log["applied"] >= cmd["steps"]:
            return None
        if time.monotonic() >= cmd["until"]:
            log["status"] = "expired"
            self.plan = None
            return None
        if log["applied"] == 0:
            try:
                if read(self.root / f"armed-{1 - self.rank}.json") != cmd["token"]:
                    raise ValueError()
            except (OSError, ValueError):
                log["status"] = "not_paired"
                self.plan = None
                return None
        current = probe.sampling_state()
        if current != cmd["states"][self.rank]:
            log["status"] = "changed"
            self.plan = None
            return None
        return current

    @contextmanager
    def step(self):
        """Place around one existing step, including optimizer.step()."""
        if self.plan is None:
            yield
            return
        probe = self.probe()
        if not probe:
            self.plan = None
            self.receipt["status"] = "unavailable"
        current = self._admit(probe) if probe else None
        if not current:
            yield
            return
        cmd, log = self.plan, self.receipt
        entry = self.clock()
        start = time.monotonic()
        with probe.sampling_window(
            current, rate=cmd["rate"], layer_rate=cmd["layer_rate"]
        ) as ok:
            if not ok:
                log["status"] = "changed"
                self.plan = None
            try:
                yield
            except BaseException:
                log["status"] = "interrupted"
                self.plan = None
                raise
            finally:
                if ok:
                    self.exposure += max(0.000001, time.monotonic() - start)
        if ok:
            log["applied"] += 1
            log["last"] = self.clock()
            if log["first"] is None:
                log["first"] = log["last"]
            # Closing the native train_step span may advance local_step before
            # torch_step_timing is stamped. Forward spans keep the entry coordinate.
            offset = log["last"] - entry
            aligned = (
                offset in (0, 1)
                and log.setdefault("offset", offset) == offset
                and log["last"] == log["first"] + log["applied"] - 1
            )
            after = probe.sampling_state()
            expected = dict(current, cycle=current["cycle"] + 1)
            if not aligned or after != expected:
                log["status"] = "changed"
                self.plan = None
            else:
                cmd["states"][self.rank] = after
                log["status"] = (
                    "complete" if log["applied"] == cmd["steps"] else "short"
                )

    def seal(self, segment):
        if type(segment) is not int or segment <= self.last:
            raise ValueError("non-monotone segment")
        self.last = segment
        if self.receipt:
            self.next = time.monotonic() + self.limits.cooldown_s
        probe = self.probe()
        ms, self.exposure = self.exposure * 1000, 0.0
        self.plan = None
        if probe:
            try:
                publish(
                    self.root / f"rate-{self.rank}.json",
                    {
                        "scope": self.scope,
                        "rank": self.rank,
                        "segment": segment,
                        "step": self.clock(),
                        "time": time.monotonic(),
                        "state": probe.sampling_state(),
                        "receipt": self.receipt,
                    },
                )
            except (OSError, ValueError, TypeError):
                # An unavailable channel must not interrupt training. No fresh receipt, no grant.
                self.next = float("inf")
        self.receipt = None
        return ms
