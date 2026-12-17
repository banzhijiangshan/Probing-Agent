"""Negotiate actual read capabilities. Native hints never bypass the verifier."""

import re
import time

from agent.config import CONF
from agent.tools.mcp_client import MCPClient
from agent.tools.signals import QUERIES
from agent.verifier.completeness import Incomplete, complete
from agent_next import Investigator, Live

from .policy import fanout, measure, number

ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
)
SOURCES = {k: set(re.findall(r"python\.\w+", sql)) for k, sql in QUERIES.items()}
SKILLS = {
    "memory_leak": "python.torch_trace",
    "module_bottleneck": "python.torch_trace",
    "gpu_pressure": "gpu.utilization",
    "job_health": "python.comm_collective",
    "persistent_straggler": "python.comm_collective",
    "slow_rank": "python.comm_collective",
    "comm_bottleneck": "python.comm_collective",
    "nccl_culprit_victim": "nccl.proxy_ops",
    "health_overview": None,
}
HCCL = "hccl.collectives"
TIMING = "python.torch_step_timing"
COMM = "python.comm_collective"
PG = "python.torch_nccl_pg_status"
TRACE = "python.trace_event"
# Bounded alternatives to API steps which would actively take a new snapshot.
PROJECTIONS = {
    COMM: (
        "rank,world_size,local_step,op,duration_ms,async_op",
        (
            "SELECT rank,world_size,local_step,op,duration_ms,async_op "
            "FROM python.comm_collective ORDER BY local_step DESC LIMIT 4"
        ),
    ),
    PG: (
        "rank,world_size,pg_id,snapshot_id,last_enqueued_collective,last_started_collective,last_completed_collective",
        (
            "SELECT rank,world_size,pg_id,snapshot_id,last_enqueued_collective,last_started_collective,"
            "last_completed_collective FROM python.torch_nccl_pg_status ORDER BY snapshot_id DESC LIMIT 4"
        ),
    ),
    TRACE: (
        "trace_id,span_id,name,record_type,time",
        (
            "WITH recent AS (SELECT trace_id,span_id,name,record_type,time FROM python.trace_event "
            "WHERE name IN ('data.load','checkpoint.save','train.step') ORDER BY time DESC LIMIT 32) "
            "SELECT s.name,e.time AS end_ns,(e.time-s.time) AS duration_ns FROM recent s JOIN recent e "
            "ON s.trace_id=e.trace_id AND s.span_id=e.span_id WHERE s.record_type='span_start' "
            "AND e.record_type='span_end' ORDER BY end_ns DESC LIMIT 4"
        ),
    ),
}


class Reader(MCPClient):
    approved_skills = frozenset(SKILLS)


class NativeLive(Live):
    client_type = Reader

    def __init__(self, url, expected):
        super().__init__(url, expected)

        self.tables = self.available_actions = None

    def discover(self):
        try:
            reply = self.client.call(
                "query",
                sql="SELECT DISTINCT table_schema,table_name "
                "FROM information_schema.tables WHERE table_catalog='probe'",
                limit=384,
            )
            complete(reply)
            tables = {
                row["table_schema"] + "." + row["table_name"] for row in reply["rows"]
            }
            if tables:
                self.tables = tables
                self.available_actions = {k for k, t in SOURCES.items() if t <= tables}
        except ERRORS:
            pass  # Old servers still support direct fixed queries.

    def history(self, end):
        if self.expected * 96 <= 1000:
            return super().history(end)
        # Keep one bounded projection and let the verifier check overlap.
        if self.expected > 40 or type(end) is not int or end < 0:
            raise Incomplete("history outside query bounds")
        fields = QUERIES["steps"].split(" ORDER BY")[0]
        width = 999 // self.expected
        start = max(0, end - width + 1)
        return fanout(
            self,
            f"{fields} WHERE iteration BETWEEN {start} AND {end}",
            width * self.expected + 1,
        )


def installed(client):
    return {x["id"] for x in client.call("list_skills")}


def schema(client, name):
    if name not in set(SKILLS.values()) | {HCCL, TIMING} | set(PROJECTIONS) or not name:
        raise ValueError("unknown schema")
    namespace, table = name.split(".")
    try:
        result = client.call(
            "describe_tables", schema=namespace, table=table, limit=24
        )["columns"]
        complete(result)
        fields = {
            r["column_name"]
            for r in result["rows"]
            if r.get("data_type")
            and r["table_schema"] == namespace
            and r["table_name"] == table
        }
        if fields:
            return fields, "describe_tables"
    except ERRORS:
        pass
    result = client.call(
        "query",
        sql="SELECT column_name FROM information_schema.columns "
        f"WHERE table_catalog='probe' AND table_schema='{namespace}' AND table_name='{table}'",
        limit=96,
    )
    complete(result)
    return {r["column_name"] for r in result["rows"]}, "information_schema"


def route(question, kind, tables):
    q = question.lower()

    def matches(*terms):
        return any(t in q for t in terms)

    if (
        tables
        and TIMING in tables
        and matches("开销", "扰动", "采样", "成本", "overhead", "sampling")
    ):
        return TIMING
    if tables and PG in tables and matches("watchdog", "进程组", "desync"):
        return PG
    if (
        tables
        and TRACE in tables
        and (
            kind in ("hang", "dataloader")
            or matches("数据加载", "挂起", "取数", "checkpoint", "dataloader", "hang")
        )
    ):
        return TRACE
    if kind == "memory_growth" or matches("泄漏", "增长", "leak"):
        choices = ["memory_leak"]
    elif kind in ("oom", "memory_pressure") or matches("显存", "oom", "memory"):
        choices = ["gpu_pressure", "memory_leak"]
    elif kind == "compute" or matches("模块", "计算", "module", "compute", "算子"):
        choices = ["module_bottleneck"]
    elif matches("持续慢", "persistent"):
        choices = ["persistent_straggler"]
    elif kind == "late_rank" or matches("慢卡", "straggler", "slow rank"):
        choices = ["slow_rank"]
    elif kind in (
        "communication",
        "collective_block",
        "collective_mismatch",
    ) or matches("通信", "阻塞", "hccl", "nccl", "allreduce", "超时", "collective"):
        if tables and HCCL in tables and "nccl" not in q:
            return HCCL
        choices = (
            ["nccl_culprit_victim", "comm_bottleneck"]
            if "nccl" in q
            else ["comm_bottleneck"]
        )
    else:
        choices = ["job_health"]
    return next(
        (k for k in choices if tables and SKILLS[k] in tables), "health_overview"
    )


def skill(live, selected):
    client = live.client
    if selected not in installed(client) or selected not in SKILLS:
        return {"status": "not_installed"}
    args = {"skill_id": selected}
    plan = client.call("plan_skill", **args)
    steps = plan["steps"]
    if (
        plan["skill_id"] != selected
        or not 1 <= len(steps) <= 12
        or not any(x["type"] == "sql" for x in steps)
        or any(
            x["type"] not in ("ui", "sql")
            or x.get("path")
            or (
                x["type"] == "sql"
                and not re.match(r"\s*(SELECT|WITH)\b", x["sql"], re.IGNORECASE)
            )
            for x in steps
        )
    ):
        return {"status": "requires_review"}
    result = client.call("run_skill", **args)
    complete(result)
    if (
        result["skill_id"] != selected
        or result["status"] != "ok"
        or not result["steps"]
    ):
        raise Incomplete("degraded skill")
    counts = {}
    for step in result["steps"]:
        if step["status"] in ("error", "degraded"):
            raise Incomplete("incomplete skill")
        df = step.get("dataframe") or {}
        meta = step.get("cluster_meta") or {}
        complete({"meta": meta, "dataframe": df})
        if meta and meta.get("nodes_queried") != live.expected:
            raise Incomplete("partial skill")
        counts[step["step_id"]] = step.get("row_count", 0)
    return {
        "status": "ok" if any(counts.values()) else "empty",
        "rows": counts,
        "findings": [str(f["message"])[:240] for f in result["findings"][:5]],
    }


def supplement(live, selected):
    if selected in PROJECTIONS:
        fields, source = schema(live.client, selected)
        required, sql = PROJECTIONS[selected]
        if not set(required.split(",")) <= fields:
            raise Incomplete("missing projection columns")
        rows = fanout(live, sql, 4 * live.expected + 1)
        if not rows:
            return {"status": "empty", "schema": source}
        if {r["_rank"] for r in rows} != set(range(live.expected)):
            raise Incomplete("incomplete peer evidence")
        if any(
            not number(r[k]) or r[k] < 0
            for r in rows
            for k in ("duration_ms", "duration_ns")
            if k in r
        ):
            raise Incomplete("invalid duration")
        return {
            "status": "ok",
            "schema": source,
            "freshness": "unverified",
            "observations": [
                {k: v for k, v in r.items() if k == "_rank" or not k.startswith("_")}
                for r in rows
            ],
        }
    if selected == TIMING:
        fields, source = schema(live.client, TIMING)
        names = (
            "rank,world_size,local_step,is_shadow,sampled,step_duration_sec,sample_rate"
        )
        if not set(names.split(",")) <= fields:
            raise Incomplete("missing timing fields")
        rows = fanout(
            live,
            f"SELECT {names} FROM python.torch_step_timing ORDER BY local_step DESC LIMIT 80",
            80 * live.expected + 1,
        )
        ends = [
            max((r["local_step"] for r in rows if r["_rank"] == k), default=-1)
            for k in range(live.expected)
        ]
        last = min(ends)
        if last < 0 or max(ends) - last > 3:
            raise Incomplete("unmatched timing watermarks")
        common = [r for r in rows if r["local_step"] <= last]
        start = max(
            min(r["local_step"] for r in common if r["_rank"] == k)
            for k in range(live.expected)
        )
        stats = measure(
            [r for r in common if r["local_step"] >= start], live.expected, start, last
        )
        return {
            "status": "ok",
            "schema": source,
            "overhead": stats,
            "through": last,
            "freshness": "unverified",
        }
    if selected == HCCL:
        fields, source = schema(live.client, HCCL)
        if not {"row_source", "op_name", "duration_ns", "ts"} <= fields:
            raise Incomplete("missing HCCL columns")
        rows = fanout(
            live,
            "SELECT ts,op_name,duration_ns FROM hccl.collectives "
            "WHERE row_source='api' ORDER BY ts DESC LIMIT 4",
            4 * live.expected + 1,
        )
        if not rows:
            return {"status": "empty", "schema": source}
        if {r["_rank"] for r in rows} != set(range(live.expected)) or any(
            not number(r["duration_ns"]) or r["duration_ns"] < 0 for r in rows
        ):
            raise Incomplete("incomplete HCCL data")
        return {
            "status": "ok",
            "schema": source,
            "freshness": "unverified",
            "host_api_only": [
                {
                    "rank": r["_rank"],
                    "ts": r["ts"],
                    "op": str(r["op_name"])[:100],
                    "ms": r["duration_ns"] / 1e6,
                }
                for r in rows
            ],
        }
    if SKILLS[selected]:
        cols, source = schema(live.client, SKILLS[selected])
        if not cols:
            raise Incomplete("unavailable skill table")
    else:
        source = "catalog"
    return dict(skill(live, selected), schema=source)


def training(url, expected, *, question="检查训练状态", budget=6, model=None, stall=30):
    with NativeLive(url, expected) as live:
        live.discover()
        start = time.monotonic()
        available = live.available_actions
        # An explicit sampling question needs only the step clock, even on
        # fully instrumented jobs. Do not spend the budget on unrelated SQL.
        cost_only = route(question, "", live.tables) == TIMING
        if cost_only:
            live.available_actions = set()
        output = Investigator(None if cost_only else model).diagnose(
            live, question=question, budget=budget, stall=stall
        )
        state = output.pop("first_pass")
        r = state["result"]
        if cost_only:
            r["missing"] = {k: v for k, v in r["missing"].items() if k not in available}
            r.update(
                title="TorchProbe 采样开销检查",
                advice="按 rank 查看补充证据，仅在样本充分时比较开销。",
            )
        info = state["native"] = {
            "scope": "supplement_only",
            "status": "skipped",
            "available": sorted(available) if live.tables else None,
            "multiscale": output,
        }
        cost = output["cost"]
        if (
            cost < budget
            and r["reason"]
            not in ("invalid_or_partial", "expired_or_changed", "model_error")
            and r["verified"] not in ("healthy", "oom", "collective_mismatch")
        ):
            selected = route(question, r["verified"], live.tables)
            cost += 1
            info.update(selected=selected)
            try:
                extra = supplement(live, selected)
                if (
                    selected == HCCL
                    and extra["status"] == "empty"
                    and COMM in live.tables
                    and cost < budget
                ):
                    # No native API rows. Report Python launch timing with its own units.
                    cost += 1
                    info.update(empty=HCCL, selected=COMM)
                    extra = supplement(live, COMM)
                live.check()
                if time.monotonic() - start > CONF["window_s"]:
                    raise Incomplete("expired hints")
                info.update(extra)
            except ERRORS as exc:
                info.update(status="unavailable", error=type(exc).__name__)
        state["remaining"] = budget - cost
        if cost_only and info["status"] == "ok":
            r["advice"] = (
                "各 rank 的估算摊销开销为 "
                + ", ".join(
                    f"{k} 号 {x['effective_pct']:.2f}%"
                    if x["counts"]["sampled"] >= 3
                    else f"{k} 号样本不足"
                    for k, x in enumerate(info["overhead"])
                )
                + "。步号已对齐，时间新鲜度未经独立验证。"
            )
        info["actions"] = cost
        info["mcp_calls"] = len(live.client.trace) - 1
        return state
