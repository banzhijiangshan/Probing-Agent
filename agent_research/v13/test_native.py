"""Negotiation, quality checks and the read-only application path."""

import os
import time
import unittest
from unittest.mock import patch

from agent.verifier.completeness import Incomplete

from .native import (
    HCCL,
    TIMING,
    NativeLive,
    Reader,
    route,
    schema,
    skill,
    supplement,
    training,
)
from .test_adaptive import timing


class Client:
    def __init__(self, *args):
        self.trace = []
        self.fields = [
            "rank",
            "world_size",
            "local_step",
            "sample_rate",
            "step_duration_sec",
            "sampled",
            "is_shadow",
        ]
        self.tables = [TIMING, "python.torch_trace"]
        self.kind = "sql"
        self.legacy = False
        self.partial = False
        self.rows = list(timing())

    def __enter__(self):
        return self

    def close(self):
        pass

    def call(self, name, **args):
        self.trace.append(name)
        if name == "list_cluster_nodes":
            return {
                "total": 2,
                "nodes": [
                    {
                        "rank": r,
                        "status": "running",
                        "world_size": 2,
                        "timestamp": time.time() * 1e6,
                    }
                    for r in (0, 1)
                ],
            }
        if name == "describe_tables":
            if self.legacy:
                raise RuntimeError()
            return {
                "columns": {
                    "rows": [
                        {
                            "table_name": args["table"],
                            "table_schema": args["schema"],
                            "column_name": f,
                            "data_type": "Test",
                        }
                        for f in self.fields
                    ]
                }
            }
        if name == "query":
            if "columns" in args["sql"]:
                return {"rows": [{"column_name": f} for f in self.fields]}
            return {
                "rows": [
                    {"table_schema": s.split(".")[0], "table_name": s.split(".")[1]}
                    for s in self.tables
                ]
            }
        if name == "list_skills":
            return [{"id": "module_bottleneck"}]
        if name == "plan_skill":
            return {
                "skill_id": args["skill_id"],
                "steps": [{"type": self.kind, "sql": "SELECT 1"}],
            }
        if name == "run_skill":
            return {
                "skill_id": args["skill_id"],
                "steps": [
                    {
                        "step_id": "measure",
                        "status": "ok",
                        "row_count": 3,
                        "cluster_meta": {"nodes_queried": 2, "partial": self.partial},
                    }
                ],
                "findings": [],
                "status": "ok",
            }
        if name == "cluster_query":
            return {
                "meta": {"nodes_queried": 2, "partial": False},
                "dataframe": {"rows": self.rows},
            }
        raise AssertionError(name)


class TestNative(unittest.TestCase):
    def setUp(self):
        self.live = NativeLive("http://localhost", 2)
        self.client = self.live.client = Client()

    def test_schema_fallback_and_whitelist(self):
        self.assertEqual(schema(self.client, TIMING)[1], "describe_tables")
        self.client.legacy = True
        self.assertEqual(schema(self.client, TIMING)[1], "information_schema")
        with self.assertRaises(ValueError):
            schema(self.client, "python.backtrace")
        client = Reader("http://localhost")
        client.tools = {"run_skill", "set_config", "eval_python"}
        for tool in client.tools:
            with self.assertRaises(ValueError):
                client.call(tool, skill_id="training_hang")

    def test_costs_are_separate_and_unanchored(self):
        self.assertEqual(route("采样开销", "abstain", {TIMING}), TIMING)
        report = supplement(self.live, TIMING)
        self.assertEqual(report["freshness"], "unverified")
        self.assertAlmostEqual(report["overhead"][0]["effective_pct"], 2.2)

    def test_existing_traces_instead_of_activating_new_collection(self):
        from .native import COMM, PG, PROJECTIONS, TRACE

        self.assertEqual(route("取数耗时", "dataloader", {TRACE}), TRACE)
        self.assertEqual(route("watchdog", "hang", {PG}), PG)
        for name in (TRACE, PG, COMM):
            self.client.fields = PROJECTIONS[name][0].split(",")
            self.client.rows = [
                {"_rank": r, "_addr": "private", "duration_ms": 2.0} for r in range(2)
            ]
            self.assertNotIn("_addr", supplement(self.live, name)["observations"][0])
        self.client.rows[0]["duration_ms"] = -3.0
        with self.assertRaises(Incomplete):
            supplement(self.live, COMM)

    def test_ascend_host_timing_only(self):
        self.assertEqual(route("通信", "communication", {HCCL}), HCCL)
        self.client.fields = ["row_source", "op_name", "duration_ns", "ts"]
        self.client.rows = [
            {"_rank": k, "op_name": "all_reduce", "duration_ns": 5000, "ts": 1}
            for k in (0, 1)
        ]
        self.assertEqual(supplement(self.live, HCCL)["host_api_only"][1]["ms"], 0.005)
        self.client.rows.pop()
        with self.assertRaises(Incomplete):
            supplement(self.live, HCCL)

    def test_block_api_and_nested_partial(self):
        self.client.kind = "api"
        self.assertEqual(
            skill(self.live, "module_bottleneck")["status"], "requires_review"
        )
        self.assertNotIn("run_skill", self.client.trace)
        self.client.kind = "sql"
        self.client.partial = True
        with self.assertRaises(Incomplete):
            skill(self.live, "module_bottleneck")

    def test_no_custom_tables(self):
        with patch.object(NativeLive, "client_type", Client):
            s = training("http://localhost", 2, question="计算", budget=1)
        self.assertEqual(s["native"]["selected"], "module_bottleneck")
        self.assertEqual(s["native"]["status"], "ok")
        self.assertEqual(s["result"]["verified"], "abstain")
        self.assertEqual(s["result"]["used"], [])
        self.assertEqual(s["remaining"], 0)

    def test_session(self):
        from agent.reporter import report
        from server.api import http

        with (
            patch.dict(
                os.environ,
                AGENT_NATIVE="1",
                PROBING_MCP_URL="http://localhost",
                AGENT_EXPECTED_RANKS="2",
            ),
            patch.object(NativeLive, "client_type", Client),
            patch.object(http, "persist"),
        ):
            s = http.dispatch(
                "POST",
                "/sessions",
                {"source": "training", "mode": "rule", "question": "采样开销"},
            )
        self.assertEqual(s["native"]["through"], 80)
        self.assertIn("Probing 补充证据", report(s))
