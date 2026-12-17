import unittest
from agent.agent import begin, step
from agent.reporter import report


class Baseline(unittest.TestCase):
    def test_alignment_and_no_answer_leak(self):
        s = begin({"first": 7, "rank0_collective_ms": [80, 1, 1]}, source="live", mode="baseline")
        s.update(case="DO_NOT_COPY")
        data = {"prep": [[1,80],[1,1],[1,1]], "wait": [[80,1],[1,1],[1,1]]}
        def infer(q):
            self.assertNotIn("DO_NOT_COPY", q["prompt"])
            self.assertNotIn("supported", q["prompt"])
            return {"text":"wait" if not s["events"] else "late1"}
        while s["status"] == "active":
            step(s, lambda a: dict(status="ok", data=data[a]), infer)
        self.assertEqual([e["action"] for e in s["events"]], ["wait","prep","late1"])
        self.assertEqual(s["result"]["verified"], "late1")
        self.assertIn("79", report(s))

    def test_no_silent_replacement(self):
        d = {"phases": {"compute_ms": 80, "fetch_ms": 1}, "submit":{"dispatch_ms": 0.1},
             "peer":{"prep_ms":81,"ar_ms":1}, "sample":{"hits":{"compute":40}}}
        s = begin(dict(allreduce_ms_rounded=80,visible={a:dict(data=x,status="ok") for a,x in d.items()}),
                  source="replay", mode="baseline")
        step(s, self.fail, lambda q:dict(text="fetch"))
        self.assertEqual((s["result"]["raw"],s["result"]["verified"]),("fetch","abstain"))

    def test_bounded_retry(self):
        s=begin({"allreduce_ms_rounded":80}, source="replay", mode="baseline")
        calls=[]
        def bad(q):
            calls.append(q)
            return {"text":"eval_python"}
        step(s, self.fail, bad)
        self.assertEqual(len(calls),2)
        self.assertEqual(s["result"]["reason"],"invalid_output")

    def test_health_and_budget(self):
        for budget,expected in [(0,"abstain"),(1,"review")]:
            s=begin({"ranks":[0]}, source="health", mode="baseline", budget=budget)
            while s["status"]=="active":
                step(s, lambda a:dict(status="ok",data=dict(status="ok",findings=["warning"])),
                     lambda q:dict(text="review"))
            self.assertEqual(s["result"]["verified"],expected)

    def test_observation_intervals(self):
        from agent.planner.baseline import stage_view
        records = dict(phases=dict(status="ok", data=dict(fetch_ms=39.999,compute_ms=40)),
                       submit=dict(status="timeout"),sample=dict(status="ok",data=dict(hits={"compute":12})))
        view = stage_view(dict(evidence=records))["evidence"]
        self.assertEqual(view["phases"], {"fetch_ms":"[35,40)", "compute_ms":"[40,45)"})
        self.assertEqual(view["sample"]["compute命中次数"],"[12,16)")
        self.assertEqual(view["submit"],"timeout")
        self.assertEqual(records["phases"]["data"]["fetch_ms"],39.999)

    def test_early_guess_and_timeout(self):
        s=begin({"allreduce_ms_rounded":80},source="replay",mode="baseline")
        calls=iter(["compute","phases","sample","compute"])
        def read(action):
            if action == "phases":
                raise TimeoutError
            return dict(status="ok",data=dict(hits=dict(compute=35)))
        while s["status"]=="active":
            step(s,read,lambda q:dict(text=next(calls)))
        self.assertEqual(len(s["events"][0]["attempts"]),2)
        self.assertEqual(s["remaining"],1)
        self.assertEqual(s["result"]["verified"],"compute")
        self.assertIn("35 次",report(s))

    def test_missing_peer(self):
        s=begin({"rank0_collective_ms":[10,0,1]},source="live",mode="baseline")
        while s["status"]=="active":
            step(s,lambda a:dict(status="partial"),lambda q:dict(text="prep"))
        self.assertEqual(s["result"]["verified"],"abstain")
        self.assertEqual(len(s["events"]),2)
