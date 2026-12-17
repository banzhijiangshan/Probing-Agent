"""Requires the remote service and the private live demo."""
import unittest,json,sys,subprocess
from server.client import api,invoke
from benchmark import STATE
from server import dump
from benchmark.evaluation.grade import audit

class Regression(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(api("health")["version"],1)
        self.assertIn("/v1/sessions/{id}/step",api("openapi.json")["paths"])
        for body in ({"sql":"DELETE"},{"action":"set_config"},{"trial":555},{"source":"unknown"}):
            with self.assertRaises(ValueError):
                api("sessions",body)

    def test_manual_resume(self):
        s=invoke("create",dict(trial=3,profile="O04",mode="rule"))
        sid=dict(id=s["id"])
        self.assertEqual(invoke("step",dict(**sid,action="phases"))["remaining"],4)
        with self.assertRaises(ValueError):
            invoke("step",dict(**sid,action="phases"))
        self.assertEqual(invoke("get",sid)["remaining"],4)
        self.assertEqual(invoke("run",sid)["result"]["verified"],"compute")
        self.assertIn("compute",invoke("report",sid)["markdown"])

    def test_cancel(self):
        sid=dict(id=invoke("create",{})["id"])
        self.assertEqual(invoke("cancel",sid)["status"],"cancelled")
        with self.assertRaises(ValueError):
            invoke("step",sid)

    def test_mcp(self):
        messages=[("initialize",{"protocolVersion":"2025-03-26"}),("tools/list",{}),
               ("tools/call",dict(name="investigate",arguments=dict(mode="rule",trial=3))),
               ("tools/call",dict(name="eval_python",arguments={}))]
        payload="".join(dump(dict(jsonrpc="2.0",id=i,method=m,params=p))+"\n"
                        for i,(m,p) in enumerate(messages))
        r=subprocess.run([sys.executable,"-m","server","mcp"],input=payload,
                    capture_output=True,check=True,text=True,timeout=30)
        a,b,c,d=[json.loads(line) for line in r.stdout.splitlines()]
        self.assertEqual(a["result"]["protocolVersion"],"2025-03-26")
        self.assertEqual(len(b["result"]["tools"]),11)
        self.assertEqual(json.loads(c["result"]["content"][0]["text"])["result"]["verified"],"compute")
        self.assertIn("error",d)

    def test_live_mcp(self):
        s=invoke("investigate",dict(source="live",mode="rule"))
        self.assertEqual(s["probe"]["status"],"ok")
        self.assertEqual(s["result"]["used"],["prep","wait"])
        self.assertEqual(invoke("create",{"source":"live"})["initial"]["ranks"],[0,1])

    def test_live_model(self):
        for mode in ("letter","json","free"):
            s=invoke("investigate",dict(mode=mode,trial=3))
            self.assertEqual(s["status"],"done")
            self.assertEqual(s["events"][0]["by"],"model")
            self.assertGreaterEqual(s["remaining"],0)

    def test_audit(self):
        for name in api("benchmarks"):
            metrics=api("benchmarks/"+name)
            self.assertEqual(len(audit(STATE/name)[1]),metrics["manifest"]["episodes"])

    def test_baseline(self):
        self.assertIn("baseline", api("catalog")["modes"])
        self.assertEqual(api("catalog")["defaults"]["model"], api("health")["worker"]["model"])
        s=invoke("investigate",dict(trial=3,profile="O01",question="为什么 AllReduce 耗时变长？"))
        self.assertEqual(s["mode"],"baseline")
        self.assertTrue(s["basis"])
        self.assertIn(s["basis"][0], invoke("report",dict(id=s["id"]))["markdown"])
        self.assertTrue(any("observation" in e for e in s["events"]))
        self.assertTrue(any(e["by"]=="model" for e in s["events"]))

