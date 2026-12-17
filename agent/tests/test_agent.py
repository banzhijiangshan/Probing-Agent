"""Runs with only the agent package and Python standard library."""
import ast,json,sys,unittest,tempfile,time
from pathlib import Path
from unittest.mock import patch
from agent.agent import DiagnosisAgent,begin,step
from agent.config import ROOT,digest
from agent.memory.episodic import Archive
from agent.models.base import build
from agent.planner.planner import ask
from agent.planner.action_selector import parse
from agent.tools.probing import Probing
from agent.tools.mcp_client import MCPClient
from agent.tools.sql import timing
from agent.verifier.completeness import membership,complete,window,Incomplete

class Fake:
    profile="live"

    def read(self,action="initial",first=None):
        data={"initial":{"first":100,"rank0_collective_ms":[80,0,1]},
              "prep":[[0,80],[80,0],[0,0]],"wait":[[80,0],[0,80],[1,1]]}
        return dict(status="ok",data=data[action])


class Tests(unittest.TestCase):
    def test_boundaries(self):
        for f in ROOT.rglob("*.py"):
            for n in ast.walk(ast.parse(f.read_text())):
                names=([n.module] if isinstance(n,ast.ImportFrom) and not n.level else
                       [x.name for x in n.names] if isinstance(n,ast.Import) else [])
                self.assertTrue(all(k.split(".")[0] in sys.stdlib_module_names |
                              {"agent","torch","transformers"} for k in names),f)

    def test_timing(self):
        state=DiagnosisAgent(Fake()).investigate(mode="rule")
        self.assertEqual(state["result"]["verified"],"mixed")
        self.assertEqual(state["remaining"],4)
        self.assertFalse(state["proposal"]["executed"])
        with tempfile.TemporaryDirectory() as d:
            archive=Archive(d)
            self.assertEqual(archive.load(archive.store(state)),state)

    def test_no_model(self):
        self.assertIsNone(build("rule",None))
        with self.assertRaises(ValueError):
            build("openai","name")

    def test_api_models(self):
        for provider in ("openai","vllm"):
            model=build(provider,"local","http://127.0.0.1:9000/v1")
            with patch("agent.models.openai.build_opener") as fake:
                r=fake.return_value.open.return_value.__enter__.return_value
                r.read.return_value=b'{"choices":[{"message":{"content":"wait"}}]}'
                self.assertEqual(model(dict(prompt="q",limit=3)),{"text":"wait"})
                req=fake.return_value.open.call_args.args[0]
                self.assertEqual(json.loads(req.data)["model"],"local")

    def test_missing(self):
        with self.assertRaises(Incomplete):
            membership(dict(total=1,nodes=[dict(rank=0)]),2)
        with self.assertRaises(Incomplete):
            complete({"meta":{"partial":True}})
        with self.assertRaises(Incomplete):
            window([{"captured":time.time()-60}])
        with self.assertRaises(ValueError):
            Probing("http://localhost",3,"python.table")

    def test_no_writes(self):
        p=MCPClient("http://localhost")
        p.tools={"eval_python","set_config","run_skill"}
        for name in p.tools:
            with self.assertRaises(ValueError):
                p.call(name)
        with self.assertRaises(ValueError):
            timing("python.foo; DELETE","prep",1)

    def test_health_incomplete(self):
        src=Fake()
        src.read=lambda: (_ for _ in ()).throw(Incomplete("bad members"))
        s=DiagnosisAgent(src).investigate(mode="rule")
        self.assertEqual(s["events"],[])
        self.assertEqual(s["result"]["missing"]["initial"],"partial")
        self.assertEqual(s["result"]["verified"],"abstain")

    def test_conflict(self):
        s=begin(Fake().read()["data"],source="live")
        step(s,Fake().read,manual="prep")
        step(s,lambda a:dict(status="ok",data=[[80,0],[0,0],[1,1]]),manual="wait")
        step(s,None,manual="late1")
        self.assertEqual(s["result"]["reason"],"unsupported")

    def test_exhaustion(self):
        s=DiagnosisAgent(Fake()).investigate(mode="rule",budget=1)
        self.assertEqual(s["result"]["reason"],"budget_exhausted")
        self.assertEqual(s["result"]["verified"],"abstain")

    def test_stale(self):
        s=begin(Fake().read()["data"],source="live")
        s["probe"]={"expires":time.time()-1}
        step(s,self.fail)
        self.assertEqual(s["result"]["reason"],"stale")

    def test_private(self):
        s=begin(Fake().read()["data"],source="live",mode="letter")
        h=digest(ask(s))
        s.update(gold="private",case="hidden")
        self.assertEqual(h,digest(ask(s)))
        s["seed"]+=1
        self.assertNotEqual(h,digest(ask(s)))

    def test_invalid(self):
        for value in ('[]','{"action":"prep","action":"wait"}','{"action":"no"}'):
            self.assertIsNone(parse("json",value,{"A":"prep"}))
        s=DiagnosisAgent(Fake(),lambda q:{"text":"bad"}).investigate(mode="json")
        self.assertEqual(s["result"]["reason"],"invalid_output")

    def test_failed_cost(self):
        s=begin({},source="live",budget=2)
        def fail(_):
            raise TimeoutError
        step(s,fail,manual="wait")
        self.assertEqual(s["remaining"],1)
        self.assertEqual(s["analysis"]["evidence_status"]["wait"],"timeout")
        for a in ("wait","set_config"):
            with self.assertRaises(ValueError):
                step(s,self.fail,manual=a)

    def test_contradictory_measurements(self):
        s=begin({"allreduce_ms_rounded":80},source="replay")
        step(s,lambda a:dict(status="ok",data={"compute_ms":0.3}),manual="phases")
        step(s,lambda a:dict(status="ok",data={"hits":{"compute":42}}),manual="sample")
        step(s,None,manual="compute")
        self.assertEqual(s["analysis"]["uncertainty"],"conflict")
        self.assertEqual(s["result"]["verified"],"abstain")

    def test_register(self):
        from agent.tools.registry import register,Profile,PROFILES,TOOLS,NAMES
        with patch.dict(PROFILES),patch.dict(TOOLS),patch.dict(NAMES):
            profile=Profile({"read_lag":1},("delayed","abstain"),"Lag check",
                            lambda s:"delayed" if s["events"] else "abstain")
            register("lag",profile,tools={"read_lag":"Lag"},answers={"delayed":"Delayed"})
            s=begin({},source="lag",mode="rule")
            step(s,lambda a:dict(status="ok",data={"ms":75}))
            step(s,None)
            self.assertEqual(s["result"]["verified"],"delayed")

