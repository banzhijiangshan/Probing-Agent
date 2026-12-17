"""Private HTTP composition root."""
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingUnixStreamServer
import threading,json,os,re,time,uuid,logging,signal,fcntl
from .. import ROOT,STATE,CONF,dump,RESULTS,CAPTURES
from ..sessions import recent,persist,load_session
from .sources import create,executor,MASKS
from agent.agent import step
from agent.core.state import MODES
from agent.tools.registry import TOOLS,NAMES
from agent.reporter import report
from agent.models.qwen import Qwen

SOCK=STATE/"api.sock"
busy=threading.Lock()
model=None

class RulesOnly:
    info={"model":"规则诊断","device":"CPU"}
    def __call__(self,request):
        raise ValueError("model not configured")


def catalog():
    sources=[]
    for i,run in enumerate(CONF["captures"]):
        backend=(CAPTURES/run/"backend").read_text().strip()
        sources.append(dict(capture=i,backend=backend,run=run))
    return dict(modes=MODES,tools=TOOLS,answers=NAMES,captures=sources,profiles=list(MASKS),
                defaults={**CONF,"model":model.info["model"],"mode":"baseline"},rule_only=isinstance(model, RulesOnly),
                live=os.getenv("AGENT_LIVE_LABEL") or ("CPU · Gloo" if CONF["live"]=="cpu" else "Ascend · HCCL"))



def dispatch(method,path,body):
    if method=="GET":
        if path=="/health":
            return dict(ok=True,worker=model.info,busy=busy.locked(),version=1)
        if path=="/catalog":
            return catalog()
        if path=="/sessions":
            return recent()
        if path=="/benchmarks":
            return [p.parent.name for p in sorted(RESULTS.glob("bench-*/metrics.json"),reverse=True)]
        if re.fullmatch("/benchmarks/bench-[0-9]+",path):
            return json.loads((RESULTS/path.split("/")[-1]/"metrics.json").read_text())
        if path=="/openapi.json":
            return json.loads((ROOT/"openapi.json").read_text())
        match=re.fullmatch("/sessions/([^/]+)(/report)?",path)
        if match:
            s=load_session(match[1])
            return dict(markdown=report(s)) if match[2] else s
        raise FileNotFoundError()
    if not isinstance(body,dict):
        raise ValueError("object required")
    if path=="/sessions":
        if set(body)-{"source","capture","trial","profile","mode","budget","seed","question"}:
            raise ValueError("unknown field")
        rule_only=isinstance(model, RulesOnly)
        mode=body.get("mode","rule" if rule_only else "baseline")
        if rule_only and mode!="rule":
            raise ValueError("model not configured")
        if body.get("source")=="training":
            from agent.tools.probing import Probing
            from agent.agent import DiagnosisAgent
            if mode not in ("baseline","rule") or set(body)-{"source","question","mode","budget"}:
                raise ValueError("training accepts rule or baseline, question and budget")
            observer=Probing(os.environ["PROBING_MCP_URL"],int(os.getenv("AGENT_EXPECTED_RANKS",CONF["expected"])))
            options=dict(question=body.get("question","检查训练状态"),budget=body.get("budget",6),
                         stall=float(os.getenv("AGENT_STALL_SECONDS","30")))
            planner=model if mode=="baseline" else None
            if os.getenv("AGENT_NATIVE")=="1":
                from agent_research.v13.native import training
                s=training(observer.url,observer.expected,model=planner,**options)
            else:
                s=DiagnosisAgent(observer,planner).diagnose(**options)
        else:
            s=create(**dict(dict(mode=mode,budget=CONF["default_budget"],seed=CONF["seed"]),**body))
        s["id"]=uuid.uuid4().hex
        persist(s)
        return s
    match=re.fullmatch("/sessions/([a-f0-9]{32})/(step|run|cancel)",path)
    if not match:
        raise FileNotFoundError()
    sid,cmd=match.groups()
    if body and (cmd!="step" or set(body)!={"action"} or not isinstance(body["action"],str)):
        raise ValueError("unexpected fields")
    s=load_session(sid)
    if s["status"]!="active":
        raise ValueError("session closed")
    if cmd=="cancel":
        s["status"]="cancelled"
        persist(s)
        return s
    execute=executor(s)
    while s["status"]=="active":
        step(s,execute,model,body.get("action"))
        persist(s)
        if cmd=="step":
            break
    return s


class Handler(BaseHTTPRequestHandler):
    def address_string(self):
        return "unix"

    def send(self,code,data,kind="application/json"):
        raw=data if isinstance(data,bytes) else dump(data).encode()
        self.send_response(code)
        self.send_header("Content-Type",kind+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'self'; object-src 'none'; frame-ancestors 'none'")
        self.send_header("Content-Length",str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        static={"/":("index.html","text/html"),"/app.js":("app.js","text/javascript"),"/style.css":("style.css","text/css")}
        if self.path in static:
            file,kind=static[self.path]
            return self.send(200,(ROOT.parent/"web"/file).read_bytes(),kind)
        self.api()

    def do_POST(self):
        self.api()

    def api(self):
        if not self.path.startswith("/v1/"):
            return self.send(404,dict(error="not found"))
        locked=False
        try:
            body=None
            if self.command=="POST":
                if self.headers.get_content_type()!="application/json":
                    raise ValueError("JSON only")
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=4096:
                    raise ValueError("request size")
                body=json.loads(self.rfile.read(n))
                locked=busy.acquire(False)
                if not locked:
                    return self.send(409,dict(error="busy"))
            data=dispatch(self.command,self.path[3:],body)
        except FileNotFoundError:
            return self.send(404,dict(error="not found"))
        except (ValueError,TypeError,KeyError) as err:
            return self.send(400,dict(error=str(err)))
        except Exception:
            logging.exception("operation failed")
            return self.send(503,dict(error="worker or data source unavailable"))
        finally:
            if locked:
                busy.release()
        self.send(200,data)


def serve():
    os.umask(0o077)
    with (STATE/"server.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if SOCK.is_socket():
            SOCK.unlink()
        with ThreadingUnixStreamServer(str(SOCK),Handler) as srv:
            srv.daemon_threads=False
            SOCK.chmod(0o600)
            signal.signal(signal.SIGTERM,lambda *_:threading.Thread(target=srv.shutdown).start())
            try:
                global model
                from agent.models.local import Local
                path=os.getenv("AGENT_MODEL_SOCKET")
                if os.getenv("AGENT_RULE_ONLY")=="1":
                    model=RulesOnly()
                else:
                    model=Local(path) if path else Qwen(os.environ["AGENT_MODEL"])
                model.info["model"]=os.getenv("AGENT_MODEL_NAME",model.info["model"])
                (STATE/"server.pid").write_text(str(os.getpid()))
                srv.serve_forever()
            finally:
                srv.server_close()
                SOCK.unlink(missing_ok=True)
                (STATE/"server.pid").unlink(missing_ok=True)

