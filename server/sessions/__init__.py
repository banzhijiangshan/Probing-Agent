import time,re,json
from .. import STATE,save
from agent.planner.planner import menu
SESS=STATE/"sessions"
SESS.mkdir(exist_ok=True)

def session_path(sid):
    if not re.fullmatch("[a-f0-9]{32}",sid):
        raise ValueError("invalid id")
    return SESS/(sid+".json")


def persist(s):
    if s["mode"] == "baseline" and s.get("result"):
        from agent.reporter.explain import explain
        s["basis"] = explain(s)
    s["updated"]=time.time()
    s["available"]=menu(s)[0] if s["status"]=="active" else {}
    save(session_path(s["id"]),s)


def load_session(sid):
    return json.loads(session_path(sid).read_text())



def recent():
    files=sorted(SESS.glob("*.json"),key=lambda p:p.stat().st_mtime,reverse=True)
    return [dict(id=p.stem,**{k:s[k] for k in ("question","source","status","mode","updated")})
            for p in files[:60] for s in [json.loads(p.read_text())]]
