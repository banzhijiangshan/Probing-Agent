"""CLI and MCP stdio facade over the same private API."""
import argparse,sys,http.client,socket,json,re,time
from . import STATE,ROOT,CONF,dump

def api(path,body=None):
    c=http.client.HTTPConnection("localhost")
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(750)
        sock.connect(str(STATE/"api.sock"))
        c.sock=sock
        c.request("GET" if body is None else "POST","/v1/"+path,
                  None if body is None else dump(body).encode(),{"Content-Type":"application/json"})
        r=c.getresponse()
        obj=json.load(r)
        if r.status!=200:
            raise ValueError(obj.get("error","request failed"))
        return obj


def invoke(op,args):
    args=dict(args)
    if op in ("health","catalog","sessions","benchmarks") and not args:
        return api(op)
    if op in ("create","investigate"):
        s=api("sessions",args)
        if op=="create" or s["status"]!="active":
            return s
        return api("sessions/"+s["id"]+"/run",{})
    sid=args.pop("id","")
    if not re.fullmatch("[a-f0-9]{32}",sid):
        raise ValueError("invalid session")
    path="sessions/"+sid
    if op in ("get","report") and not args:
        return api(path+("/report" if op=="report" else ""))
    if op in ("step","run","cancel"):
        return api(path+"/"+op,args)
    raise ValueError("invalid arguments")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("op",choices=["mcp","health","catalog","sessions","benchmarks","create","investigate",
                                "step","get","run","report","cancel","watch"])
    p.add_argument("id",nargs="?")
    for arg in ("source","question","mode","profile","action"):
        p.add_argument("--"+arg)
    for arg in ("trial","capture","seed","budget"):
        p.add_argument("--"+arg,type=int)
    p.add_argument("--count",type=int,default=1)
    p.add_argument("--interval",type=int,default=15)
    p.add_argument("--threshold",type=float,default=40)
    a=p.parse_args()
    if a.op=="mcp":
        from .mcp import mcp
        return mcp(invoke)
    args={k:v for k,v in vars(a).items() if k not in ("op","count","interval","threshold") and v is not None}
    if a.op in ("create","investigate","watch"):
        args.setdefault("mode","rule" if args.get("source")=="training" else "baseline")
    if a.op=="watch":
        if not (1<=a.count<=1000 and a.interval>=5 and 0<a.threshold<=60000):
            p.error("invalid watch limits")
        args["source"]="live"
        seen=set()
        for i in range(a.count):
            if i:
                time.sleep(a.interval)
            s=invoke("create",args)
            if s["status"]=="active":
                first=s["initial"]["first"]
                trigger=max(s["initial"]["rank0_collective_ms"])>=a.threshold and first not in seen
                seen.add(first)
                s=invoke("run" if trigger else "cancel",dict(id=s["id"]))
            print(dump(s),flush=True)
        return
    try:
        result=invoke(a.op,args)
        print(result["markdown"] if a.op=="report" else dump(result))
    except (ValueError,OSError) as exc:
        p.error(str(exc))
