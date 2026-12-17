import json,sys
from .. import ROOT,dump

def mcp(invoke):
    tools=json.loads((ROOT/"tools.json").read_text())
    for line in sys.stdin:
        msg={}
        try:
            msg=json.loads(line)
            if not isinstance(msg,dict):
                msg={}
                raise ValueError("request object required")
            if "id" not in msg:
                continue
            method=msg.get("method")
            params=msg.get("params",{})
            if method=="initialize":
                version=params.get("protocolVersion")
                result=dict(protocolVersion=version if version in ("2025-03-26","2025-06-18","2025-11-25") else "2025-03-26",
                     capabilities=dict(tools={}),serverInfo=dict(name="probing-investigator",version="1.0"))
            elif method=="ping":
                result={}
            elif method=="tools/list":
                result=dict(tools=tools)
            elif method=="tools/call" and params.get("name") in [t["name"] for t in tools]:
                try:
                    data=invoke(params["name"],params.get("arguments",{}))
                    result=dict(content=[dict(type="text",text=dump(data))],isError=False)
                except (ValueError,OSError,TypeError) as exc:
                    result=dict(content=[dict(type="text",text=str(exc))],isError=True)
            else:
                raise LookupError("unknown method or tool")
            reply=dict(result=result)
        except (LookupError,ValueError,TypeError,AttributeError) as exc:
            reply=dict(error=dict(code=-32601 if isinstance(exc,LookupError) else -32602,message=str(exc)))
        print(dump(dict(jsonrpc="2.0",id=msg.get("id"),**reply)),flush=True)



