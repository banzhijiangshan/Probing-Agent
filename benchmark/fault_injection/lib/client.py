"""MCP client for the isolated benchmark."""
import json
from urllib.request import Request, urlopen


class Probing:
    def __init__(self, port=18216):
        self.url = f"http://127.0.0.1:{port}/mcp"
        self.seq = 0
        self.headers = {"Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream"}
        response = self.rpc("initialize", dict(protocolVersion="2025-03-26",
                            capabilities={}, clientInfo=dict(name="probing-bench", version="1")))
        self.headers["MCP-Protocol-Version"] = response["protocolVersion"]
        self.rpc("notifications/initialized", {}, notify=True)
        names = [t["name"] for t in self.rpc("tools/list", {})["tools"]]
        print("MCP tools/list", names, flush=True)
        if not {"list_cluster_nodes", "cluster_query"}.issubset(names):
            raise RuntimeError("Missing MCP tools")

    def rpc(self, method, params, notify=False):
        self.seq += 1
        msg = dict(jsonrpc="2.0", method=method, params=params)
        if not notify:
            msg["id"] = self.seq
        req = Request(self.url, json.dumps(msg).encode(), self.headers)
        with urlopen(req, timeout=15) as res:
            if res.headers.get("Mcp-Session-Id"):
                self.headers["Mcp-Session-Id"] = res.headers["Mcp-Session-Id"]
            if notify:
                return
            if res.headers.get_content_type() == "application/json":
                reply = json.load(res)
            else:
                for line in res:
                    if line.startswith(b"data:") and line[5:].strip():
                        reply = json.loads(line[5:])
                        if reply.get("id") == self.seq:
                            break
                else:
                    raise RuntimeError("Missing MCP reply")
        if reply.get("id") != self.seq or "error" in reply:
            raise RuntimeError(reply.get("error", "MCP id mismatch"))
        return reply["result"]

    def call(self, name, **args):
        if name not in ("list_cluster_nodes", "cluster_query", "query"):
            raise ValueError(name)
        result = self.rpc("tools/call", dict(name=name, arguments=args))
        if result.get("isError"):
            raise RuntimeError(result["content"])
        return json.loads(result["content"][0]["text"])

