"""Minimal synchronous MCP Streamable HTTP client for Probing."""
import json
from contextlib import suppress
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler, ProxyHandler

READ = {"query", "cluster_query", "list_cluster_nodes", "list_skills",
        "plan_skill", "run_skill", "describe_tables"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class MCPClient:
    approved_skills=frozenset({"health_overview"})

    def __init__(self, url, timeout=15, token=None):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
            raise ValueError("expected HTTP(S) MCP endpoint")
        self.url, self.timeout, self.seq = url, timeout, 0
        self.headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if token:
            self.headers["Authorization"] = "Bearer " + token
        self.transport = build_opener(ProxyHandler({}), NoRedirect())
        self.trace = []

    def rpc(self, method, params, notify=False):
        self.seq += 1
        body = dict(jsonrpc="2.0", method=method, params=params)
        if not notify:
            body["id"] = self.seq
        request = Request(self.url, json.dumps(body).encode(), self.headers)
        with self.transport.open(request, timeout=self.timeout) as res:
            if res.headers.get("Mcp-Session-Id"):
                self.headers["Mcp-Session-Id"] = res.headers["Mcp-Session-Id"]
            if notify:
                return
            if res.headers.get_content_type()=="application/json":
                reply = json.load(res)
            else:
                for line in res:
                    if line.startswith(b"data:") and line[5:].strip():
                        reply = json.loads(line[5:])
                        if reply.get("id")==self.seq:
                            break
                else:
                    raise RuntimeError("no matching MCP response")
        if reply.get("id")!=self.seq or "error" in reply:
            raise RuntimeError("MCP request failed: "+method)
        return reply["result"]

    def __enter__(self):
        try:
            info = self.rpc("initialize", dict(protocolVersion="2025-03-26", capabilities={},
                           clientInfo=dict(name="standalone-investigator",version="1")))
            self.headers["MCP-Protocol-Version"] = info["protocolVersion"]
            self.rpc("notifications/initialized", {}, True)
            self.tools = READ.intersection(t["name"] for t in self.rpc("tools/list", {})["tools"])
            self.trace.append(dict(tool="tools/list", result=sorted(self.tools)))
            return self
        except Exception:
            self.close()
            raise

    def call(self, name, **arguments):
        if name not in READ or name not in self.tools:
            raise ValueError("tool unavailable: "+name)
        if name in ("run_skill","plan_skill") and arguments.get("skill_id") not in self.approved_skills:
            raise ValueError("unapproved skill")
        self.trace.append(dict(tool=name,arguments=arguments))
        r = self.rpc("tools/call", dict(name=name, arguments=arguments))
        if r.get("isError"):
            raise RuntimeError("tool failure: "+name)
        if "structuredContent" in r:
            return r["structuredContent"]
        return json.loads(r["content"][0]["text"])

    def close(self):
        if "MCP-Session-Id" in self.headers:
            with suppress(OSError):
                self.transport.open(Request(self.url, method="DELETE", headers=self.headers),
                                    timeout=2).close()
            self.headers.pop("MCP-Session-Id")

    def __exit__(self, *args):
        self.close()
