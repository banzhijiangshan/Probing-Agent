"""Live observer over public Probing MCP. Independent of deployment and inference."""
import math
import os
from .mcp_client import MCPClient
from .sql import timing
from ..skills.health import overview
from ..verifier.completeness import Incomplete,complete,membership,window
from ..config import CONF


class Probing:
    def __init__(self, url, expected=2, table=None, client=MCPClient):
        if type(expected)!=int or expected<1 or (table and expected!=2):
            raise ValueError("timing requires two members, health requires a positive count")
        self.url,self.expected,self.table,self.client=url,expected,table,client
        self.profile="live" if table else "health"

    def read(self, action="initial", first=None):
        with self.client(self.url,CONF["timeout_s"],os.getenv("PROBING_MCP_TOKEN")) as p:
            ranks=membership(p.call("list_cluster_nodes"),self.expected)
            obs=dict(status="ok",mcp=p.trace)
            if not self.table:
                if action=="initial":
                    obs.update(data=dict(ranks=ranks,expected=self.expected,scope="membership"))
                elif action=="overview":
                    report,obs["data"]=overview(p)
                    complete(report)
                else:
                    raise ValueError("unknown action")
            else:
                sql=timing(self.table,action,first)
                if action=="initial":
                    result=p.call("query",sql=sql)
                    complete(result)
                    rows=result["rows"][::-1]
                    obs["expires"]=window(rows)
                    first=int(rows[0]["iteration"])
                    if [x["iteration"] for x in rows]!=list(range(first,first+3)):
                        raise Incomplete("step alignment")
                    ms=values(rows,"collective")
                    obs.update(data=dict(first=first,ranks=ranks,steps=3,rank0_collective_ms=ms))
                else:
                    result=p.call("cluster_query",sql=sql,cluster=True)
                    complete(result)
                    if result["meta"]["nodes_queried"]!=self.expected:
                        raise Incomplete("unexpected rank count")
                    rows=sorted(result["dataframe"]["rows"],key=lambda x:(x["iteration"],x["rank"]))
                    if [(x["iteration"],x["rank"],x["_rank"]) for x in rows]!=[
                            (i,r,r) for i in range(first,first+3) for r in (0,1)]:
                        raise Incomplete("rank alignment")
                    obs["expires"]=window(rows)
                    ms=values(rows,"prep" if action=="prep" else "collective")
                    obs["data"]=[ms[i:i+2] for i in range(0,6,2)]
            membership(p.call("list_cluster_nodes"),self.expected)
            return obs


def values(rows,key):
    numbers=[r[key] for r in rows]
    if any(not math.isfinite(x) or x<0 for x in numbers):
        raise Incomplete("invalid timings")
    return [round(x,3) for x in numbers]
