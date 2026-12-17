"""Fixed, read-only Probing queries. Never accept SQL from models or snapshots."""
import os
import time
from ..config import CONF
from ..verifier.completeness import Incomplete, complete, membership
from .mcp_client import MCPClient

# Per-peer limits. No unbounded stack dumps or tensor contents.
QUERIES = {
    "steps": "SELECT rank,iteration,captured,fetch_ms,compute_ms,dispatch_ms,ar_ms,allocated_mb,reserved_mb,total_mb,free_mb,ooms FROM python.training_steps ORDER BY iteration DESC LIMIT 24",
    "pulse": "SELECT rank,iteration,captured,phase,since FROM python.training_pulse ORDER BY captured DESC LIMIT 4",
    "memory": "SELECT ts,device_id,allocated_bytes,reserved_bytes,free_bytes,total_bytes FROM python.cuda_memory ORDER BY ts DESC LIMIT 24",
    "flight": "SELECT rank,snapshot_id,pg_id,collective_seq_id,profiling_name,state,time_created_ns,world_size FROM python.torch_nccl_flight_record WHERE is_p2p=0 ORDER BY snapshot_id DESC,record_id DESC LIMIT 24",
    "console": "SELECT rank,iteration,captured,prep,collective FROM python.console_steps ORDER BY iteration DESC LIMIT 12",
    "profile": "SELECT c.rank,c.capture_id,c.ended_at_us,c.wall_us,h.bucket_name,h.self_us FROM python.profile_capture c JOIN python.profile_hotspot h ON c.capture_id=h.capture_id AND c.rank=h.rank WHERE c.status='completed' AND c.truncated=0 AND h.bucket_kind='cpu_op' ORDER BY c.ended_at_us DESC,h.self_us DESC LIMIT 32",
}

class Snapshot:
    """Explicit replay reference time. Only measurements enter the agent."""
    def __init__(self, data, expected, at):
        self.data, self.expected, self.at = data, expected, at
        if type(expected) is not int or not 1 <= expected <= 4096:
            raise ValueError("expected rank count")
    def read(self, name):
        return self.data.get(name, [])
    def now(self):
        return self.at
    def check(self):
        if self.data.get("partial") or sorted(self.data.get("ranks",range(self.expected)))!=list(range(self.expected)):
            raise Incomplete("missing ranks")


class LiveSignals:
    client_type=MCPClient
    def __init__(self, url, expected):
        if type(expected) is not int or not 1 <= expected <= 4096:
            raise ValueError("expected rank count")
        self.expected=expected
        self.client=self.client_type(url, CONF["timeout_s"], os.getenv("PROBING_MCP_TOKEN"))
        self.identity=None
    def __enter__(self):
        self.client.__enter__()
        return self
    def __exit__(self,*args):
        self.client.close()
    def now(self):
        return time.time()
    def check(self):
        reply=self.client.call("list_cluster_nodes")
        membership(reply,self.expected)
        key=sorted((n["rank"],n.get("addr"),n.get("pid")) for n in reply["nodes"])
        if self.identity is not None and key!=self.identity:
            raise Incomplete("member changed")
        self.identity=key
    def read(self,name):
        reply=self.client.call("cluster_query",sql=QUERIES[name],cluster=True,limit=min(4096,32*self.expected))
        complete(reply)
        meta=reply["meta"]
        if meta.get("nodes_queried")!=self.expected or meta.get("partial") is not False:
            raise Incomplete("incomplete fanout")
        result=[]
        for row in reply["dataframe"]["rows"]:
            if row.get("rank",row["_rank"])!=row["_rank"]:
                raise Incomplete("rank disagreement")
            result.append(dict(row,rank=row["_rank"]))
        return result
