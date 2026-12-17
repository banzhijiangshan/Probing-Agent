"""Get the evidence via real MCP before any replay masking."""
import json
from pathlib import Path
import time
from capture import coverage
from client import Probing

p=Probing()
members=p.call("list_cluster_nodes")
coverage(members,2)
all_rows=[]
meta=[]
for i in range(1,21,4):
    sql=(f"SELECT rank,trial,tick,fetch_ms,compute_ms,dispatch_ms,ar_ms,fetch_hits,"
         f"compute_hits,dispatch_hits,captured FROM python.active_steps WHERE trial BETWEEN {i} AND {i+3}")
    r=p.call("cluster_query",sql=sql,cluster=True,limit=100)
    m,f=r["meta"],r["dataframe"]
    if (m["nodes_queried"]!=2 or m["partial"] or m["nodes_failed"] or m["peer_batches_dropped"]
            or r.get("data_quality",{}).get("partial") or f["truncated"]):
        raise RuntimeError(m)
    meta.append(dict(sql=sql,meta=m,rows=len(f["rows"])))
    for row in f["rows"]:
        if row["rank"]!=row["_rank"] or not -1<=time.time()-row["captured"]<120:
            raise RuntimeError("stale or conflicting source")
        all_rows.append({k:v for k,v in row.items() if not k.startswith("_")})
coverage(p.call("list_cluster_nodes"),2)
if sorted((x["trial"],x["tick"],x["rank"]) for x in all_rows)!=[
        (i,t,r) for i in range(1,21) for t in range(5) for r in (0,1)]:
    raise RuntimeError(f"invalid capture, {len(all_rows)} rows")
Path("timings.json").write_text(json.dumps(all_rows,indent=1))
Path("mcp.json").write_text(json.dumps(meta,indent=1))
print("MCP capture",len(all_rows),"rows",len(meta),"queries")

