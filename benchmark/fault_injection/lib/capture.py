"""Capture a shared, label-free MCP replay for all models."""
import json
import time
from pathlib import Path
from client import Probing


def coverage(result, expected=2):
    nodes = result["nodes"]
    if (result["total"] != expected or sorted(n["rank"] for n in nodes) != list(range(expected))
            or any(n["world_size"] != expected or n["status"] != "running" or
                   not -1 <= time.time()-n["timestamp"]/1e6 <= 30 for n in nodes)):
        raise ValueError("incomplete membership")


def complete(r):
    m, frame = r["meta"],r["dataframe"]
    if (m["partial"] or m["nodes_failed"] or m["peer_batches_dropped"] or
            m["nodes_queried"] != 2 or frame["truncated"] or r.get("data_quality",{}).get("partial")):
        raise ValueError("incomplete query")
    rows = sorted(frame["rows"],key=lambda row:row["rank"])
    if [(r["rank"],r["_rank"]) for r in rows] != [(0,0),(1,1)]:
        raise ValueError("rank mismatch")
    return rows


def capture():
    feed = {}
    p = Probing()
    members = p.call("list_cluster_nodes")
    coverage(members)
    try:
        coverage(members, 3)
    except ValueError:
        print("Mismatched membership refused")
    else:
        raise AssertionError()
    fr = complete(p.call("cluster_query",cluster=True,sql=(
        "SELECT rank,state,COUNT(*) AS n,MAX(collective_seq_id) AS seq "
        "FROM python.torch_nccl_flight_record GROUP BY rank,state")))
    health = [(r["state"],r["n"],r["seq"]) for r in fr]
    if health[0]!=health[1] or health[0][0]!="completed" or health[0][1]<36:
        raise ValueError(health)
    print("Flight Recorder",health)
    for i in range(1,13):
        steps = []
        for field in ["prep_ms","wait_ms"]:
            sql = f"SELECT rank,{field},captured FROM python.bench_steps WHERE trial={i}"
            rows = complete(p.call("cluster_query",sql=sql,cluster=True))
            if any(not -1<=time.time()-r["captured"]<=1800 for r in rows):
                raise ValueError("expired experiment")
            steps.append(dict(tool="cluster_query",sql=sql,rows=[
                [r["rank"], round(r[field],2)] for r in rows]))
        feed[f"Trial{i}"]=steps
    coverage(p.call("list_cluster_nodes"))
    p = Probing(18226)
    for i in range(1,99):
        key = f"Job{i}"
        steps = []
        for fields in ["slot,hits,signals","slot,onset,initial"]:
            sql = f"SELECT {fields} FROM python.bench_alerts WHERE job='{key}' ORDER BY slot"
            frame = p.call("query",sql=sql)
            if frame["truncated"] or not 1<=len(frame["rows"])<=8:
                raise ValueError(key)
            steps.append(dict(tool="query",sql=sql,rows=[
                [r[f] for f in fields.split(",")] for r in frame["rows"]]))
        if [r[0] for r in steps[0]["rows"]] != [r[0] for r in steps[1]["rows"]]:
            raise ValueError("unmatched alerts")
        feed[key]=steps
    Path("/tmp/evidence.json").write_text(json.dumps(feed,ensure_ascii=False))
    print("MCP snapshot",len(feed),"cases")


if __name__=="__main__":
    capture()

