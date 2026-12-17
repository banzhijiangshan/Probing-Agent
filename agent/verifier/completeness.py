"""Fail closed on missing members, partial results, stale or misaligned evidence."""
import time
from ..config import CONF


class Incomplete(ValueError):
    pass


def membership(result, expected):
    nodes=result["nodes"]
    ranks=sorted(n["rank"] for n in nodes)
    if (expected<1 or result["total"]!=expected or ranks!=list(range(expected)) or
        any(n["world_size"]!=expected or n["status"]!="running" or
            not -1<=time.time()-n["timestamp"]/1e6<=CONF["heartbeat_s"] for n in nodes)):
        raise Incomplete(f"expected {expected} fresh members, observed {ranks}")
    return ranks


def complete(result):
    meta=result.get("meta",{})
    quality=result.get("data_quality",{})
    if (result.get("truncated") or result.get("dataframe",{}).get("truncated")
            or quality.get("partial") or quality.get("partial_cluster_fanout")
            or meta.get("nodes_failed") or meta.get("partial") or meta.get("peer_batches_dropped")):
        raise Incomplete("partial or truncated")


def window(rows):
    if not rows or any(not -1<=time.time()-r["captured"]<=CONF["window_s"] for r in rows):
        raise Incomplete("stale window")
    return min(r["captured"] for r in rows)+CONF["window_s"]

