"""Short Python main-thread stack bursts, reduced locally before distributed SQL."""
from dataclasses import dataclass
import select
import sys
import threading
import time
from agent.verifier.completeness import Incomplete, complete

STAGE = {'read_batch':'fetch', 'get_batch':'fetch', '__next__':'fetch', '_next_data':'fetch',
         'forward':'compute', 'backward':'compute', 'dispatch':'dispatch', 'prepare_bucket':'dispatch'}
WAIT = {'all_reduce', 'all_gather', 'reduce_scatter', 'reduce_gradients', 'barrier'}

NAMES = set(STAGE) | WAIT
OFFSETS = (.014, .037, .061, .087, .114, .142)


def publisher():
    from probing.core import table
    @table('investigate_stacks', capacity_bytes=1024*1024)
    @dataclass
    class Sample:
        rank:int=0
        job_scope:str=''
        segment:int=0
        capture:int=0
        tick:int=0
        at_ns:int=0
        symbols:str=''
    return Sample


def symbols():
    frame = sys._current_frames().get(threading.main_thread().ident)
    if frame is None:
        raise RuntimeError('no training thread')
    seen = set()
    for _ in range(48):
        if frame.f_code.co_name in NAMES:
            seen.add(frame.f_code.co_name)
        frame = frame.f_back
        if frame is None:
            break
    return ','.join(sorted(seen))


def collect(conn, row, rank, scope, segment, end):
    start = time.monotonic()
    if end-start <= OFFSETS[-1]:
        raise TimeoutError('no time for sampling')
    conn.send(b'ready')
    rows = []
    for tick, offset in enumerate(OFFSETS):
        if select.select([conn],[],[],max(0.,start+offset-time.monotonic()))[0]:
            return
        if time.monotonic() >= end:
            raise TimeoutError('sampling expired')
        rows.append(row(rank,scope,segment,int(end*1e6),tick,time.monotonic_ns(),symbols()))
    row.append_many(rows)


def read(client, scope, segment, start, end):
    token = int(end*1e6)
    sql = ('SELECT rank,job_scope,segment,capture,tick,at_ns,symbols '
           f'FROM python.investigate_stacks WHERE capture={token}')
    reply = client.call('cluster_query',sql=sql,cluster=True,limit=13)
    complete(reply)
    meta = reply['meta']
    rows = reply['dataframe']['rows']
    if meta['nodes_queried']!=2 or meta['partial'] is not False or len(rows)!=12:
        raise Incomplete('invalid sample count')
    index = {}
    for row in rows:
        r,t,ns = row['_rank'],row['tick'],row['at_ns']
        names = set(filter(None,row['symbols'].split(',')))
        if (any(type(row[k]) is not int for k in ('_rank','rank','tick','at_ns','segment','capture'))
                or r!=row['rank'] or r not in (0,1) or not 0<=t<6 or (r,t) in index
                or not start<=ns/1e9<=end or row['job_scope']!=scope or row['segment']!=segment
                or row['capture']!=token or not names<=NAMES):
            raise Incomplete('wrong stack receipt')
        index[r,t] = ns,names
    for t in range(6):
        if abs(index[0,t][0]-index[1,t][0])>10_000_000 or any(
                t and index[r,t][0]-index[r,t-1][0]<5_000_000 for r in (0,1)):
            raise Incomplete('skewed or coalesced samples')
    return [(index[0,t][1],index[1,t][1]) for t in range(6)]
