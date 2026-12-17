"""Read completed step windows via the standard TorchProbe table, without writes."""
from math import isfinite
from agent.verifier.completeness import complete, Incomplete

def step_window(session, last, count=6):
    """Caller supplies a recent step watermark from this training job's progress."""
    n=session.expected
    if (type(last) is not int or type(count) is not int or type(n) is not int
            or n<1 or count<1 or last<count-1 or count*n>4095):
        raise ValueError('invalid window')
    session.check()
    first=last-count+1
    sql=('SELECT local_step,step_duration_sec,is_shadow,sampled '
         'FROM python.torch_step_timing '
         f'WHERE local_step BETWEEN {first} AND {last}')
    reply=session.client.call('cluster_query',sql=sql,cluster=True,limit=n*count+1)
    complete(reply)
    if reply['meta'].get('nodes_queried')!=n or reply['meta'].get('partial') is not False:
        raise Incomplete('incomplete fanout')
    values={}
    for row in reply['dataframe']['rows']:
        key=row['_rank'],row['local_step']
        t=row['step_duration_sec']
        if (not all(type(v) is int for v in key) or key in values
                or not 0<=key[0]<n or not first<=key[1]<=last
                or type(t) not in (int,float) or not isfinite(t) or t<=0
                or row['is_shadow'] not in (0,1) or row['sampled'] not in (0,1)):
            raise Incomplete('invalid step timing')
        values[key]=(t,row['is_shadow'],row['sampled'])
    if len(values)!=n*count:
        raise Incomplete('missing rank or step')
    # These are wall times. They cannot identify a late sender or a stage.
    return values
