"""Optional same-host bridge for a job-private /dev/shm directory."""
from pathlib import Path
import json
import os
from ..v5.mcp import ProbingSource


def receipt(root, scope, rank, segment, costs):
    """Publish the measured synchronous observer time for six steps per rank."""
    path = Path(root)/f'exposure.{segment%2}.{rank}'
    tmp = path.with_suffix(f'.{rank}.part')
    tmp.write_text(json.dumps([scope,segment,rank,costs],allow_nan=False))
    os.replace(tmp,path)


class Source(ProbingSource):
    def __init__(self, client, segment, *, root, scope, **kwargs):
        super().__init__(client,segment,**kwargs)
        self.root,self.scope = Path(root),scope

    def exposure(self, segment):
        out = {}
        for k in (0,1):
            tag,cut,r,costs = json.loads((self.root/f'exposure.{segment%2}.{k}').read_text())
            if (tag,cut,r)!=(self.scope,segment,k) or len(costs)!=6:
                raise ValueError('misaligned observer receipt')
            out.update({(k,t):v for t,v in enumerate(costs)})
        return out
