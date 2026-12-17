"""Import in each worker before publishing complete windows with Step.append_many."""
from dataclasses import dataclass
from probing.core import table


@table('investigate_steps')
@dataclass
class Step:
    rank:int=0
    segment:int=0
    tick:int=0
    captured:int=0
    job_scope:str=''
    ar_ms:float=0.
    observer_ms:float=0.
    fetch_ms:float=0.
    compute_ms:float=0.
    dispatch_ms:float=0.
