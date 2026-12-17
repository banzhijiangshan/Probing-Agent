"""Opt-in investigator retaining V9 validation and the frozen V8 execution policy."""
from ..v9 import Investigator as V9
from ..v9.sql import Resident, investigate
from .filter import Guard

class Investigator(V9):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.model=Guard()
