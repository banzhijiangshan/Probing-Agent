import os
from pathlib import Path
from agent.config import CONF as POLICY,dump,save
from benchmark import CONF as BENCH,STATE as RESULTS,CAPTURES

ROOT=Path(__file__).resolve().parent
STATE=Path(os.getenv("AGENT_STATE",ROOT/"state"))
STATE.mkdir(mode=0o700,exist_ok=True,parents=True)
CONF={**BENCH,**POLICY}

