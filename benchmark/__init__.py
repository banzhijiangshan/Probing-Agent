"""Offline experiment inputs and output locations."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
CAPTURES=ROOT/"datasets/captures"
STATE=ROOT/"results"
CONF=json.loads((ROOT/"config.json").read_text())

