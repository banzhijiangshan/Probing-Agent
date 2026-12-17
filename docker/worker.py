"""Label-free JSONL worker in an offline container."""
import sys,os,json
from agent.models.qwen import Qwen
model=Qwen("/model",os.environ["DEVICE"])
print("RESULT "+json.dumps(model.info),flush=True)
for line in sys.stdin:
    print("RESULT "+json.dumps(model(json.loads(line))),flush=True)
