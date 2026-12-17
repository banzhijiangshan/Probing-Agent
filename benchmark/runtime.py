import json,os,subprocess,select,time
from . import CONF,ROOT,STATE
from agent.config import dump

class Model:
    def __init__(self,card=None):
        self.name=f"investigator-{os.getuid()}-{os.getpid()}"
        self.card=card
        self.proc=None
        self.info={}

    def start(self):
        if self.proc is not None:
            return
        model=CONF["model"]
        if model not in ("Qwen3-1.7B","Qwen3-8B","Qwen3-14B"):
            raise ValueError("model")
        args=["--runtime","runc","-e","TORCH_DEVICE_BACKEND_AUTOLOAD=0","-e","DEVICE=cpu"]
        prefix="python -m pip uninstall -y torch-npu >&2 && "
        if self.card is not None:
            cards=subprocess.check_output(["npu-smi","info"],text=True,timeout=30)
            if not any(f"No running processes found in NPU {self.card} " in x for x in cards.splitlines()):
                raise RuntimeError("NPU not idle")
            args=["--runtime","ascend","-e",f"ASCEND_VISIBLE_DEVICES={self.card}","-e","DEVICE=npu"]
            prefix=""
        from pathlib import Path
        weights=(Path(os.getenv("PROBING_MODEL_ROOT",ROOT.parent/"models"))/model).resolve(strict=True)
        cmd=["docker","run","--rm","--init","-i","--name",self.name,
             "--network","none","--cpus","8","--memory","48g","--shm-size","1g",*args,
             "-e","OMP_NUM_THREADS=8","-e","PROBING=0","-e","HF_HUB_OFFLINE=1",
             "-e","TOKENIZERS_PARALLELISM=false","-v",f"{weights}:/model:ro",
             "-v",f"{ROOT.parent}/agent:/code/agent:ro","-e","PYTHONPATH=/code","-v",f"{ROOT.parent}/docker/worker.py:/worker.py:ro","-w","/tmp","--entrypoint","bash",
             "quay.io/ascend/vllm-ascend:v0.18.0rc1","-c",prefix+"exec python -u /worker.py"]
        with (STATE/(self.name+".log")).open("a") as err:
            self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True)
        self.info=dict(model=model,**self.receive())

    def receive(self):
        deadline=time.monotonic()+CONF["timeout_s"]
        while select.select([self.proc.stdout],[],[],max(0,deadline-time.monotonic()))[0]:
            line=self.proc.stdout.readline()
            if not line:
                raise RuntimeError("worker offline, see "+self.name+".log")
            if line.startswith("RESULT "):
                return json.loads(line[7:])
        raise TimeoutError("model timeout")

    def __call__(self,q):
        try:
            self.start()
            self.proc.stdin.write(dump(q)+"\n")
            self.proc.stdin.flush()
            return self.receive()
        except Exception:
            self.close()
            raise

    def close(self):
        if self.proc is not None:
            p=self.proc
            self.proc=None
            self.info={}
            p.stdin.close()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                subprocess.run(["docker","stop","-t","2",self.name],timeout=30)
                p.wait(timeout=15)
            p.stdout.close()

