"""Single-user, serialized NPU inference on the remote machine. Run from project root."""
import argparse,time,torch,torch_npu
import fcntl
import os
from pathlib import Path
import json
import socketserver
import traceback
from agent.models.qwen import Qwen


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(15)
        try:
            q = json.loads(self.rfile.readline(65536))
            if q is None:
                reply = model.info
            elif (isinstance(q["prompt"], str) and len(q["prompt"]) <= 8000
                  and 0 < q["limit"] <= 256 and len(q["letters"]) <= 26):
                started=time.monotonic()
                reply = model(q)
                print(json.dumps(dict(at=time.time(),elapsed_ms=round((time.monotonic()-started)*1000),
                                      generated=reply["generated"],tokens=reply["tokens"],
                                      peak_mib=torch.npu.max_memory_allocated()//1048576)),flush=True)
            else:
                raise ValueError("request outside model limits")
        except Exception as e:
            traceback.print_exc()
            reply = {"error": type(e).__name__}
        self.wfile.write(json.dumps(reply,ensure_ascii=False).encode()+b"\n")


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("weights",type=Path)
    ap.add_argument("socket",type=Path)
    args = ap.parse_args()
    with args.socket.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        model = Qwen(str(args.weights),device="npu")
        assert all(p.device.type=='npu' for p in model.net.parameters())
        model.info.update(chip=torch.npu.get_device_name(0),allocated_mib=torch.npu.memory_allocated()//1048576,
                          load_s=round(time.monotonic()-start,2),torch_npu=torch_npu.__version__)
        model.info["model"] = args.weights.name
        print(model.info,flush=True)
        print(model(dict(prompt="请仅回复 ok",letters=[],limit=6)),flush=True)
        if args.socket.is_socket():
            args.socket.unlink()
        with socketserver.UnixStreamServer(str(args.socket), Handler) as srv:
            args.socket.chmod(0o600)
            os.chown(args.socket,*map(int,os.environ["OWNER"].split(":")))
            try:
                srv.serve_forever()
            finally:
                args.socket.unlink(missing_ok=True)
