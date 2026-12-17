"""Private Unix socket to a separately provisioned local inference worker."""
import socket
import json


class Local:
    def __init__(self, path):
        self.path = str(path)
        self.info = self(None)

    def __call__(self, q):
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(180)
            conn.connect(self.path)
            conn.sendall(json.dumps(q, ensure_ascii=False).encode() + b"\n")
            with conn.makefile("rb") as stream:
                item = json.loads(stream.readline(65536))
            if "error" in item:
                raise RuntimeError(item["error"])
            return item
