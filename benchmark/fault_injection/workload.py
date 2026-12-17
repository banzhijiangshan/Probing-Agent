"""Two-rank training workload. Only timings go into the Probing table."""
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import threading
import time

import probing
from probing.core import table
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset


@table("active_steps")
@dataclass
class Sample:
    rank: int = 0
    trial: int = 0
    tick: int = 0
    fetch_ms: float = 0
    compute_ms: float = 0
    dispatch_ms: float = 0
    ar_ms: float = 0
    fetch_hits: int = 0
    compute_hits: int = 0
    dispatch_hits: int = 0
    captured: int = 0


class Batches(Dataset):
    delayed = False

    def __len__(self):
        return 10000

    def __getitem__(self, index):
        if self.delayed:
            time.sleep(.080)
        return torch.randn(64, 128)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    accel = os.environ["BACKEND"] == "hccl"
    if accel:
        torch.npu.set_device(rank)
    dist.init_process_group(os.environ["BACKEND"])
    sync = torch.npu.synchronize if accel else lambda: None
    device = f"npu:{rank}" if accel else "cpu"
    torch.manual_seed(20)
    model = torch.nn.Linear(128, 128, bias=False).to(device)
    dist.broadcast(model.weight.data, src=0)
    opt = torch.optim.SGD(model.parameters(), lr=.001)
    dataset = Batches()
    stream = iter(DataLoader(dataset, batch_size=None, num_workers=0))
    mat = torch.eye(512, dtype=torch.float16 if accel else torch.float32, device=device)
    torch.mm(mat,mat)
    sync()
    # Periodic observer, independent of elapsed-time counters, in the same process.
    active = None
    counts = Counter()
    done = threading.Event()

    def sample():
        while not done.wait(.002):
            key = active
            if key is not None:
                counts[key] += 1

    observer = threading.Thread(target=sample,daemon=True)
    observer.start()
    rng = random.Random(int(os.environ["SEED"]))
    order = ["healthy"]
    for _ in range(5):
        block = ["fetch","compute","dispatch","healthy"]
        rng.shuffle(block)
        order.extend(block)
    rows, record = [], []
    for trial,kind in enumerate(order):
        target = kind if rank==1 else "healthy"
        for tick in range(5):
            dataset.delayed = target=="fetch"
            opt.zero_grad(set_to_none=True)
            dist.barrier()
            sync()
            a = time.perf_counter()
            active = (trial,tick,"fetch")
            x = next(stream).to(device)
            sync()
            b = time.perf_counter()
            active = (trial,tick,"compute")
            n = 0
            if target=="compute":
                while time.perf_counter()-b < .080:
                    for _ in range(8):
                        torch.mm(mat,mat)
                    n += 8
                    sync()
            loss = model(x).square().mean()
            loss.backward()
            sync()
            c = time.perf_counter()
            active = (trial,tick,"dispatch")
            if target=="dispatch":
                time.sleep(.080)
            active = None
            d = time.perf_counter()
            dist.all_reduce(model.weight.grad)
            sync()
            e = time.perf_counter()
            model.weight.grad.div_(2)
            opt.step()
            if not torch.isfinite(loss).item():
                raise RuntimeError("non-finite loss")
            if trial:
                rows.append(Sample(rank,trial,tick,(b-a)*1000,(c-b)*1000,(d-c)*1000,
                           (e-d)*1000,*(counts[trial,tick,k] for k in ("fetch","compute","dispatch")),
                           int(time.time())))
                if rank==1:
                    record.append(dict(trial=trial,tick=tick,cause=kind,extra_mm=n))
    done.set()
    observer.join()
    Sample.append_many(rows)
    if rank==1:
        Path("truth.json").write_text(json.dumps(record))
    dist.barrier()
    Path(f"ready{rank}").touch()
    for _ in range(300):
        if Path("done").exists():
            break
        time.sleep(1)
    dist.destroy_process_group()


if __name__=="__main__":
    main()

