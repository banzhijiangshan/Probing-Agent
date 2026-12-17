"""Two-rank integration check with actual gradients, wait times and a withheld stage."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import probing
import torch
import torch.distributed as dist

from agent_next import Live
from agent_research.v13 import Adaptive, Limits, Worker
from examples.investigate_steps import Step


class Block(torch.nn.Sequential):
    delay = 0.0

    def forward(self, x):
        time.sleep(0.012 + self.delay)
        return super().forward(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", action="store_true")
    parser.add_argument("--overhead", type=float, default=5.0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    device = f"npu:{rank}" if args.npu else "cpu"
    if args.npu:
        import torch_npu  # noqa: F401

        torch.npu.set_device(device)
    dist.init_process_group("hccl" if args.npu else "gloo")
    if dist.get_world_size() != 2 or int(os.environ["LOCAL_WORLD_SIZE"]) != 2:
        raise ValueError("launch exactly two local workers")
    url = f"http://127.0.0.1:{os.environ['PROBING_PORT']}/mcp"
    torch.manual_seed(42)
    model = Block(
        torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 32)
    ).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    x = torch.randn(32, 128, device=device)
    limits = Limits(overhead_pct=args.overhead, ttl_ms=4000, steps=args.steps)
    temp = tempfile.TemporaryDirectory() if rank == 0 else None
    paths = [temp.name if temp else None]
    dist.broadcast_object_list(paths, src=0, device=torch.device(device))
    root = paths[0]
    scope = Path(root).name
    worker = Worker(root, scope, rank, opt, limits=limits)
    i = 0

    def sync():
        if args.npu:
            torch.npu.synchronize()

    def train():
        nonlocal i
        probing.step(i)
        i += 1
        with worker.step():
            opt.zero_grad()
            t0 = time.perf_counter()
            batch = x.clone()
            sync()
            t1 = time.perf_counter()
            model(batch).square().mean().backward()
            sync()
            t2 = time.perf_counter()
            params = list(model.parameters())
            start = time.perf_counter()
            for p in params:
                dist.all_reduce(p.grad)
                p.grad.mul_(0.5)
            sync()
            wait = (time.perf_counter() - start) * 1000
            opt.step()
            return wait, (t1 - t0) * 1000, (t2 - t1) * 1000, (start - t2) * 1000

    try:
        for _ in range(110):
            train()
        for s in (1, 2):
            model.delay = 0.055 if s == 2 and rank == 1 else 0.0
            rows = []
            for tick in range(6):
                # The example aligns ticks explicitly so wait propagation is measurable.
                dist.barrier()
                sync()
                wait, fetch, compute, dispatch = train()
                rows.append(
                    Step(
                        rank,
                        s,
                        tick,
                        int(time.time()),
                        scope,
                        wait,
                        0.0,
                        fetch,
                        -1.0 if s == 2 else compute,
                        dispatch,
                    )
                )
            ms = worker.seal(s)
            for row in rows:
                row.observer_ms = ms
            Step.append_many(rows)
            dist.barrier()
        live = None
        if rank == 0:
            time.sleep(2)
            live = Live(url, 2)
            live.__enter__()
            controller = Adaptive(live, scope, root, sampling=True, limits=limits)
            report = controller.diagnose(1, 2)
            print("DIAG", json.dumps(report), flush=True)
        dist.barrier()
        worker.prepare(3)
        dist.barrier()
        for _ in range(limits.steps):
            train()
        print("RECEIPT", rank, worker.receipt, worker.seal(3), flush=True)
        dist.barrier()
        if rank == 0:
            result = controller.followup()
            print("FOLLOW", json.dumps(result), flush=True)
            if args.native:
                from agent_research.v13.native import training

                state = training(url, 2, question="模块计算瓶颈")
                print(
                    "NATIVE",
                    json.dumps(state["native"], ensure_ascii=False)[:1300],
                    flush=True,
                )
                if (
                    state["native"]["status"] != "ok"
                    or state["native"]["selected"] != "module_bottleneck"
                ):
                    raise RuntimeError("native module skill failed")
            live.client.close()
        dist.barrier()
        if rank == 0 and (
            report["answer"]["late"] != 1 or result["status"] != "observed"
        ):
            raise RuntimeError(
                "expected two confirmed worker receipts and aligned forward spans"
            )
    finally:
        dist.destroy_process_group()
        if temp:
            temp.cleanup()


if __name__ == "__main__":
    main()
