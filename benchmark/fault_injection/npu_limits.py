"""Controlled brief collective stall and allocator failure. Only in a disposable job."""
import os,time
from pathlib import Path
import torch,torch_npu
import torch.distributed as dist
from training.record import Recorder

def limited_allocation(dev):
    before=torch.npu.memory_stats()['num_ooms']
    try:
        # Limit ONLY this worker to ~655 MiB. Never try to fill a 64 GiB chip.
        torch.npu.set_per_process_memory_fraction(.01)
        torch.empty(1024**3,dtype=torch.uint8,device=dev)
    except RuntimeError as exc:
        print('ALLOCATOR',type(exc).__name__,str(exc).splitlines()[0][:200],flush=True)
        if 'out of memory' not in str(exc).lower(): raise
    else:
        raise RuntimeError('allocator did not enforce cap')
    finally:
        torch.npu.set_per_process_memory_fraction(1.)
    after=torch.npu.memory_stats()['num_ooms']
    print('OOM_COUNTER',before,after,flush=True)
    assert after>before

def main():
    rank=int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    dev=f'npu:{rank}'
    net=torch.nn.Linear(256,256,bias=False).to(dev)
    dist.broadcast(net.weight.data,0)
    opt=torch.optim.SGD(net.parameters(),lr=.002)
    rec=Recorder(rank,torch.npu)
    try:
        for step in range(1,52):
            opt.zero_grad(set_to_none=True)
            dist.barrier()
            torch.npu.synchronize()
            rec.begin(step)
            with rec.stage('fetch'):
                x=torch.randn(64,256).to(dev)
                torch.npu.synchronize()
            with rec.stage('compute'):
                loss=net(x).square().mean()
                loss.backward()
                torch.npu.synchronize()
            with rec.stage('collective'):
                if step==20 and rank==1:
                    # Peer is actually blocked in AllReduce. Both report collective phase.
                    Path('/tmp/paused').touch()
                    until=time.monotonic()+35
                    while not Path('/tmp/resume').exists() and time.monotonic()<until:
                        time.sleep(.1)
                t=time.monotonic()
                dist.all_reduce(net.weight.grad)
                torch.npu.synchronize()
                if step==20: print(f'REDUCE_WAIT rank={rank} seconds={time.monotonic()-t}',flush=True)
            if rank==1 and step==49: limited_allocation(dev)
            rec.finish()
            net.weight.grad.div_(2)
            opt.step()
        dist.barrier()
        print(f'RECOVERED rank={rank} step={step} loss={loss.item()}',flush=True)
        Path(f'/tmp/ready2.{rank}').touch()
        for _ in range(450):
            if Path('/tmp/next2').exists(): break
            time.sleep(.1)
        else: raise TimeoutError('driver timeout')
    finally:
        rec.close()
        dist.destroy_process_group()
if __name__=='__main__': main()
