"""Only for disposable, isolated 2-rank acceptance runs. No indefinite deadlock or real OOM."""
import os,time
from pathlib import Path
import torch,torch_npu,torch.distributed as dist
from torch.utils.data import Dataset,DataLoader
from training.record import Recorder


class Items(Dataset):
    delay=0
    def __len__(self): return 2000
    def __getitem__(self,i):
        if self.delay:
            time.sleep(self.delay)
        return torch.randn(64,128)


def main():
    rank=int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    dev=f"npu:{rank}"
    data=Items()
    batches=iter(DataLoader(data,batch_size=None,num_workers=0))
    net=torch.nn.Linear(128,128,bias=False).to(dev)
    opt=torch.optim.SGD(net.parameters(),lr=.002)
    mat=torch.eye(768,device=dev,dtype=torch.float16)
    large=torch.zeros(1024*1024*8,device=dev)
    samples=Recorder(rank,torch.npu)
    step=0
    try:
        validation=os.getenv("TRIAL_SET")=="validation"
        plan=[("warmup",-1),("fetch",0),("compute",1),("dispatch",0),
                                           ("communication",-1),("memory",1),("normal",-1),
                                           ("hang",0),("fetch",1),("compute",0),("memory",0)]
        if validation:
            plan=[("warmup",-1),("normal",-1),("memory",0),("dispatch",1),("fetch",2),("compute",0),
                  ("communication",-1),("fetch",1),("hang",1),("normal",-1),("dispatch",0),
                  ("compute",1),("memory",1),("fetch",0),("communication",-1),("normal",-1)]
        holdout=os.getenv("TRIAL_SET")=="holdout"
        if holdout:
            plan=[("warmup",-1),("fetch",1),("dispatch",0),("normal",-1),("compute",1),("memory",0),
                  ("hang",0),("dispatch",1),("memory",1),("communication",-1),("normal",-1),
                  ("compute",0),("fetch",0),("normal",-1),("fetch",2),("communication",-1),("compute",1)]
        for case,(kind,who) in enumerate(plan):
            data.delay=(.022+.006*(case%7) if validation else .053) if who in (rank,2) and kind=='fetch' else 0
            retained=[]
            for tick in range(12):
                if holdout:
                    data.delay=(.020+.009*((case+tick*3)%8)) if who in (rank,2) and kind=='fetch' else 0
                step+=1
                opt.zero_grad(set_to_none=True)
                dist.barrier()
                torch.npu.synchronize()
                samples.begin(step)
                with samples.stage('fetch'):
                    x=next(batches).to(dev)
                    torch.npu.synchronize()
                with samples.stage('compute'):
                    loss=net(x).square().mean()
                    loss.backward()
                    if kind=='compute' and rank==who:
                        deadline=time.monotonic()+(.025+.004*(tick%6) if holdout else .029+case*.003 if validation else .046)
                        while time.monotonic()<deadline:
                            for _ in range(6): torch.mm(mat,mat)
                            torch.npu.synchronize()
                    if kind=='memory' and who==rank:
                        retained.append(torch.ones((5 if holdout else 3 if validation else 4)*1024*1024,device=dev))
                    if kind=='hang' and rank==who and tick==11:
                        Path('/tmp/paused').touch()
                        until=time.monotonic()+17
                        while not Path('/tmp/resume').exists() and time.monotonic()<until:
                            time.sleep(.1)
                    torch.npu.synchronize()
                with samples.stage('dispatch'):
                    if kind=='dispatch' and rank==who:
                        time.sleep(.027+(tick%4)*.008 if holdout else (.036+case*.003 if validation else .071))
                with samples.stage('collective'):
                    if kind=='communication':
                        # Extra real traffic. This tests cost, not a physical link fault.
                        for _ in range(200 if holdout else 120+case*8 if validation else 160):
                            dist.all_reduce(large)
                    dist.all_reduce(net.weight.grad)
                    torch.npu.synchronize()
                samples.finish()
                net.weight.grad.div_(2)
                opt.step()
            if case:
                dist.barrier()
                Path(f"/tmp/ready{case}.{rank}").touch()
                for _ in range(450):
                    if Path(f"/tmp/next{case}").exists():
                        break
                    time.sleep(.1)
                else:
                    raise TimeoutError("driver timeout")
    finally:
        samples.close()
        dist.destroy_process_group()

if __name__=='__main__':
    main()
