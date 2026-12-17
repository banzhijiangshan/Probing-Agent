"""Two-rank causal language model. Only rank 0 reads the phase-control files."""
import os,time,math
from pathlib import Path
import torch,torch_npu
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader,Dataset
from training.record import Recorder

class Sequences(Dataset):
    delay=0.
    def __len__(self): return 1000000
    def __getitem__(self,index):
        if self.delay: time.sleep(self.delay)
        return (torch.randint(0,256,(8,1))+torch.arange(65))%256

class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Embedding(256,128)
        self.qkv=nn.Linear(128,384)
        self.norm=nn.LayerNorm(128)
        self.ff=nn.Sequential(nn.Linear(128,512),nn.GELU(),nn.Linear(512,128))
        self.head=nn.Linear(128,256)
        self.register_buffer('mask',torch.triu(torch.ones(64,64),diagonal=1)*-1.e4)
    def forward(self,tokens):
        x=self.embed(tokens)
        q,k,v=self.qkv(x).chunk(3,dim=-1)
        scores=(q@k.transpose(-1,-2))/math.sqrt(128)+self.mask
        h=self.norm(x+scores.softmax(-1)@v)
        return self.head(h+self.ff(h))

def main():
    rank=int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    dev=f"npu:{rank}"
    torch.manual_seed(412)
    net=LM().to(dev).train()
    for p in net.parameters(): dist.broadcast(p.data,0)
    before=net.head.weight.detach().clone()
    torch.manual_seed(80+rank)
    data=Sequences()
    batches=iter(DataLoader(data,batch_size=None,num_workers=0))
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    recorder=Recorder(rank,torch.npu)
    i=0
    try:
        for j,slow in enumerate([-1,1,0,-1],1):
            data.delay=.062 if slow==rank else 0.
            start=time.monotonic()
            for tick in range(20000):
                i+=1
                opt.zero_grad(set_to_none=True)
                dist.barrier()
                torch.npu.synchronize()
                recorder.begin(i)
                with recorder.stage('fetch'):
                    x=next(batches).to(dev)
                    torch.npu.synchronize()
                with recorder.stage('compute'):
                    pred=net(x[:,:-1])
                    loss=nn.functional.cross_entropy(pred.reshape(-1,256),x[:,1:].reshape(-1))
                    loss.backward()
                    torch.npu.synchronize()
                with recorder.stage('dispatch'):
                    flat=torch.cat([p.grad.flatten() for p in net.parameters()])
                    torch.npu.synchronize()
                with recorder.stage('collective'):
                    dist.all_reduce(flat)
                    torch.npu.synchronize()
                recorder.finish()
                for p,g in zip(net.parameters(),flat.div_(2).split([p.numel() for p in net.parameters()])):
                    p.grad.copy_(g.view_as(p))
                opt.step()
                if i==1 or tick==18:
                    print("OPT",rank,i,dev,dist.get_backend(),loss.item(),flush=True)
                if tick==18: Path(f'/tmp/stream{j}.{rank}').touch()
                move=torch.tensor([int(rank==0 and Path(f'/tmp/next{j}').exists())],device=dev,dtype=torch.int32)
                dist.broadcast(move,0)
                if move.item(): break
                if time.monotonic()-start>100: raise TimeoutError('stream phase')
            else: raise TimeoutError('iteration cap')
        diff=(net.head.weight-before).abs().max().item()
        ref=net.head.weight.detach().clone()
        dist.broadcast(ref,0)
        error=(net.head.weight-ref).abs().max().item()
        print(f'TRAINED rank={rank} steps={i} device={dev} backend={dist.get_backend()} loss={loss.item()} weight_change={diff} peer_error={error}',flush=True)
        assert diff>0 and error<1.e-5 and torch.isfinite(loss).item()
    finally:
        recorder.close()
        dist.destroy_process_group()
if __name__=='__main__': main()
