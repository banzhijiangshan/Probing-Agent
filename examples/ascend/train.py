import json, os, threading, time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import torch, torch_npu
import torch.distributed as dist
from torch import nn
publish=os.environ['PHASE']!='bare'
if publish:
    import probing
    # Only in dedicated jobs already publishing phase timings. Preserve all operator settings elsewhere.
    probing.config.set('probing.torch.phases','off')
    assert probing.config.get_str('probing.torch.phases')=='off'
    from probing.core import table

    @table('investigate_steps')
    @dataclass
    class Step:
        rank:int=0
        segment:int=0
        tick:int=0
        captured:int=0
        job_scope:str=''
        ar_ms:float=0.
        observer_ms:float=0.
        fetch_ms:float=0.
        compute_ms:float=0.
        dispatch_ms:float=0.

from agent_research.v12 import Gate
delay_s=(.055,.073)[int(os.environ['MODE'][6:])]

def read_batch():time.sleep(delay_s)
def forward():time.sleep(delay_s)
def prepare_bucket():time.sleep(delay_s)
def reduce_gradients(buf):
    dist.all_reduce(buf)
    torch.npu.synchronize()

def main():
    rank=int(os.environ['LOCAL_RANK'])
    dev=f'npu:{rank}'
    torch.npu.set_device(rank)
    torch.manual_seed(857)
    dist.init_process_group('hccl')
    assert dist.get_world_size()==2
    sync=torch.npu.synchronize
    corpus=Path('text').read_bytes()
    mode=os.environ['MODE']
    if mode.startswith('blind'):
        mid=len(corpus)//2
        corpus=corpus[:mid] if mode=='blinda' else corpus[mid:]
        assert len(corpus)>500000
    data=torch.tensor(list(corpus),dtype=torch.long)
    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.token=nn.Embedding(256,256)
            self.pos=nn.Parameter(torch.randn(1,128,256)*.01)
            self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(
                 256,4,1024,dropout=0.,batch_first=True,norm_first=True) for _ in range(2)])
            self.head=nn.Linear(256,256)
            self.register_buffer('mask',torch.ones(128,128,dtype=torch.bool).triu(1))
        def forward(self,ids):
            h=self.token(ids.reshape(-1,128))+self.pos
            for layer in self.blocks:
                h=layer(h,src_mask=self.mask)
            return self.head(h).flatten(0,1)
    net=Decoder().to(dev)
    for param in net.parameters():
        dist.broadcast(param.data,0)
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,foreach=False)
    first=net.token.weight.detach().clone()
    traffic=torch.zeros(16*1024*1024,device=dev)
    mat=torch.eye(1024,device=dev,dtype=torch.float16)
    torch.mm(mat,mat)
    sync()
    scope=os.environ['JOB_SCOPE']
    idx=0
    size=32
    for block in range(22):
        if block:
            until=time.monotonic()+40
            while not Path(f'go{block}').exists():
                if time.monotonic()>until:raise TimeoutError('controller')
                time.sleep(.002)
        dist.barrier()
        sync()
        Path(f'on{block}.{rank}').touch()
        # 0 healthy, 1 visible, 2..7 masked recurrent, 8 resolved, 9 alternating
        case=(block-1)//2
        target=(case+int(os.environ['MODE'][6:]))%2
        stage=(case-2)%3
        hidden=2<=case<=9 and block%2
        steps=[]
        batch_rows=[]
        begin=time.monotonic()
        for tick in range(size):
            start=time.monotonic()
            active=(tick>=26 if block%2 else tick<12 and case!=8)
            delay=active and case>0 and rank==(tick%2 if case==9 else target)
            opt.zero_grad(set_to_none=True)
            if publish:a=time.perf_counter()
            offset=(idx*8192+4096*rank)%(len(data)-4097)
            batch=data[offset:offset+4097].to(dev)
            sync()
            if delay and stage==0:read_batch()
            if publish:b=time.perf_counter()
            idx+=1
            loss=nn.functional.cross_entropy(net(batch[:-1]),batch[1:])
            loss.backward()
            sync()
            if delay and stage==1:forward()
            if publish:c=time.perf_counter()
            buf=torch.cat([p.grad.flatten() for p in net.parameters()])
            sync()
            if delay and stage==2:prepare_bucket()
            if publish:d=time.perf_counter()
            reduce_gradients(buf)
            if publish:e=time.perf_counter()
            buf.div_(2)
            for p,g in zip(net.parameters(),buf.split([v.numel() for v in net.parameters()])):
                p.grad.copy_(g.view_as(p))
            opt.step()
            sync()
            if publish:
                batch_rows.append((a,b,c,d,e))
                if tick==31 or (block==0 and tick==23):
                    segment=1 if tick==23 else block+2
                    exposure=gate.seal(segment)
                    Path(f'trace{segment}.{rank}').write_text(str(exposure))
                    rows=[Step(rank,1 if tick==23 else block+2,j,int(time.time()),scope,
                               1000*(v-u),exposure,*([-1.]*3 if hidden else
                               [1000*(y-x),1000*(z-y),1000*(u-z)]))
                          for j,(x,y,z,u,v) in enumerate(batch_rows[-6:])]
                    Step.append_many(rows)
            steps.append(time.monotonic()-start)
        end=time.monotonic()
        Path(f't{block}.{rank}').write_text(json.dumps([begin,end,steps]))
        Path(f'done{block}.{rank}').touch()
    diff=net.token.weight.detach().clone()
    dist.broadcast(diff,0)
    info=(rank,idx,loss.item(),(net.token.weight-diff).abs().max().item(),
          (net.token.weight-first).abs().max().item(),dist.get_backend())
    os.write(1,('PROOF '+' '.join(map(str,info))+'\n').encode())
    dist.destroy_process_group()
if __name__=='__main__':
    with Gate('traces',os.environ['JOB_SCOPE'],int(os.environ['RANK']),cooldown_s=.4,mode='sample') as gate:
        main()
