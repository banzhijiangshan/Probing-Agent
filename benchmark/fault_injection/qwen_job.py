"""Offline language modelling with Transformers, synchronous PyTorch DDP, and HCCL."""
import os,sys,time,json
from pathlib import Path

def tokens():
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    import numpy as np
    tokenizer=AutoTokenizer.from_pretrained('/qwen',local_files_only=True)
    rows=pq.read_table('data/q3/wiki.parquet',columns=['text']).column(0).to_pylist()
    split=os.environ['MODE']
    rows=rows[:4000] if split in ('dev','smoke') else rows[-4000:] if split=='live' else rows[4000:-4000]
    encoded=tokenizer(rows,add_special_tokens=False,verbose=False)['input_ids']
    ids=np.asarray([i for row in encoded for i in row],dtype=np.int64)
    if split=='field':
        assert len(ids)>1400000
        ids=ids[1200000:1400000]
    if split=='confirm':
        # Reserve a nonoverlapping interval within the long training segment.
        assert len(ids)>1200000
        ids=ids[900000:1200000]
    np.save('/tmp/tokens.npy',ids)
    print('TOKENS',len(rows),len(ids),flush=True)

def main():
    import torch,torch_npu,numpy as np
    from torch import distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import AutoModelForCausalLM
    from training.record import Recorder
    rank=int(os.environ["LOCAL_RANK"])
    mode=os.environ['MODE']
    torch.npu.set_device(rank)
    torch.manual_seed(109)
    dev=f'npu:{rank}'
    dist.init_process_group('hccl')
    world=dist.get_world_size()
    assert world==4
    tokens=torch.from_numpy(np.load('/tmp/tokens.npy'))
    base=AutoModelForCausalLM.from_pretrained('/qwen',local_files_only=True,dtype=torch.bfloat16,
              attn_implementation='eager').train().to(dev)
    base.config.use_cache=False
    net=DDP(base,device_ids=[rank],bucket_cap_mb=512,broadcast_buffers=False,gradient_as_bucket_view=True)
    opt=torch.optim.AdamW(net.parameters(),lr=1.e-5,foreach=False)
    probe=Recorder(rank,torch.npu)
    param=base.model.layers[-1].self_attn.q_proj.weight
    first=param.detach().clone()
    print(f'JOB rank={rank} model={base.config.model_type} trainable={sum(p.numel() for p in net.parameters() if p.requires_grad)} device={param.device} backend={dist.get_backend()}',flush=True)
    kind=None
    traffic=torch.zeros(64*1024*1024,device=dev,dtype=torch.float32) if mode in ('field','confirm') else None
    def sync(state,bucket):
        torch.npu.synchronize()
        with probe.stage("collective"):
            nonlocal fault
            if fault=='block':
                pause()
                fault=''
            if kind=='traffic':
                for _ in range(7):
                    dist.all_reduce(traffic)
            buf=bucket.buffer()
            dist.all_reduce(buf)
            buf.div_(world)
            torch.npu.synchronize()
        result=torch.futures.Future()
        result.set_result(buf)
        return result
    net.register_comm_hook(None,sync)
    fault=''
    step=0
    offset=0
    if mode=='field':
        class Batches(torch.utils.data.IterableDataset):
            def __iter__(self):
                while True:
                    if fault=='fetch_hang':
                        pause()
                    p=offset+rank*length
                    yield tokens[p:p+length]
        batches=iter(torch.utils.data.DataLoader(Batches(),batch_size=1,num_workers=0))
    length=128
    def train(seq,kind='normal',targets=(),amount=0):
        nonlocal step,offset,length
        step+=1
        opt.zero_grad(set_to_none=True)
        dist.barrier()
        torch.npu.synchronize()
        probe.begin(step)
        with probe.stage('fetch'):
            if mode!='field' and fault=='fetch_hang':pause()
            if rank in targets and kind=='fetch': time.sleep(amount/1000)
            pos=offset+rank*seq
            length=seq
            batch=next(batches) if mode=='field' else tokens[pos:pos+seq].reshape(1,seq)
            x=batch.to(dev)
            offset+=seq*world
            torch.npu.synchronize()
        with probe.stage('compute'):
            if fault=='compute': pause()
            if fault=='checkpoint':
                with probe.stage('checkpoint'):
                    if mode=='field':
                        with open('/tmp/one-layer.pt','wb') as stream:
                            class DelayedWriter:
                                def write(self,data):
                                    if stream.tell()==0: pause()
                                    return stream.write(data)
                                def flush(self): stream.flush()
                            torch.save(param.detach().cpu(),DelayedWriter())
                    else:
                        torch.save(first.cpu(),'/tmp/one-layer.pt')
                        pause()
            out=net(input_ids=x,labels=x,use_cache=False)
            out.loss.backward()
            torch.npu.synchronize()
        probe.times['compute']-=probe.times['collective']
        opt.step()
        torch.npu.synchronize()
        loss=out.loss.item()
        if mode=='field' and rank in targets and (kind=='grow' or (kind=='plateau' and tick<6)):
            saved.append(out.logits.detach())
        del out
        if step>10:memory()
        assert np.isfinite(loss)
        probe.finish()
        if step<=10 and not rank:
            print('STEP',step,round(loss,3),probe.times,torch.npu.memory_allocated()//1048576,flush=True)
        return loss

    try:
        for _ in range(10): loss=train(128)
        from benchmark.fault_injection.qwen_plan import plan
        if mode!='smoke':
            for i,(kind,who,size,seq) in enumerate(plan(mode)):
                saved=[]
                for tick in range(14):
                    inject=(kind in ('compute','fetch_hang','checkpoint','block') and tick==13)
                    fault=kind if rank==who and inject else ''
                    def pause():
                        Path(f'/tmp/pause{i}').touch()
                        limit=time.monotonic()+35
                        while not Path(f'/tmp/resume{i}').exists():
                            if time.monotonic()>limit: raise TimeoutError('pause')
                            time.sleep(.05)
                    def memory():
                        if rank!=who or not size or kind=='fetch': return
                        if kind=='plateau' and tick>=7: return
                        if kind=='spike' and tick!=11: return
                        t=torch.ones((size*1024*512,),dtype=torch.bfloat16,device=dev)
                        if kind in ('grow','plateau'):saved.append(t)
                    loss=train(seq,kind,[who],size)
                Path(f'/tmp/end{i}.{rank}').touch()
                for _ in range(800):
                    if Path(f'/tmp/next{i}').exists():break
                    time.sleep(.05)
                else: raise TimeoutError('next')
                if rank==who:
                    print(f'PROOF trial={i} step={step} rank={rank} retained_mib={sum(t.numel()*t.element_size() for t in saved)//1048576} loss={loss}',flush=True)
                saved.clear()
        if mode=='hold': assert offset<900000
        ref=param.detach().clone()
        dist.broadcast(ref,0)
        err=(ref-param).abs().max().item()
        delta=(param-first).abs().max().item()
        print(f'FINAL rank={rank} steps={step} tokens={offset} loss={loss:.5f} delta={delta} peer_error={err} peak={torch.npu.max_memory_allocated()//1048576}',flush=True)
        assert delta>0 and err<1e-5
    finally:
        probe.close()
        dist.destroy_process_group()

if __name__=="__main__":
    if sys.argv[1:]==['tokens']: tokens()
    else: main()
