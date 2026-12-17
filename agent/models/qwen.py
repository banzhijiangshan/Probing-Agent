"""Optional local Qwen weights. PyTorch is imported only on explicit selection."""
class Qwen:
    def __init__(self, path, device="cpu"):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        npu=device=="npu"
        if npu:
            torch.npu.set_device(0)
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
        net=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
            dtype=torch.bfloat16,attn_implementation="eager" if npu else "sdpa").eval()
        if npu:
            net.to("npu:0")
        
        self.tok,self.net,self.torch=tok,net,torch
        self.info=dict(model=path,device=str(net.device),torch=torch.__version__,
                       transformers=transformers.__version__,dtype=str(net.dtype))

    def __call__(self,q):
        tok,net,torch=self.tok,self.net,self.torch
        prompt=tok.apply_chat_template([dict(role="user",content=q["prompt"])],
                     tokenize=False,add_generation_prompt=True,enable_thinking=False)
        x=tok(prompt,return_tensors="pt").to(net.device)
        n=x.input_ids.size(1)
        with torch.inference_mode():
            if q["letters"]:
                ids=[tok.encode(c,add_special_tokens=False) for c in q["letters"]]
                if not all(len(i)==1 for i in ids):
                    raise ValueError("letter tokenization")
                y=net(**x,logits_to_keep=1,use_cache=False).logits[0,-1].float().cpu()
                if not torch.isfinite(y).all():
                    raise ValueError("nonfinite score")
                logits={c:float(y[i[0]]) for c,i in zip(q["letters"],ids)}
                result=dict(text=max(logits,key=logits.get),scores=logits,generated=1)
            else:
                y=net.generate(**x,do_sample=False,max_new_tokens=q["limit"],use_cache=True)
                ids=y[0,n:]
                result=dict(text=tok.decode(ids,skip_special_tokens=True),generated=len(ids))
    
        return dict(tokens=n,**result)
