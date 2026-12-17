"""Measure the live agent while optimizer steps continue on two NPU ranks."""
import time
from pathlib import Path
from benchmark.evaluation.npu_online import wait,diagnose

def main():
    count=0
    for i,(label,target) in enumerate([('healthy',[]),('dataloader',[1]),('dataloader',[0]),('healthy',[])],1):
        wait(f'stream{i}.0',f'stream{i}.1')
        time.sleep(1.5)
        r,elapsed=diagnose(i)
        Path(f'/tmp/next{i}').touch()
        ok=(r['verified'],r['ranks'])==(label,target)
        count+=ok
        print('STREAM',i,label,target,r['raw'],r['verified'],r['ranks'],round(elapsed,3),ok,flush=True)
    print("STREAM score",count,4,flush=True)
if __name__=="__main__": main()
