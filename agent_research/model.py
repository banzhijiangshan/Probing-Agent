"""Optional Qwen tool policy. Only bounded public measurements enter the prompt."""
import json
from .evidence import COST


class QwenPolicy:
    def __init__(self,model):
        self.model=model
        self.cache={}

    def __call__(self,actions,state,left):
        desc=dict(peer='对端准备和通信耗时',phases='取数和计算耗时',
                  submit='提交前延迟',sample='独立采样的各阶段命中次数')
        choices={chr(65+i):a for i,a in enumerate(actions)}
        prompt=('选择最有价值的一次双卡训练故障调查，输出一个字母。目标是用直接证据确认异常阶段，'
                '异常时考虑区分取数、计算、提交前停顿；正常时可核对对端时序。'
                '计时工具超时时优先考虑独立来源。\n'
                +json.dumps(state,ensure_ascii=False,sort_keys=True)
                +f'\n剩余预算 {left}\n'
                +'\n'.join(f'{letter} {desc[a]} 成本 {COST[a]}' for letter,a in choices.items()))
        if prompt not in self.cache:
            reply=self.model(dict(prompt=prompt,letters=sorted(choices),limit=4))
            self.cache[prompt]=reply
        return choices.get(self.cache[prompt]['text'],'invalid')
