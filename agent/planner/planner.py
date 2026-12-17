import random
from ..config import ROOT,CONF,dump
from ..tools.registry import PROFILES,TOOLS,NAMES
from ..core.budget import affordable
from ..core.context import view
from ..reasoning.evidence import evidence

PROMPT=(ROOT/"prompts/system.txt").read_text().strip()

def menu(s):
    profile=PROFILES[s["source"]]
    return affordable(profile.costs,evidence(s),s["remaining"]),list(profile.ends)


def ask(s):
    queries,ends=menu(s)
    sections=[list(queries),ends]
    for group,values in enumerate(sections):
        random.Random(f'{s["seed"]}/{len(s["events"])}/{group}').shuffle(values)
    random.Random(f'{s["seed"]}/layout/{len(s["events"])}').shuffle(sections)
    names=sum(sections,[])
    letters=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(names)])
    random.Random(f'{s["seed"]}/labels/{len(s["events"])}').shuffle(letters)
    mapping=dict(zip(letters,names))
    mode=s["mode"]
    options=[]
    for letter,a in mapping.items():
        title=(f"查 {TOOLS[a]}，成本 {queries[a]}" if a in queries else "结束，"+NAMES[a])
        options.append((letter+" " if mode=="letter" else "")+a+" "+title)
    intro=PROFILES[s["source"]].description
    fmt={"letter":"只回答对应字母。","json":'只输出一个 JSON 对象，唯一字段 action 的值为英文动作名。',
         "free":"自由回答，最后一行单独写所选英文动作名，不加标点。"}
    prompt="\n".join([PROMPT,intro+"计时单位为毫秒。",dump(view(s)),*options,fmt[mode]])
    return dict(prompt=prompt,letters=sorted(letters) if mode=="letter" else [],limit=CONF["max_tokens"]),mapping



