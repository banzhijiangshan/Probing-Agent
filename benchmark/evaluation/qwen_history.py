"""Import only completed online sessions, with presentation IDs separate from diagnosis."""
from pathlib import Path
import json,hashlib
from server.sessions import save,session_path

for name in ('online','field'):
    path=Path('runs/q3')/(name+'.log')
    count=0
    for line in path.read_text().splitlines():
        if line.startswith('BLIND '):
            at=json.loads(line[6:])['at']
        if line.startswith('SESSION '):
            session=json.loads(line[8:])
            assert session['status']=='done' and session['mode']=='hybrid'
            count+=1
            key=hashlib.sha256(line.encode()).hexdigest()[:32]
            session.update(id=key,available={},updated=at,
                           question=f"910C · Qwen3-1.7B · {name} {count:02} · "+session['question'])
            if not session_path(key).exists():
                save(session_path(key),session)
    print(name,count)
