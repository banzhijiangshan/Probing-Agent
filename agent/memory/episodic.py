from pathlib import Path
import json,uuid
from ..config import save

class Archive:
    """Opt-in session files. They are never fed back to the model automatically."""
    def __init__(self,directory):
        self.directory=Path(directory)
        self.directory.mkdir(parents=True,mode=0o700,exist_ok=True)

    def store(self,state):
        key=uuid.uuid4().hex
        save(self.directory/(key+".json"),state)
        return key

    def load(self,key):
        return json.loads((self.directory/(uuid.UUID(key).hex+".json")).read_text())

