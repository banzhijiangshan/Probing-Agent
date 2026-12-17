from typing import Protocol

class Model(Protocol):
    def __call__(self, request: dict) -> dict:
        """Return at least {'text': str} for one label-free observation."""
        ...


def build(backend,model,endpoint=None,device="cpu"):
    if backend=="rule":
        return None
    if not model:
        raise ValueError("model is required")
    if backend=="local":
        from .local import Local
        return Local(model)
    if backend=="qwen":
        from .qwen import Qwen
        return Qwen(model,device)
    if not endpoint:
        raise ValueError("explicit model API base required")
    if backend=="openai":
        from .openai import OpenAI
        return OpenAI(endpoint,model)
    if backend=="vllm":
        from .vllm import VLLM
        return VLLM(endpoint,model)
    raise ValueError("unknown backend")
