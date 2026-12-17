"""Opt-in chat-completions adapter. No network endpoints selected implicitly."""
import json,os
from urllib.request import Request,build_opener,ProxyHandler
from urllib.parse import urlsplit
from ..tools.mcp_client import NoRedirect


class OpenAI:
    token_var="OPENAI_API_KEY"

    def __init__(self,endpoint,model):
        self.url=endpoint.rstrip("/")+"/chat/completions"
        parts=urlsplit(self.url)
        if parts.scheme not in ("https","http") or not parts.hostname or parts.username:
            raise ValueError("invalid model endpoint")
        self.model=model

    def payload(self,q):
        return dict(model=self.model,messages=[dict(role="user",content=q["prompt"])],max_tokens=q["limit"])

    def __call__(self,q):
        headers={"Content-Type":"application/json"}
        token=os.getenv(self.token_var)
        if token:
            headers["Authorization"]="Bearer "+token
        req=Request(self.url,json.dumps(self.payload(q)).encode(),headers)
        with build_opener(ProxyHandler({}),NoRedirect()).open(req,timeout=90) as res:
            reply=json.load(res)
        return {"text":reply["choices"][0]["message"]["content"].strip()}
