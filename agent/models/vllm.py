from .openai import OpenAI

class VLLM(OpenAI):
    token_var="VLLM_API_KEY"

    def payload(self,q):
        return dict(super().payload(q),temperature=0,chat_template_kwargs={"enable_thinking":False})
