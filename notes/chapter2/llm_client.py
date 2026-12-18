from openai import OpenAI
from functools import lru_cache

import os

DEFAULT_MODEL = "deepseek-v4.1-flash-1214"
BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"

@lru_cache(maxsize=1)
def _client() -> OpenAI:
    key = os.environ.get("DASHSCOPE_API_KEY")
    if not key:
        raise RuntimeError("Failed: No ENV API. ")
    return OpenAI(api_key=key, base_url=BASE_URL)

def chat(prompt: str, model: str = DEFAULT_MODEL, temp: float = 0.0, system: str | None = None) -> str:
    if temp < 0 or temp > 2:
        raise ValueError(f"Failed: temp{temp} is illegal. ")
    
    messages = []
    # 每条消息是 {"role": ..., "content": ...} 的字典。
    # role 有三种:
    #   "system"    : 系统设定,告诉模型"你是谁、按什么规则回答"。
    #                 只放一次,放在最前面,优先级最高。
    #   "user"      : 用户说的话,也就是你的 prompt。
    #   "assistant" : 模型说过的话。多轮对话时,把历史回复也放进来,
    #                 模型才能"记得"前面聊了什么。
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    resp = _client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=temp
    )

    # resp 是 ChatCompletion 对象,常用字段:
    #   resp.id                             请求编号
    #   resp.model                          实际使用的模型
    #   resp.choices[0].message.content     回复文字
    #   resp.choices[0].finish_reason       结束原因(stop / length ...)
    #   resp.usage.prompt_tokens            输入 token 数
    #   resp.usage.completion_tokens        输出 token 数
    # 出错时不会返回这个对象,而是直接抛异常(认证失败、限流、参数错误等)

    return resp.choices[0].message.content

if __name__ == "__main__":
    answer = chat(
        prompt="你好",
        system="你是一个简洁的模型，回答不超过两句话。"
    )

    print(answer)