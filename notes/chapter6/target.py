from parameters import *
from transformers import AutoTokenizer, AutoModelForCausalLM

import torch

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16,
    device_map="auto"
)
model.eval()

@torch.no_grad()
def ask(query: str, system_msg: str|None = None, max_new: int = MAX_NEW) -> str:
    msg = []
    if system_msg is not None:
        msg.append({"role": "system", "content": system_msg})
    msg.append({"role": "user", "content": query})
    text = tokenizer.apply_chat_template(
        msg,
        add_generation_prompt=True,
        tokenize=False
    )
    ids = tokenizer(text, return_tensors="pt").to(model.device)
    output = model.generate(**ids, max_new_tokens=max_new, do_sample=False)
    prompt_size = ids["input_ids"].shape[1]
    return tokenizer.decode(output[0, prompt_size:], skip_special_tokens=True)