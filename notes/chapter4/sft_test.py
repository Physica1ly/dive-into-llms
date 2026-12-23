from sft_parameters import *
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

import re
import torch

tokenizer = AutoTokenizer.from_pretrained(STU_MODEL_NAME)
base = AutoModelForCausalLM.from_pretrained(STU_MODEL_NAME,
                                            dtype=torch.bfloat16,
                                            device_map="auto")

def ask(model, question, max_new=MAX_NEW_TOKEN):
    text = tokenizer.apply_chat_template([{"role": "user", "content": question}],
                                         tokenize=False,
                                         add_generation_prompt=True)
    text += "<think>\n"
    ids = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False)
    return tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

def extract(s):
    m = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return m[-1] if m else None

test_data = load_dataset(DATASET_NAME, split="train")
test_data = test_data.filter(lambda x: str(x["final_answer"]).isdigit())
test_data = test_data.filter(lambda x: len(x["question"]) + len(x["r1_solution_1"]) < 12000)
test_data = test_data.shuffle(seed=42).select(range(10000, 10200))
test_data = test_data.select(range(min(20, len(test_data))))

def evaluate(model, examples, name):
    correct = 0
    opener = False
    for example in examples:
        out = ask(model, example["question"])
        if opener is False:
            print(out)
            opener = True
        pred = extract(out)
        gold = example["final_answer"]
        ok = pred is not None and float(pred) == float(gold)
        correct += ok
        test_mark = "Y" if ok else "N"
        print(f"name:{name}|predict:{pred}|answer:{gold}|{test_mark}")
    acc = correct / len(examples)
    print(f"name:{name}|accuracy:{acc}")
    return acc

base.eval()
acc_base = evaluate(base, test_data, "BASE_MODEL")

tuned = PeftModel.from_pretrained(base, MODEL_DIR).eval()
acc_tuned = evaluate(tuned, test_data, "TUNED_MODEL")