from parameters import *
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessorList
from kgw import detect
from generate import KGWLogitsProcessor

import torch

with open(DATA_LOC, "r") as f:
    prompt_word = f.read()

prompt_list = prompt_word.splitlines()

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16, device_map="auto")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

result = []

for prompt in prompt_list:
    message = [{"role": "user", "content": f"{prompt}"}]
    text = tokenizer.apply_chat_template(
        message,
        add_generation_prompt=True,
        tokenize=False,
    )
    ids = tokenizer(text, return_tensors="pt").to(model.device)
    processor = LogitsProcessorList([KGWLogitsProcessor(VOCAB_SIZE, GAMMA, DELTA, KEY)])
    with torch.no_grad():
        output_original = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7)
        output_watermark = model.generate(**ids, 
                                        max_new_tokens=MAX_NEW,
                                        do_sample=True,
                                        temperature=0.7,
                                        logits_processor=processor
        )
    prompt_size = ids["input_ids"].shape[1]
    z_original, green_original = detect(output_original, prompt_size)
    z_watermask, green_watermask = detect(output_watermark, prompt_size)
    result.append({"prompt": prompt,
                   "original_output": {"z": z_original, "g": green_original},
                   "watermask_output": {"z": z_watermask, "g": green_watermask}
    })
    print(f"[{len(result)}] z_ori={z_original:5.2f}  z_wm={z_watermask:5.2f}")

def metrics(z_wm, z_ori, thr):
    """输入:有水印的 z 列表、无水印的 z 列表;返回 TP/FN/FP/TN/TPR/FPR"""
    tp = sum(z > thr for z in z_wm)
    fn = len(z_wm) - tp
    fp = sum(z > thr for z in z_ori)
    tn = len(z_ori) - fp
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return tp, fn, fp, tn, tpr, fpr

def auc_score(z_wm, z_ori):
    """秩和法算 AUC:每个 (wm, ori) 对,wm 的 z 大于 ori 记 1,等于记 0.5"""
    wins = sum((1.0 if a > b else 0.5 if a == b else 0.0)
               for a in z_wm for b in z_ori)
    return wins / (len(z_wm) * len(z_ori))

z_ori = [r["original_output"]["z"] for r in result]
z_wm = [r["watermask_output"]["z"] for r in result]

print("=" * 50)
print(f"样本数: {len(result)}")
print(f"无水印 z: mean={sum(z_ori)/len(z_ori):.2f}  min={min(z_ori):.2f}  max={max(z_ori):.2f}")
print(f"有水印 z: mean={sum(z_wm)/len(z_wm):.2f}  min={min(z_wm):.2f}  max={max(z_wm):.2f}")

tp, fn, fp, tn, tpr, fpr = metrics(z_wm, z_ori, Z_LINE)
print(f"阈值 z>{Z_LINE}: TP={tp} FN={fn} FP={fp} TN={tn}")
print(f"TPR={tpr:.3f}  FPR={fpr:.3f}")
print(f"AUC={auc_score(z_wm, z_ori):.3f}")