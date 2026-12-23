from sft_parameters import *
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)

import torch

# ── 分词器:每个进程懒加载一份 ───────────────────────────
# Windows 的子进程看不到父进程 set 的全局对象,
# 所以这里不共享对象,而是让每个进程自己加载。
TOKENIZER = None

def _get_tokenizer():
    global TOKENIZER
    if TOKENIZER is None:
        TOKENIZER = AutoTokenizer.from_pretrained(
            STU_MODEL_NAME,
            local_files_only=True
        )
    return TOKENIZER


def tokenize(example):
    """把一条 {question, r1_solution} 转成 input_ids + labels。"""
    tok = _get_tokenizer()

    question = example["question"]
    t_solution = example["r1_solution_1"]

    message = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": f"<think>\n{t_solution}\n"},
    ]

    result = tok.apply_chat_template(
        message,
        add_generation_prompt=False,   # 回答已经在 message 里,不需要再加生成提示
        tokenize=True,                 # 直接返回 token id
        return_dict=True,              # 返回 dict: input_ids / attention_mask
    )

    result["length"] = len(result["input_ids"])
    result["labels"] = result["input_ids"].copy()   # 因果 LM:labels 和输入同形
    return result


def main():
    # ── 1. 加载并筛选数据 ───────────────────────────────
    data = load_dataset(DATASET_NAME)

    train = data["train"].filter(
        lambda x: str(x["final_answer"]).isdigit()      # 只要答案是纯数字的
    )
    print(f"答案纯数字的样本: {len(train)}")

    # 先用字符数做一次廉价的预筛:长解法反正会被长度过滤掉,
    # 不预筛的话要先对几万条长文本做分词,纯属浪费。
    train = train.filter(
        lambda x: len(x["question"]) + len(x["r1_solution_1"]) < 12000
    )
    print(f"预筛后的样本: {len(train)}")

    # 再截取一部分,避免处理全部数据
    train = train.shuffle(seed=42).select(range(min(8000, len(train))))

    # ── 2. 分词 ────────────────────────────────────────
    train_map = train.map(tokenize, num_proc=NUM_PROC)

    train_data = train_map.filter(lambda x: x["length"] <= MAX_LEN)
    train_data = train_data.select(range(min(N_TRAIN, len(train_data))))
    print(f"最终训练样本: {len(train_data)}")

    if len(train_data) < 100:
        print("⚠ 样本太少,建议把 MAX_LEN 调大或把字符预筛阈值放大")

    # ── 3. 加载模型 ────────────────────────────────────
    tokenizer = _get_tokenizer()

    model = AutoModelForCausalLM.from_pretrained(
        STU_MODEL_NAME,
        dtype=torch.bfloat16,     # 1.5B 用 bf16 占约 3GB
        device_map="auto",
    )
    model.config.use_cache = False      # 梯度检查点要求关闭 KV cache

    # ── 4. LoRA ───────────────────────────────────────
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()   # 确认可训练参数占比 0.1%~1%

    # ── 5. 训练配置 ────────────────────────────────────
    training_args = TrainingArguments(
        per_device_train_batch_size=1,       # 8GB 显存下的现实值
        gradient_accumulation_steps=16,      # 等效 batch = 16
        num_train_epochs=3,
        learning_rate=1e-4,                  # LoRA 用 1e-4 级别,不是全参的 1e-6
        lr_scheduler_type="cosine",
        output_dir=OUTPUT_DIR,
        report_to="none",
        eval_strategy="no",
        save_strategy="steps",
        save_steps=100,
        save_total_limit=1,
        bf16=True,
        train_sampling_strategy="group_by_length",                # 长度相近的样本放一批,减少 padding
        torch_compile=False,                 # Windows 上不要开
        gradient_checkpointing=True,         # 用时间换显存,8GB 的关键
        seed=42,
        data_seed=42,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer,
        padding=True,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )

    # ── 6. 训练 ────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        processing_class=tokenizer,          # v5 的参数名
        data_collator=collator,
    )

    trainer.train()

    # 保存 LoRA 适配器(几十 MB),不是完整模型
    trainer.save_model(MODEL_DIR)
    print(f"适配器已保存到: {MODEL_DIR}")


if __name__ == "__main__":
    main()