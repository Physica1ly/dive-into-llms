# chapter4: 数学推理与蒸馏

## 工程接口与协议

### datasets & Dataset + DataLoader
- `datasets` 是 HuggingFace 的数据库,`load_dataset()` 返回 `DatasetDict`
- 它的 `Dataset` 不是 `torch.utils.data.Dataset`:
  - 前者负责"下载/缓存/处理",自带 `.filter()` / `.map()`
  - 后者是"取第 i 条"的接口,需要自己写 `__len__` / `__getitem__`
- 关系:`Trainer` 内部把 HF Dataset 包成 torch Dataset,再用
  `DataCollatorForSeq2Seq` 拼 batch、做 padding
- 所以用 Trainer 时,只需要准备 HF Dataset;自己写训练循环时才需要 torch Dataset

### peft
- 参数高效微调工具箱,LoRA / QLoRA / Prefix Tuning 都在里面
- 不替代 transformers,而是套在模型外面:
  `model = get_peft_model(base_model, LoraConfig(...))`
- 训练时原权重冻结,只有 LoRA 的 A/B 矩阵有梯度
- `save_pretrained()` 只存适配器(几十 MB),不是 3GB 的底座
- 加载:`PeftModel.from_pretrained(base, adapter_dir)`

### transformers
- 负责模型结构、分词器、Trainer 训练循环
- `AutoModelForCausalLM` 加载"因果语言模型"(带 LM head,能做 next-token 预测)

## 各接口速查

- **`Tokenizer.apply_chat_template(messages, add_generation_prompt=?, tokenize=True, return_dict=True)`**
  - 按模型自带的对话模板,把 `[{role, content}, ...]` 拼成 token 序列
  - `add_generation_prompt=False`:训练时用(回答已经在 messages 里)
  - `add_generation_prompt=True`:推理时用(让模型从 assistant 位置开始生成)
  - Qwen 的模板会插入 `<|im_start|>` / `<|im_end|>` 等特殊 token

- **`AutoModelForCausalLM.from_pretrained(name, dtype=..., device_map="auto")`**
  - `dtype=torch.bfloat16`:1.5B 权重占约 3GB(fp32 要 6GB)
  - `device_map="auto"`:自动放到可用 GPU
  - 注意 transformers 5 里叫 `dtype`,4.x 叫 `torch_dtype`

- **`DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8, return_tensors="pt")`**
  - 把一个 batch 的变长序列补成矩阵
  - labels 的 padding 位置自动填 `-100`,loss 计算时忽略

- **`LoraConfig.target_modules`**
  - 决定给哪些线性层加 LoRA
  - `q/k/v/o_proj`(注意力)+ `gate/up/down_proj`(FFN)
  - 参数:`r=8` 秩、`lora_alpha=16` 缩放、`lora_dropout=0.05`

## 蒸馏过程

1. **教师数据生成(离线)**
   - 数据集里已含 DeepSeek-R1 的解法 `r1_solution_1`
   - 训练时**不调用教师模型**,相当于"把教师输出提前录下来"
   - 这就是"离线蒸馏/数据蒸馏",不是在线蒸馏

2. **数据筛选**
   - `final_answer` 必须是纯数字(否则无法自动判分)
   - 字符数预筛:解法太长的不处理,省分词时间
   - token 长度 ≤ MAX_LEN:8GB 显存跑不了长序列

3. **模板与分词**
   - 构造 `user: 题目` + `assistant:  thinking 解法`
   - 用 Qwen 的 chat template 转成 token

4. **labels 构造**
   - `labels = input_ids.copy()`
   - 因果 LM 内部自动错一位:用第 t 个 token 预测第 t+1 个
   - 本实现**没有屏蔽 prompt**:问题部分也参与 loss
   - 更常见的做法是把问题段的 labels 设成 -100,只对回答算 loss

5. **LoRA 训练**
   - 冻结 15 亿参数,只训练 920 万(0.59%)
   - 省掉的是梯度和优化器状态,不是权重
   - 等效 batch = 1 × 16(梯度累积),3 epoch

6. **评测**
   - 生成答案 → 正则抽最后一个数字 → 和 `final_answer` 比对
   - 题量太少时准确率不可信，结果见文末

## 评测结果
- 20 题准确率：base 0.65 → LoRA 0.25，出现退化
- 原因：显存不足造成的妥协让训练数据分布偏移（按长度筛样本，只剩简单短题），使原模型出现灾难性遗忘
- 学习率 1e-4 对 359 条样本、3 个 epoch 过大，加剧了遗忘