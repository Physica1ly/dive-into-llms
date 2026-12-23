# chapter5 模型水印与模型指纹

## 工程接口与协议

### transformers.output的结构

要区分两种"输出":

**1. 模型前向 `model(...)` 的返回**

`AutoModelForCausalLM` 返回一个 `CausalLMOutputWithPast` 对象,主要字段:

| 字段 | 形状 | 含义 |
|---|---|---|
| `logits` | `(B, T, V)` | 每个位置对词表的分数 |
| `loss` | 标量 | 只有传了 `labels` 才有 |
| `past_key_values` | — | KV cache(生成加速用) |
| `hidden_states` / `attentions` | — | 需 `output_hidden_states=True` |

**2. `model.generate(...)` 的返回**

默认返回一个 **`torch.Tensor`**,形状 `(B, P + N)`:

```
输出 = [ prompt 的 P 个 token id | 新生成的 N 个 token id ]
```

- 不是 `(B, T, V)` 的分数,而是整数编号
- `output[0, P:]` 是生成部分;`output[:, P:]` 保留 batch 维
- `return_dict_in_generate=True` 时返回 `GenerateDecoderOnlyOutput`:
  `.sequences` 是 token id,`.scores` 是每一步的 logits

**3. 在 `LogitsProcessor` 里拿到的 `scores`**

是 `(B, V)` 的浮点张量——当前这一步对词表的分数(softmax 之前)。每生成一步调用一次。

### 调用transformers.model的KWARGS们

**加载时(`from_pretrained`)**:

| 参数 | 作用 |
|---|---|
| `dtype=torch.bfloat16` | 权重精度(v5 叫 `dtype`,4.x 叫 `torch_dtype`) |
| `device_map="auto"` | 自动放到可用 GPU |
| `use_kernels=False` | 禁用 Hub 内核(v5 默认开) |
| `quantization_config=` | 4-bit 量化(QLoRA) |

**生成时(`generate`)**:

| 参数 | 作用 |
|---|---|
| `max_new_tokens` | 最多生成多少个新 token |
| `do_sample=True` | 采样;False 为贪心解码 |
| `temperature` | 采样温度,越小越保守 |
| `top_p` / `top_k` | 核采样 / 前 k 采样 |
| `repetition_penalty` | 重复词惩罚(>1 抑制复读) |
| `logits_processor` | 自定义的分数修改器(水印就在这) |
| `return_dict_in_generate` | 返回对象而非裸张量 |
| `pad_token_id` / `eos_token_id` | 填充符 / 结束符 |

### transformers.LogitsProcessorList & LogitsProcessor

**LogitsProcessor** 是一个可调用对象,规定:

```python
__call__(self, input_ids: LongTensor(B, T), scores: FloatTensor(B, V)) -> FloatTensor(B, V)
```

它在每一步采样之前被调用,可以任意修改 `scores`,返回修改后的分数。
内置例子:`RepetitionPenaltyLogitsProcessor`、`MinLengthLogitsProcessor`。
水印就是一个自定义处理器。

**LogitsProcessorList** 是容器,按顺序把多个处理器串起来:

```python
processor = LogitsProcessorList([p1, p2])
scores = p1(input_ids, scores)
scores = p2(input_ids, scores)
```

`generate(logits_processor=...)` 接受 `LogitsProcessorList`(或列表)。
注意和 `logits_warper`(温度、top_p 等)是分开的两套。

### python的文件读写

```python
# 写文本
with open(path, "w", encoding="utf-8") as f:
    f.write("hello\n")

# 读文本
with open(path, "r", encoding="utf-8") as f:
    text = f.read()

# 按行读
with open(path, "r", encoding="utf-8") as f:
    lines = [l.strip() for l in f if l.strip()]

# 追加
with open(path, "a", encoding="utf-8") as f:
    f.write("more\n")
```

要点:
- `with` 保证文件自动关闭(不写 `close()` 容易丢数据)
- Windows 上一定要写 `encoding="utf-8"`,否则默认 GBK 读中文会报错
- 模式:`r` 读、`w` 覆盖写、`a` 追加、`rb`/`wb` 二进制
- JSON:`json.dump(obj, f, ensure_ascii=False)` / `json.load(f)`;每个对象一行就是 jsonl

## 理论知识

### Z-SCORES检测的数学原理

记 T 为生成的 token 数,第 i 个 token 命中绿名单记为 `X_i = 1`,否则 0;总命中数 `G = ΣX_i`。

**零假设(无水印文本)**:

- 绿名单由前一个 token 哈希得到,和文本内容无关
- 每个位置"是绿词"的概率恰好是 `P(X_i = 1) = γ`
- 假设各位置独立 → `G ~ Binomial(T, γ)`

```
E[G] = γT
Var[G] = T·γ·(1-γ)
```

由中心极限定理,T 较大时:

```
z = (G - γT) / sqrt(T·γ·(1-γ))  ~  N(0, 1)
```

**有水印文本**:绿词概率被抬高到 `p > γ`,于是

```
E[z] ≈ (p - γ) · sqrt(T) / sqrt(γ(1-γ))   → 随长度 T 的平方根增长
```

所以:
- 无水印:`z` 基本落在 ±2 内;阈值 4 对应的单侧误报率 `P(N(0,1)>4) ≈ 3×10⁻⁵`
- 有水印:`z` 随 T 增长,越长越明显

**三个前提**(不满足时 z 会偏离):位置之间独立;绿名单和文本独立;绿名单比例严格为 γ。
base 模型复读时 z 乱跳,就是因为"独立"假设被破坏(有效样本数远小于 T)。

### KGW的数学原理

**嵌入**:每一步

```
1. 用前一个 token 和密钥哈希,把词表随机分成 绿(比例 γ)/红
2. 绿词的 logit 加 δ:  logit'_i = logit_i + δ · 1[green_i]
3. 按修改后的分布采样
```

加 δ 相当于把绿词的权重乘以 `e^δ`:

```
P(green) = γ·e^δ / (γ·e^δ + (1-γ))
```

例如 γ=0.25, δ=2.0 → 均匀分布下理论 P(green) ≈ 0.71(实测绿率约 0.5,因为真实词分布不均匀)。

**检测**:逐个 token 重算绿名单 → 数绿词 → 算 z → `z > 阈值` 判为有水印。
检测只需要 tokenizer、密钥、词表大小,**不需要模型权重**。

**代价与权衡**:
- δ 越大 → z 越高、检测越准,但文本质量下降
- T 越短 → z 越不稳定(∝√T)
- 低熵文本(代码、列表、复读)→ 水印变弱
- 改写/翻译攻击会改变 token 序列 → 哈希链断开 → z 下降(KGW 鲁棒性弱)

### 其他模型水印方法

| 方法 | 思路 | 特点 |
|---|---|---|
| Unigram(Kirchenbauer 等) | 绿名单固定,和上下文无关 | 实现简单;对词替换类攻击弱 |
| KGW | 绿名单由前一个 token 哈希得到 | 本章实现,依赖上下文 |
| SIR / X-SIR(X-SIR 仓库) | 基于语义不变的等价词集合分组,而非简单哈希 | 改写后仍可检测,鲁棒性更强 |
| SemStamp | 用句子嵌入做局部敏感哈希,在语义空间划分绿区 | 语义级鲁棒 |
| SynthID(DeepMind) | 多层密钥 + tournament sampling | 对改写、截断更鲁棒,工业级 |
| 图像水印(Tree-Ring / 频域水印) | 在生成/像素频域嵌入 | 对应多模态场景 |

**水印 vs 模型指纹**:
- 水印(watermark):标记**生成内容**的来源(这段文字是不是模型写的)
- 模型指纹(fingerprint):标记**模型本身**(识别某模型是否被蒸馏/盗用),例如在权重或输出行为里嵌入特定模式
- 本章主要做水印,"模型指纹"是章标题里的延伸主题

**常见攻击**:paraphrase(改写)、translation(翻译)、DIP / token 替换、删除绿词、截断重写——攻击后 z 下降越快,方法越脆弱。

## 实验结果

- 10 条 prompt,`Qwen2.5-1.5B-Instruct`,`γ=0.25, δ=2.0, T=150`
- 无水印 z:mean=0.27,min=-0.66,max=1.60(符合 N(0,1))
- 有水印 z:mean=6.87,min=5.25,max=8.39
- 阈值 z>4:TPR=1.000,FPR=0.000,AUC=1.000
