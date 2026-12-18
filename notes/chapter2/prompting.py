from llm_client import chat

review = "a lot of money but the love in it is ridiculously horrible."

# ① 零样本:只给任务指令,不给例子
zero_shot = (
    "Given a review, extract the aspect term(s) and determine their corresponding "
    "sentiment polarity. Review: " + review
)

# ② 少样本:同一任务,先给 3 个范例
few_shot = """Given a review, extract the aspect term(s) and determine their corresponding sentiment polarity. Here are some examples:
Review: It runs perfectly.
Label: [[runs, positive]]
Review: The service is awful.
Label: [[service, negative]]
Review: lots of extra space but the keyboard is ridiculously small.
Label: [[space, positive], [keyboard, negative]]
Review: """ + review

# system 提示让输出更干净,两种方式用同一个,比较才公平
system = "你是一个信息抽取助手。只输出抽取结果,不要解释,不要重复原文。"

for name, prompt in [("zero-shot", zero_shot), ("few-shot", few_shot)]:
    print("=" * 30, name)
    print(chat(prompt, system=system))