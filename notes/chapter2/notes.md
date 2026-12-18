# chapter2

## 无样本：大模型按照自己理解的方式输出

## 少样本：大模型寻找规律并找到输出范式

## 样本影响输出结果：
- review = "a lots of money but the love in it is ridiculously horrible."

- ZERO：{"aspect_terms":[{"term":"money","polarity":"neutral"},{"term":"love","polarity":"negative"}]}

- FEW：[[money, positive], [love, negative]]

### 改坏FEW组的最后一个样例之后
- review = "a lot of money but the love in it is ridiculously horrible."

- ZERO：{"aspect_terms":[{"term":"money","polarity":"neutral"},{"term":"love","polarity":"negative"}]}

- FEW：[[money, negative], [love, negative]]