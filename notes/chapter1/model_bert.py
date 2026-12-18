from transformers import BertPreTrainedModel, BertModel, BertConfig
from transformers.modeling_outputs import SequenceClassifierOutput, BaseModelOutputWithPoolingAndCrossAttentions

import torch.nn as nn

class BertForSequenceClassification(BertPreTrainedModel):
    def __init__(self, config: BertConfig):
        """
        config: BertConfig object and save ->
            vocab_size=30522           词表大小(有多少个 token)
            hidden_size=768            隐藏维度,也就是每个 token 变成多长的向量
            num_hidden_layers=12       堆了几层 encoder
            num_attention_heads=12     每层几个注意力头
            intermediate_size=3072     FFN 中间层维度(一般 4x hidden_size)
            hidden_dropout_prob=0.1    dropout 概率
            max_position_embeddings=512  最长支持 512 个 token
            num_labels=2              分类类别数(分类任务专属,由你设置)
        """
        # 必须调用:基类会把 config 存成 self.config
        super(BertForSequenceClassification, self).__init__(config)

        self.num_labels = config.num_labels
        self.loss_func = nn.CrossEntropyLoss()
        # self.bert: Transformer Layers
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels=None):
        """
        input_ids      : (B, L) 的整数张量,token 的编号,0 是 [PAD],101 是 [CLS],102 是 [SEP]
        attention_mask : (B, L) 的 0/1 张量,1=真实 token,0=补齐的 [PAD],模型会忽略 0 的位置
        token_type_ids : (B, L) 的 0/1 张量,区分"第一句/第二句",单句任务可传 None
        labels         : (B,) 的整数张量,类别编号;训练时传,推理时不传
        """
        outputs: BaseModelOutputWithPoolingAndCrossAttentions = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        # outputs 的类型是 BaseModelOutputWithPoolingAndCrossAttentions,主要字段:
        #   last_hidden_state : (B, L, 768) 每个 token 的上下文向量
        #   pooler_output     : (B, 768)     [CLS] 位置的向量再过一层 Linear+tanh
        # 分类任务用 pooler_output —— 它就是"整句话"的浓缩表示。
        pooled = outputs.pooler_output

        logits = self.classifier(self.dropout(pooled))

        loss = None
        if labels is not None:
            loss = self.loss_func(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)