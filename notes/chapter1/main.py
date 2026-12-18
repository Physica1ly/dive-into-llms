from LocParameters import *
from model_bert import BertForSequenceClassification
from data_utils import *
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoConfig

import torch

args, _=get_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(args.model_name)
config = AutoConfig.from_pretrained(args.model_name, num_labels=args.num_labels)
model = BertForSequenceClassification.from_pretrained(args.model_name, config=config, use_kernels=False).to(DEVICE)

train_data = load_data(args, "traindata")
train_dataset = DFDataset(train_data, tokenizer, args.max_length, False)
train_dataloader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, shuffle=True)
train_data_size = len(train_dataloader)

test_data = load_data(args, "testdata")
test_dataset = DFDataset(test_data, tokenizer, args.max_length, False)
test_dataloader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, shuffle=False)
test_data_size = len(test_dataloader)

optimizer = AdamW(model.parameters(), lr=args.lr)

@torch.no_grad()
def get_acc():
    model.eval()
    total_loss = 0
    total_cnt = 0
    for batch in test_dataloader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        output = model(**batch)
        
        total_loss += (output.logits.argmax(dim=-1) == batch["labels"]).sum().item()
        total_cnt += batch["labels"].size(0)
    model.train()
    return total_loss / total_cnt


model.train()
for epoch_round in range(args.epochs):
    for data_round, batch in enumerate(train_dataloader):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        output = model(**batch)
        loss: torch.Tensor = output.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if data_round % max(1, int(train_data_size / 10)) == 0:
            print(get_acc())

torch.save(model.state_dict(), MODEL_PATH+"\\dllm_chapter1.pth")