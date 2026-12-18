from torch.utils.data import Dataset

import torch
import pandas as pd

def load_data(args, split):
    df = pd.read_csv(f"{args.data_root}\\{split}.csv")    # change .csv to vocabs.
    texts = df["text"].values.tolist()    # get the column named "text".
    labels = df["target"].values.tolist()    # get the column named "target".
    return texts, labels

class DFDataset(Dataset):
    def __init__(self, data, tokenizer, max_length, is_test):
        """
        data: [[texts], [labels]].
        """
        super(DFDataset, self).__init__()

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.texts = data[0]
        self.labels = data[1]
        self.is_test = is_test

    def __len__(self):
        """
        return the Length of dataframe
        """
        return len(self.texts)

    def __getitem__(self, index):
        """
        return dict("input_ids", "attention_masks", "target_ids"(if not test))
        """
        text = str(self.texts[index])
        source = self.tokenizer(    # HuggingFace tokenizer
            text,
            max_length=self.max_length,
            padding="max_length",    # pad to max_length
            truncation=True,    # cut when length bigger than max_length
            return_tensors="pt"    # output pytorch.Tensor
            # return_attention_mask=True     # get attention_mask(where get [pad] as 0)
        )
        source_ids = source["input_ids"].squeeze(0)
        source_mask = source["attention_mask"].squeeze(0)
        data_sample = {
            "input_ids": source_ids,
            "attention_mask": source_mask
        }

        if not self.is_test:
            label = self.labels[index]
            target_ids = torch.tensor(label).squeeze(0)
            data_sample["labels"] = target_ids

        return data_sample