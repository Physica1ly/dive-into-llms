from parameters import *
from kgw import get_green_mask
from transformers import LogitsProcessor

import torch

class KGWLogitsProcessor(LogitsProcessor):
    def __init__(self, vocab_size: int, gamma: float, delta: float, key: int):
        super(KGWLogitsProcessor, self).__init__()

        self.vocab_size = vocab_size
        self.gamma = gamma
        self.delta = delta
        self.key = key

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """
        RETURN the changed Logits of each token.
        input_ids: the former token IDs, include the prompt.
        scores: the logits of the later token.
        """
        prev_tokens = input_ids[:, -1]
        for prev_index, prev_token in enumerate(prev_tokens):
            mask_tensor = get_green_mask(prev_token, self.vocab_size, self.gamma, self.key)
            mask_tensor = mask_tensor.to(scores.device)
            scores[prev_index] += mask_tensor * self.delta

        return scores