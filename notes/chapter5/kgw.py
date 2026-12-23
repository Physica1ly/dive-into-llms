from parameters import *

import torch
import math

def get_green_mask(prev_token: int, vocab_size: int = VOCAB_SIZE, gamma: float = GAMMA, key: int = KEY) -> torch.Tensor:
    """
    Return a bool tensor where true is green token.
    prev_token: The ID of the former token.
    vocab_size: the size of vocabulary.
    gamma: the rate of green list.
    key: an int for Hash.
    """
    seed: int = (int(prev_token) * C + key) % P

    mask_generator = torch.Generator(device="cpu")
    mask_generator.manual_seed(seed)
    temp_tensor = torch.rand(vocab_size, generator=mask_generator)
    # mask_tensor = torch.tensor([(True if temp < gamma else False) for temp in temp_tensor])
    mask_tensor = temp_tensor < gamma

    return mask_tensor

def detect(output, prompt_size: int, vocab_size: int = VOCAB_SIZE, gamma: float = GAMMA, key: int = KEY):
    generate_seq = output[0, prompt_size - 1:]
    seq_size = len(generate_seq)
    green = 0
    for i in range(1, seq_size):
        mask = get_green_mask(prev_token=int(generate_seq[i - 1]),
                              vocab_size=vocab_size,
                              gamma=gamma,
                              key=key
        )
        if mask[int(generate_seq[i])]:
            green += 1
    z = (green - gamma * (seq_size - 1)) / math.sqrt((seq_size - 1) * gamma * (1 - gamma))
    return z, green / (seq_size - 1)