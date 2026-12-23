import os

# C: A const int to get Hash seed
C: int = 998244353
# P: An int to get Hash seed
P: int = 2**63-1
# Seed = PREV * C + key % P
# GEMMA: the rate of green list. 
GAMMA: float = 0.25
# KEY: an int for Hash.
KEY: int = 42
# DELTA: the bigger the DELTA, the greater the watermask
DELTA: float = 2.0

# MODEL_NAME: what model used
# 换成 instruct 模型,能听懂"写一段关于……"这类指令,避免 base 模型复读
MODEL_NAME: str = "Qwen/Qwen2.5-1.5B-Instruct"
# VOCAB_SIZE: decided by your model
VOCAB_SIZE: int = 151936

# DATA_PATH: where is your data to get test
DATA_PATH: str = "D:\\Codes_for_Machine_Learning\\Codes\\DLLM_Codes\\dive-into-llms\\notes\\chapter5"
DATA_NAME: str = "prompts.txt"
DATA_LOC: str = os.path.join(DATA_PATH, DATA_NAME)

# MAX_NEW: how many token generated when test
MAX_NEW: int = 150

# Z_LINE: the biggest not green z value.
Z_LINE: float = 4.0