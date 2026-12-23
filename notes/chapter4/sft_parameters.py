# ── 可调参数 ────────────────────────────────────────────
MAX_LEN = 1536          # 训练序列长度上限(8GB 下 1024 可行,4096 不行)
NUM_PROC = 6            # 分词进程数,i7-14650HX 用 8 个性能核
N_TRAIN = 1000          # 最终训练样本数
MAX_NEW_TOKEN = 1024

DATASET_NAME = "zwhe99/DeepMath-103K"
T_MODEL_NAME = "deepseek-r1"
STU_MODEL_NAME = "Qwen/Qwen2.5-Math-1.5B"

OUTPUT_DIR = ".\\checkpoints"
LOGGING_DIR = ".\\checkpoints\\logs"
MODEL_DIR = ".\\checkpoints\\models"

