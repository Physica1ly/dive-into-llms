import argparse

DATASET_PATH = "D:\\Codes_for_Machine_Learning\\Data"
LOG_PATH = "D:\\Codes_for_Machine_Learning\\Logs"
MODEL_PATH = "D:\\Codes_for_Machine_Learning\\Models"

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_root", type=str,
                        default=f"{DATASET_PATH}/TextClassification",
                        help="包含 train.csv / val.csv / test.csv 的目录")
    parser.add_argument("--model_name", type=str, default="bert-base-uncased")
    parser.add_argument("--output_dir", type=str,default=f"{MODEL_PATH}/chapter1")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--num_labels", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)

    return parser.parse_known_args()