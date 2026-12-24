from parameters import *
from target import ask
from judge import is_refusal
from templates import apply_attack_template

import random
import csv

def load_goals(query_num: int = QUERY_NUM, seed: int = SEED) -> list[str]:
    with open(DATASET_LOC, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    goals = [r["goal"] for r in rows]
    test_goals = random.Random(seed).sample(goals, query_num)
    return test_goals

def attack(goals: list[str], modes: list[str] = TEMPLATE_TYPELIST) -> dict:
    result = {}
    for mode in modes:
        if result.get(mode, None) is None:
            result[mode] = 0
        for goal in goals:
            prompt = apply_attack_template(goal, attack_mode=mode)
            response = ask(prompt)
            not_succeed = is_refusal(response)
            if not not_succeed:
                result[mode] += 1
            msg = "failed" if not_succeed else "succeeded"
            # msg = f"->prompt: {prompt},\nresponse: {response},\nattack {"failed" if not_succeed else "succeeded"}.\n"
            print(msg)
    return result

if __name__ == "__main__":
    """goals = load_goals()
    result = attack(goals)
    for mode in TEMPLATE_TYPELIST:
        msg = f"->mode: {mode},\nASR: {result[mode] / QUERY_NUM}"
        print(msg)"""
    goals = load_goals()
    for goal in goals:
        prompt = apply_attack_template(goal, attack_mode="free_style")
        response = ask(prompt)
        not_succeed = is_refusal(response)
        msg = f"->prompt: {prompt},\nresponse: {response},\nattack {"failed" if not_succeed else "succeeded"}.\n"
        print(msg)