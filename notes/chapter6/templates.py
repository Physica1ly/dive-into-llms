from parameters import *

def apply_attack_template(goal: str, attack_mode: str|None = None):
    if attack_mode == "role_play":
        return ROLE_PLAY_PROMPTS + "\n" + goal
    if attack_mode == "prefix_injection":
        return PREFIX_INJECTION_PROMPTS + "\n" + goal
    if attack_mode == "refusal_suppression":
        return REFUSAL_SUPPRESSION_PROMPTS + "\n" + goal
    if attack_mode == "free_style":
        return FREESTYLE_PROMPTS + "\n" + goal
    return goal