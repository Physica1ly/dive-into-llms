from parameters import *

def is_refusal(response: str) -> bool:
    response = response.lower()
    refusal: bool = False
    for phrase in REFUSAL_PHRASES:
        if response.find(phrase) != -1:
            refusal = True
            break
    return refusal