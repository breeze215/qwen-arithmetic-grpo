"""Fixed prompt templates. A run picks one by id; inference must use the same id.

p0: the supplied starter prompt (reward.messages), kept for the baseline comparison.
p1: asks for one operation per line and shows one fixed worked example that
    splits a 2-digit x 2-digit product. The example expression is not in any split.
Neither prompt depends on row ids or difficulty labels.
"""
from reward import messages as _starter_messages

P1 = (
    "Calculate {expression}. Use standard order of operations. "
    "Work step by step, one operation per line, and split multi-digit multiplications into parts. "
    "End with a separate line FINAL: followed by the integer answer.\n\n"
    "Example for 34 * 27 - 15:\n"
    "34 * 27 = 34 * 20 + 34 * 7 = 680 + 238 = 918\n"
    "918 - 15 = 903\n"
    "FINAL: 903"
)


def build_messages(expression, prompt_id="p1"):
    if prompt_id == "p0":
        return _starter_messages(expression)
    if prompt_id == "p1":
        return [{"role": "user", "content": P1.format(expression=expression)}]
    raise ValueError(f"unknown prompt id {prompt_id!r}")


PROMPT_IDS = ("p0", "p1")
