"""Fixed prompt templates. A run picks one by id; inference must use the same id.

p0: the supplied starter prompt (reward.messages), kept for the baseline comparison.
p1: asks for one operation per line and shows one fixed worked example that
    splits a 2-digit x 2-digit product. The example expression is not in any split.
p2: like p1, but the split instruction is explicit and the worked example is a training question.
p3: p2 plus small-step addition and subtraction (add the hundreds separately, subtract tens then ones), aimed at the
    hundreds-digit slips that are nearly all of the remaining errors. Same worked example question as p2.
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

# p2: one operation per line, explicit tens/ones split. The worked example is training question
# train_0005 (76 * 92 - 36 = 6956) and that row is excluded from training (P2_EXAMPLE_ID).
P2 = (
    "Calculate {expression}. Use standard order of operations. Work step by step with one operation per line. "
    "To multiply two 2-digit numbers, split the second number into tens and ones. "
    "End with a separate line FINAL: followed by the integer answer.\n\n"
    "Example for 76 * 92 - 36:\n"
    "76 * 90 = 6840\n"
    "76 * 2 = 152\n"
    "6840 + 152 = 6992\n"
    "6992 - 36 = 6956\n"
    "FINAL: 6956"
)
P2_EXAMPLE_ID = "train_0005"

# p3: same question, with the 4-digit addition and subtraction broken into steps that each change one or two digits.
P3 = (
    "Calculate {expression}. Use standard order of operations. Work step by step with one operation per line. "
    "To multiply two 2-digit numbers, split the second number into tens and ones. "
    "Add and subtract in small steps: add the hundreds separately, and subtract the tens and the ones separately. "
    "End with a separate line FINAL: followed by the integer answer.\n\n"
    "Example for 76 * 92 - 36:\n"
    "76 * 90 = 6840\n"
    "76 * 2 = 152\n"
    "6840 + 100 = 6940\n"
    "6940 + 52 = 6992\n"
    "6992 - 30 = 6962\n"
    "6962 - 6 = 6956\n"
    "FINAL: 6956"
)


def build_messages(expression, prompt_id="p2"):
    if prompt_id == "p0":
        return _starter_messages(expression)
    if prompt_id in ("p1", "p2", "p3"):
        return [{"role": "user", "content": {"p1": P1, "p2": P2, "p3": P3}[prompt_id].format(expression=expression)}]
    raise ValueError(f"unknown prompt id {prompt_id!r}")


PROMPT_IDS = ("p0", "p1", "p2", "p3")
