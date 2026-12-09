"""Question templates, the split-multiplication check, and shaped rewards.

Everything here reads the question text and the model's completion as strings. Nothing computes an
arithmetic result: the only correctness signal is the provided training label (rule 5 allows the reward
to compare against it).
"""
import re

from reward import INVALID, parse_answer

# Short names for the six question templates (used for data reweighting and per-template metrics).
TEMPLATES = {
    "N + N": "add",
    "N - N": "sub",
    "N * N": "mul1",          # 2-digit x 1-digit
    "N + N * N": "addmul",
    "(N - N) * N": "submul",
    "N * N - N": "mulsub",    # 2-digit x 2-digit, then subtract: the hard one
}


def template(expression):
    return TEMPLATES.get(re.sub(r"\d+", "N", expression.strip()), "other")


def _has_product(text, x, y):
    return re.search(rf"(?<!\d){x}\s*\*\s*{y}(?!\d)", text) is not None


def uses_split(expression, completion):
    """True if a 2-digit x 2-digit product in `expression` is split into tens and ones in `completion`
    (e.g. 76 * 92 -> '76 * 90' and '76 * 2', or the same split of the other factor).
    None if the question has no such product to split (wrong template, or a factor ending in 0)."""
    if template(expression) != "mulsub":
        return None
    a, b = re.findall(r"\d+", expression)[:2]
    splittable = [(x, y) for x, y in ((a, b), (b, a)) if len(y) == 2 and y[1] != "0"]
    if not splittable:
        return None
    return any(_has_product(completion, x, y[0] + "0") and _has_product(completion, x, y[1]) for x, y in splittable)


def _texts(completions):
    return [c[0]["content"] if isinstance(c, list) else c for c in completions]


def split_bonus_reward(completions, answer, expression, bonus=0.2, **kwargs):
    """Starter reward (1.0 correct / 0.1 valid-but-wrong / 0.0 invalid) plus `bonus` when a valid answer
    comes with the tens/ones split of a 2-digit x 2-digit product. Order: correct+split > correct > split-wrong > wrong."""
    out = []
    for t, a, e in zip(_texts(completions), answer, expression):
        p = parse_answer(t)
        r = 1.0 if p == int(a) else 0.1 if p != INVALID else 0.0
        if p != INVALID and uses_split(e, t):
            r += bonus
        out.append(r)
    return out


if __name__ == "__main__":
    assert template("76 * 92 - 36") == "mulsub" and template("(43 - 17) * 6") == "submul" and template("36 + 7 * 8") == "addmul"
    good = "76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956"
    inline = "76 * 92 = 76 * 90 + 76 * 2 = 6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956"
    other = "92 * 70 = 6440\n92 * 6 = 552\n6440 + 552 = 6992\n6992 - 36 = 6956\nFINAL: 6956"
    direct = "76 * 92 - 36 = 6992 - 36 = 6956\nFINAL: 6956"
    near = "76 * 25 = 1\n76 * 90 = 6840\nFINAL: 6956"  # '76 * 2' must not match inside '76 * 25'
    assert uses_split("76 * 92 - 36", good) and uses_split("76 * 92 - 36", inline) and uses_split("76 * 92 - 36", other)
    assert not uses_split("76 * 92 - 36", direct) and not uses_split("76 * 92 - 36", near)
    assert uses_split("47 * 70 - 90", direct) is False and uses_split("40 * 70 - 9", direct) is None
    assert uses_split("17 * 5", good) is None
    r = split_bonus_reward([good, direct, good.replace("6956", "6957"), "6956"], [6956] * 4, ["76 * 92 - 36"] * 4)
    assert [round(x, 2) for x in r] == [1.2, 1.0, 0.3, 0.0], r
    print("shaping tests passed")
