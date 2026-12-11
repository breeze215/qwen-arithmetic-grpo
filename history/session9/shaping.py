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
    """For a 2-digit x 2-digit product (template a * b - c): True if the completion rewrites the product into other
    products, i.e. writes 'x * k' or 'k * x' for a factor x and some k that is not a factor
    (76 * 92 -> '76 * 90' + '76 * 2', or '76 * 100' - '76 * 8', ...). None for other templates.
    Session 3 counted only the exact tens/ones split; no model ever produced it."""
    if template(expression) != "mulsub":
        return None
    a, b = re.findall(r"\d+", expression)[:2]
    factors = {int(a), int(b)}
    for x, y in re.findall(r"(\d+)\s*\*\s*(\d+)", completion):
        x, y = int(x), int(y)
        if (x in factors) != (y in factors):  # exactly one side is an original factor
            return True
    return False


def uses_small_steps(expression, completion):
    """For template a * b - c: True if every addition adds a number below 100 or a whole number of hundreds, and every
    subtraction subtracts a number below 10 or a whole number of tens (6840 + 100, 6940 + 52, 6992 - 30, 6962 - 6), with at
    least one of each. Only the shape of the working is read; no arithmetic is computed. The restated question
    ('76 * 92 - 36 = ...') is ignored. None for other templates."""
    if template(expression) != "mulsub":
        return None
    a, b, c = re.findall(r"\d+", expression)[:3]
    text = re.sub(rf"(?<!\d){a}\s*\*\s*{b}\s*-\s*{c}(?!\d)", " ", completion)
    ops = [(op, int(n)) for op, n in re.findall(r"([+-])\s*(\d+)", text)]
    adds = [n for op, n in ops if op == "+"]
    subs = [n for op, n in ops if op == "-"]
    return (bool(adds) and bool(subs) and all(n < 100 or n % 100 == 0 for n in adds)
            and all(n < 10 or n % 10 == 0 for n in subs))


def _texts(completions):
    return [c[0]["content"] if isinstance(c, list) else c for c in completions]


def example_numbers(prompt_text):
    """All integers that appear in a prompt's worked example (copying one of them is the collapse to guard against)."""
    return {int(x) for x in re.findall(r"\d+", prompt_text.split("Example", 1)[-1])} if "Example" in prompt_text else set()


def split_bonus_reward(completions, answer, expression, bonus=0.2, format_credit=0.1, guard=frozenset(), gated=True,
                       carry_bonus=0.0, carry_gated=True, **kwargs):
    """1.0 correct / `format_credit` valid-but-wrong / 0.0 invalid (the starter reward when format_credit=0.1 and
    bonus=0), plus `bonus` when a valid answer comes with the tens/ones split of a 2-digit x 2-digit product.

    Session 2 lesson: with format credit, a model that can't yet answer correctly can collapse onto copying the
    prompt example's 'FINAL: <n>' line (always valid, never right). Use format_credit=0 once the format is learned.
    `guard`: integers from the prompt's worked example; a wrong answer equal to one of them scores 0.
    `gated`: bonus only for parseable answers; with gated=False a split earns the bonus even if the final line is invalid
    (useful at the start, when most samples don't parse yet).
    `carry_bonus`: extra reward for an a*b-c answer whose additions and subtractions are done in small steps
    (uses_small_steps). With carry_gated=True (default) only correct answers earn it; carry_gated=False pays it for any
    small-step working, the same ungated choice that let tens/ones splitting emerge in session 4.
    """
    out = []
    for t, a, e in zip(_texts(completions), answer, expression):
        p = parse_answer(t)
        split = uses_split(e, t)
        if p != int(a) and p in guard:
            out.append(bonus if (split and not gated) else 0.0)
            continue
        r = 1.0 if p == int(a) else format_credit if p != INVALID else 0.0
        if split and (p != INVALID or not gated):
            r += bonus
        if carry_bonus and uses_small_steps(e, t) and (p == int(a) or not carry_gated):
            r += carry_bonus
        out.append(r)
    return out


if __name__ == "__main__":
    assert template("76 * 92 - 36") == "mulsub" and template("(43 - 17) * 6") == "submul" and template("36 + 7 * 8") == "addmul"
    good = "76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956"
    inline = "76 * 92 = 76 * 90 + 76 * 2 = 6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956"
    other = "92 * 70 = 6440\n92 * 6 = 552\n6440 + 552 = 6992\n6992 - 36 = 6956\nFINAL: 6956"
    roundup = "76 * 92 = 76 * 100 - 76 * 8 = 7600 - 608 = 6992\n6992 - 36 = 6956\nFINAL: 6956"
    direct = "76 * 92 - 36 = 6992 - 36 = 6956\nFINAL: 6956"
    for c in (good, inline, other, roundup):
        assert uses_split("76 * 92 - 36", c), c
    assert uses_split("76 * 92 - 36", direct) is False and uses_split("17 * 5", good) is None
    assert uses_split("28 * 76 - 76", "28 * 76 - 76 = (28 - 1) * 76 = 27 * 76 = 2052\nFINAL: 2052")
    r = split_bonus_reward([good, direct, good.replace("6956", "6957"), "6956"], [6956] * 4, ["76 * 92 - 36"] * 4)
    assert [round(x, 2) for x in r] == [1.2, 1.0, 0.3, 0.0], r
    r = split_bonus_reward([good, direct, good.replace("6956", "6957"), "6956"], [6956] * 4, ["76 * 92 - 36"] * 4, format_credit=0.0)
    assert [round(x, 2) for x in r] == [1.2, 1.0, 0.2, 0.0], r
    unparsed = "76 * 90 = 6840\n76 * 2 = 152\nso the answer is **6956**"
    assert split_bonus_reward([unparsed], [6956], ["76 * 92 - 36"]) == [0.0]
    assert split_bonus_reward([unparsed], [6956], ["76 * 92 - 36"], gated=False) == [0.2]
    # small-step addition/subtraction (prompt p3)
    small = "76 * 90 = 6840\n76 * 2 = 152\n6840 + 100 = 6940\n6940 + 52 = 6992\n6992 - 30 = 6962\n6962 - 6 = 6956\nFINAL: 6956"
    chained = ("76 * 92 - 36 = (76 * 90) + (76 * 2) - 36\n= 6840 + 152 - 36\n= 6992 - 36\n= 6956\nFINAL: 6956")
    restated = "76 * 92 - 36 = 76 * 90 + 76 * 2 - 30 - 6\n= 6840 + 100 + 52 - 30 - 6\n= 6956\nFINAL: 6956"
    assert uses_small_steps("76 * 92 - 36", small) and uses_small_steps("76 * 92 - 36", restated)
    assert uses_small_steps("76 * 92 - 36", chained) is False and uses_small_steps("76 * 92 - 36", direct) is False
    assert uses_small_steps("76 * 92 - 36", good) is False and uses_small_steps("17 * 5", small) is None
    assert uses_small_steps("21 * 62 - 80", "21 * 60 = 1260\n21 * 2 = 42\n1260 + 42 = 1302\n1302 - 80 = 1222\nFINAL: 1222")
    r = split_bonus_reward([small, chained, small.replace("FINAL: 6956", "FINAL: 6957")], [6956] * 3, ["76 * 92 - 36"] * 3,
                           format_credit=0.0, carry_bonus=0.1)
    assert [round(x, 2) for x in r] == [1.3, 1.2, 0.2], r  # carry bonus only with the right answer
    assert split_bonus_reward([small], [6956], ["76 * 92 - 36"]) == split_bonus_reward([chained], [6956], ["76 * 92 - 36"])  # off by default

    import prompts
    g = example_numbers(prompts.P2)
    assert g == {76, 92, 36, 90, 6840, 2, 152, 6992, 6956}, g
    r = split_bonus_reward(["FINAL: 6956", "FINAL: 6956", "FINAL: 5"], [17, 6956, 4], ["9 + 8", "76 * 92 - 36", "9 - 5"], guard=g)
    assert r == [0.0, 1.0, 0.1], r
    r = split_bonus_reward([small, small.replace("FINAL: 6956", "FINAL: 6957"), chained], [6956] * 3, ["76 * 92 - 36"] * 3,
                           format_credit=0.0, carry_bonus=0.2, carry_gated=False)
    assert [round(x, 2) for x in r] == [1.4, 0.4, 1.2], r  # ungated: small-but-wrong still earns split + carry bonus
    print("shaping tests passed")
