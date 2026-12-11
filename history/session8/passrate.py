"""Sample k completions per training question with an adapter and count how many are correct (DAPO-style filter).

GRPO learns nothing from a group whose k answers all score the same, so the questions worth training on are the ones
the current model gets right sometimes but not always (0 < n_correct < k). make_filtered.py keeps exactly those.

Sampling mirrors TRL 0.18.1 GRPO training exactly: temperature --temp, top_p 1, no top-k, no repetition penalty,
--max_new new tokens, the tokenizer's eos. Correctness uses the starter parser against the provided training label.

  python passrate.py --adapter runs/x/adapter --prompt p2 --exclude_csv holdout.csv --output filt/x_shard0.csv --shard 0 --num_shards 2
"""
import argparse, csv, json, time
from pathlib import Path

from common import load_base
from prompts import P2_EXAMPLE_ID, PROMPT_IDS, build_messages
from reward import INVALID, parse_answer
from shaping import template, uses_split

FIELDS = ["id", "expression", "difficulty", "answer", "template", "k", "n_correct", "n_valid", "n_split", "n_near_miss", "mean_tokens"]


def one_digit_off(pred, target):
    """A wrong answer with the same number of digits that differs from the target in exactly one digit, e.g. 2104 vs 2204.
    This is what the remaining greedy errors look like, so it measures whether sampled mistakes are realistic ones."""
    p, t = str(pred), str(target)
    return pred != target and len(p) == len(t) and sum(x != y for x, y in zip(p, t)) == 1


def main(a):
    import torch
    from transformers import GenerationConfig
    from peft import PeftModel

    model, tok, device, _ = load_base(a.allow_cpu)
    model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()

    with open(a.data, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["id"] != P2_EXAMPLE_ID]  # the worked example in the prompt
    if a.exclude_csv:
        with open(a.exclude_csv, newline="") as f:
            held = {r["id"] for r in csv.DictReader(f)}
        rows = [r for r in rows if r["id"] not in held]
    rows = rows[a.shard :: a.num_shards]
    if a.limit:
        rows = rows[: a.limit]
    print(f"{len(rows)} questions x {a.k} samples (shard {a.shard}/{a.num_shards})", flush=True)

    cfg = GenerationConfig(max_new_tokens=a.max_new, do_sample=True, temperature=a.temp, top_p=1.0, top_k=None, min_p=None,
                           repetition_penalty=1.0, pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
                           eos_token_id=tok.eos_token_id)
    torch.manual_seed(a.seed + a.shard)
    out, start = [], time.monotonic()
    for i in range(0, len(rows), a.batch):
        batch = rows[i : i + a.batch]
        prompts = [tok.apply_chat_template(build_messages(r["expression"], a.prompt), tokenize=False, add_generation_prompt=True)
                   for r in batch]
        enc = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        with torch.inference_mode():
            ids = model.generate(**enc, generation_config=cfg, num_return_sequences=a.k, use_model_defaults=False)
        gen = ids[:, enc["input_ids"].shape[1] :]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        n_tok = (gen != tok.pad_token_id).sum(dim=1).tolist()
        for j, r in enumerate(batch):  # generate returns the k samples of each prompt consecutively
            ts, ns = texts[j * a.k : (j + 1) * a.k], n_tok[j * a.k : (j + 1) * a.k]
            preds = [parse_answer(t) for t in ts]
            splits = [uses_split(r["expression"], t) for t in ts]
            out.append({"id": r["id"], "expression": r["expression"], "difficulty": r["difficulty"], "answer": r["answer"],
                        "template": template(r["expression"]), "k": a.k,
                        "n_correct": sum(p == int(r["answer"]) for p in preds), "n_valid": sum(p != INVALID for p in preds),
                        "n_split": sum(bool(s) for s in splits),
                        "n_near_miss": sum(p != INVALID and one_digit_off(p, int(r["answer"])) for p in preds), "mean_tokens": sum(ns) / len(ns)})
        print(f"  {min(i + a.batch, len(rows))}/{len(rows)} questions, {time.monotonic() - start:.0f}s", flush=True)

    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    mixed = sum(0 < r["n_correct"] < a.k for r in out)
    print(json.dumps({"questions": len(out), "k": a.k, "mixed": mixed, "all_correct": sum(r["n_correct"] == a.k for r in out),
                      "all_wrong": sum(r["n_correct"] == 0 for r in out),
                      "temp": a.temp, "seconds": time.monotonic() - start}), flush=True)


def _test():
    assert one_digit_off(2104, 2204) and one_digit_off(827, 837) and one_digit_off(-15, -16)
    assert not one_digit_off(2204, 2204) and not one_digit_off(99, 100) and not one_digit_off(2104, 2215)


if __name__ == "__main__":
    _test()
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--prompt", choices=PROMPT_IDS, default="p2")
    p.add_argument("--data", type=Path, default=Path("train.csv"))
    p.add_argument("--exclude_csv", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--max_new", type=int, default=128)
    p.add_argument("--batch", type=int, default=16, help="questions per generate call (x k sequences)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--allow_cpu", action="store_true")
    main(p.parse_args())
