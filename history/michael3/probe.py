"""Diagnostic: sample k completions per question (temperature > 0, as GRPO does) and count how often the model
splits 2-digit x 2-digit products, writes a parseable answer, and is correct. Training-time analysis only; it is
never used to make predictions.

  python probe.py --data train.csv --template mulsub --limit 100 --k 8 --prompt p2 --output probes/base_p2
"""
import argparse, csv, json
from pathlib import Path

from common import load_base
from prompts import PROMPT_IDS, build_messages
from reward import INVALID, parse_answer
from shaping import template, uses_split


def main(a):
    import torch
    model, tok, device, _ = load_base(a.allow_cpu)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    torch.manual_seed(a.seed)
    with open(a.data, newline="") as f:
        rows = [r for r in csv.DictReader(f) if not a.template or template(r["expression"]) == a.template]
    rows = rows[: a.limit] if a.limit else rows

    samples = []
    for i in range(0, len(rows), a.batch):
        batch = rows[i : i + a.batch]
        prompts = [tok.apply_chat_template(build_messages(r["expression"], a.prompt), tokenize=False,
                                           add_generation_prompt=True) for r in batch]
        enc = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
        with torch.inference_mode():
            ids = model.generate(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device),
                                 max_new_tokens=a.max_new, do_sample=True, temperature=a.temp, top_p=1.0, top_k=0,
                                 num_return_sequences=a.k, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, t in enumerate(texts):
            r = batch[j // a.k]
            p = parse_answer(t)
            samples.append({"id": r["id"], "expression": r["expression"], "completion": t, "prediction": p,
                            "target": int(r["answer"]), "split": bool(uses_split(r["expression"], t))})

    n = len(samples)
    valid = [s for s in samples if s["prediction"] != INVALID]
    split = [s for s in samples if s["split"]]
    summary = {
        "n_samples": n, "n_questions": len(rows), "k": a.k, "temp": a.temp, "prompt": a.prompt,
        "adapter": str(a.adapter) if a.adapter else None,
        "valid_rate": len(valid) / n, "correct_rate": sum(s["prediction"] == s["target"] for s in samples) / n,
        "split_rate": len(split) / n,
        "split_and_valid_rate": sum(s["prediction"] != INVALID for s in split) / n,
        "split_and_correct_rate": sum(s["prediction"] == s["target"] for s in split) / n,
        "questions_with_a_correct_split": len({s["id"] for s in split if s["prediction"] == s["target"]}),
        "questions_with_any_split": len({s["id"] for s in split}),
    }
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print("PROBE " + json.dumps(summary), flush=True)
    for s in split[:3]:
        print("  split example:", s["expression"], "->", s["completion"].replace("\n", " | ")[:200], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("train.csv"))
    p.add_argument("--template", default="mulsub")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--prompt", choices=PROMPT_IDS, default="p2")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--max_new", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="probes/probe")
    p.add_argument("--allow_cpu", action="store_true")
    main(p.parse_args())
