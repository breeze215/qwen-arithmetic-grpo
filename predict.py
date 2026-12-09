"""Exact inference script: one greedy completion per question, fixed prompt, starter parser.

  python predict.py --adapter runs/v1_attn/adapter --prompt p1 --data test.csv --output submission.csv

Writes <output>.csv (id,answer), <output>.jsonl (completions) and, for labelled data, <output>.metrics.json.
Keep --batch fixed when reproducing: padded FP16 batches can flip rare greedy ties.
Greedy decoding applies the model's default repetition penalty (1.1 for Qwen2.5-0.5B-Instruct) unless --rep_penalty
is given; GRPO training samples with none (1.0). Every submission so far used the default.
"""
import argparse, csv, json, time
from pathlib import Path

from common import load_base
from prompts import PROMPT_IDS, build_messages
from reward import INVALID, parse_answer
from shaping import TEMPLATES, template, uses_small_steps, uses_split


def main(a):
    import torch
    model, tok, device, _ = load_base(a.allow_cpu)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    model.config.use_cache = True

    with open(a.data, newline="") as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[: a.limit]

    preds, traces = [], []
    start = time.monotonic()
    for i in range(0, len(rows), a.batch):
        batch = rows[i : i + a.batch]
        prompts = [tok.apply_chat_template(build_messages(r["expression"], a.prompt), tokenize=False,
                                           add_generation_prompt=True) for r in batch]
        enc = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
        inputs = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device)}
        extra = {} if a.rep_penalty is None else {"repetition_penalty": a.rep_penalty}
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id, use_cache=True, **extra)
        gen = ids[:, inputs["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for r, t, g in zip(batch, texts, gen):
            n_tok = int((g != tok.pad_token_id).sum())
            pred = parse_answer(t)
            preds.append({"id": r["id"], "answer": pred})
            tr = {"id": r["id"], "expression": r["expression"], "difficulty": r.get("difficulty"),
                  "completion": t, "prediction": pred, "tokens": n_tok}
            if "answer" in r:
                tr["target"] = int(r["answer"])
            traces.append(tr)
    secs = time.monotonic() - start

    out = a.output
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "answer"])
        w.writeheader()
        w.writerows(preds)
    out.with_suffix(".jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))

    metrics = {"n": len(rows), "invalid": sum(p["answer"] == INVALID for p in preds),
               "hit_token_limit": sum(t["tokens"] >= a.max_new for t in traces),
               "mean_tokens": sum(t["tokens"] for t in traces) / max(len(traces), 1),
               "seconds": secs, "prompt": a.prompt, "max_new": a.max_new, "rep_penalty": a.rep_penalty,
               "adapter": str(a.adapter) if a.adapter else None}
    from collections import Counter
    top, top_n = Counter(p["answer"] for p in preds).most_common(1)[0] if preds else (None, 0)
    metrics["most_common_answer"] = top  # collapse check: one answer for everything
    metrics["most_common_answer_frac"] = top_n / max(len(preds), 1)
    split = [uses_split(t["expression"], t["completion"]) for t in traces]
    split = [x for x in split if x is not None]
    metrics["split_rate_mulsub"] = sum(split) / len(split) if split else None  # how often a*b products get split
    small = [uses_small_steps(t["expression"], t["completion"]) for t in traces]
    small = [x for x in small if x is not None]
    metrics["small_step_rate_mulsub"] = sum(small) / len(small) if small else None  # a*b-c worked in small +/- steps
    if rows and "answer" in rows[0]:
        for level in ("all", "easy", "medium", "hard"):
            sel = [t for t in traces if level == "all" or t["difficulty"] == level]
            if sel:
                metrics[f"acc_{level}"] = sum(t["prediction"] == t["target"] for t in sel) / len(sel)
        for name in TEMPLATES.values():
            sel = [t for t in traces if template(t["expression"]) == name]
            if sel:
                metrics[f"acc_{name}"] = sum(t["prediction"] == t["target"] for t in sel) / len(sel)
        out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics), flush=True)
    print(f"Saved {len(preds)} predictions to {out}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("validation.csv"))
    p.add_argument("--adapter", type=Path)
    p.add_argument("--output", type=Path, default=Path("predictions.csv"))
    p.add_argument("--prompt", choices=PROMPT_IDS, default="p1")
    p.add_argument("--max_new", type=int, default=128)
    p.add_argument("--rep_penalty", type=float, default=None, help="override the model's default repetition penalty (1.1)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--allow_cpu", action="store_true")
    main(p.parse_args())
