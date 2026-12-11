"""Single-GPU LoRA + GRPO training (TRL 0.18.1). Every run starts from the frozen base model,
or from a saved adapter with --init_adapter (e.g. an SFT warm start).

Example (v1):
  python train.py --output runs/v1_attn --prompt p1 --targets attn --rank 7
"""
import argparse, csv, json, math, time
from pathlib import Path

from common import CAP, TARGETS, count_trainable, load_base
from prompts import P2_EXAMPLE_ID, PROMPT_IDS, build_messages
from reward import arithmetic_reward
from shaping import TEMPLATES, example_numbers, split_bonus_reward, template

REWARDS = {"starter": arithmetic_reward, "split": split_bonus_reward}


def parse_mix(spec):
    """'mulsub=3,submul=0.5' -> {'mulsub': 3.0, 'submul': 0.5}; unlisted templates keep weight 1."""
    w = {t: 1.0 for t in TEMPLATES.values()}
    for part in filter(None, (spec or "").split(",")):
        k, v = part.split("=")
        assert k in w, f"unknown template {k!r}; choose from {sorted(w)}"
        w[k] = float(v)
    return w


def reweight(rows, weights, seed):
    """Repeat each row floor(w) times plus once more with probability frac(w), then shuffle."""
    import random
    rng = random.Random(seed)
    out = []
    for r in rows:
        w = weights[template(r["expression"])]
        out += [r] * (int(w) + (rng.random() < w - int(w)))
    rng.shuffle(out)
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("train.csv"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prompt", choices=PROMPT_IDS, default="p1")
    p.add_argument("--reward", choices=sorted(REWARDS), default="starter")
    p.add_argument("--split_bonus", type=float, default=0.2, help="bonus for --reward split")
    p.add_argument("--format_credit", type=float, default=0.1, help="--reward split: reward for a valid but wrong answer")
    p.add_argument("--copy_guard", action="store_true", help="--reward split: wrong answers copied from the prompt example score 0")
    p.add_argument("--ungated", action="store_true", help="--reward split: pay the split bonus even when the final line doesn't parse")
    p.add_argument("--carry_ungated", action="store_true", help="pay --carry_bonus for small-step working even when wrong")
    p.add_argument("--carry_bonus", type=float, default=0.0,
                   help="--reward split: extra reward for a correct a*b-c answer worked in small add/subtract steps")
    p.add_argument("--exclude_csv", type=Path, default=None, help="drop training rows whose id is in this csv (held-out set)")
    p.add_argument("--mix", default="", help="template weights, e.g. mulsub=3,submul=0.5,add=0.15 (default 1 each)")
    # LoRA
    p.add_argument("--targets", choices=sorted(TARGETS), default="attn")
    p.add_argument("--rank", type=int, default=7)
    p.add_argument("--alpha", type=float, default=None, help="default 2*rank, as in the starter")
    p.add_argument("--init_adapter", type=Path, default=None, help="continue from this adapter instead of a fresh one")
    # GRPO / sampling
    p.add_argument("--num_gen", type=int, default=8, help="completions per prompt (group size)")
    p.add_argument("--prompts_per_step", type=int, default=4)
    p.add_argument("--micro", type=int, default=8, help="completions per forward/backward microbatch")
    p.add_argument("--max_new", type=int, default=128)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.0, help="KL coefficient; 0 skips the reference pass")
    p.add_argument("--loss_type", choices=["grpo", "bnpo", "dr_grpo"], default="dr_grpo")
    p.add_argument("--no_scale_rewards", action="store_true", help="don't divide advantages by group std")
    # optimisation
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--sched", default="constant_with_warmup")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--epochs", type=float, default=1.0, help="passes over train prompts; ignored if --steps set")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow_cpu", action="store_true", help="smoke tests only")
    return p.parse_args(argv)


def build_model(a):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    model, tok, device, bf16 = load_base(a.allow_cpu)
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, str(a.init_adapter), is_trainable=True)
    else:
        cfg = LoraConfig(task_type="CAUSAL_LM", r=a.rank, lora_alpha=a.alpha or 2 * a.rank,
                         target_modules=TARGETS[a.targets], lora_dropout=0.0, bias="none")
        model = get_peft_model(model, cfg)
    # FP32 trainable adapters are needed for FP16 gradient scaling (starter note).
    for prm in model.parameters():
        if prm.requires_grad:
            prm.data = prm.data.float()
    n = count_trainable(model)
    print(f"Trainable parameters: {n:,}", flush=True)
    assert 0 < n <= CAP, f"{n} trainable parameters exceeds the {CAP:,} cap"
    return model, tok, device, bf16, n


def main(a):
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(a.seed)
    model, tok, device, bf16, n = build_model(a)

    with open(a.data, newline="") as f:
        rows = list(csv.DictReader(f))
    if a.exclude_csv:
        with open(a.exclude_csv, newline="") as f:
            held = {r["id"] for r in csv.DictReader(f)}
        rows = [r for r in rows if r["id"] not in held]
        print(f"excluded {len(held)} held-out rows", flush=True)
    if a.prompt in ("p2", "p3"):  # their worked example is a training question; don't train on that row
        rows = [r for r in rows if r["id"] != P2_EXAMPLE_ID]
    weights = parse_mix(a.mix)
    rows = reweight(rows, weights, a.seed)
    counts = {t: sum(template(r["expression"]) == t for r in rows) for t in weights}
    print(f"training rows after reweighting: {len(rows)} {counts}", flush=True)
    ds = Dataset.from_list([{"prompt": build_messages(r["expression"], a.prompt), "answer": int(r["answer"]),
                             "expression": r["expression"], "difficulty": r["difficulty"]} for r in rows])
    reward_fn = REWARDS[a.reward]
    if a.reward == "split":
        from functools import partial, update_wrapper
        guard = frozenset(example_numbers(build_messages("0 + 0", a.prompt)[0]["content"])) if a.copy_guard else frozenset()
        print(f"reward: split bonus {a.split_bonus} ({'ungated' if a.ungated else 'gated'}), format credit {a.format_credit}, "
              f"carry bonus {a.carry_bonus} ({'ungated' if a.carry_ungated else 'gated'}), copy guard {sorted(guard)}", flush=True)
        reward_fn = update_wrapper(partial(split_bonus_reward, bonus=a.split_bonus, format_credit=a.format_credit, guard=guard,
                                           gated=not a.ungated, carry_bonus=a.carry_bonus,
                                           carry_gated=not a.carry_ungated),
                                   split_bonus_reward)

    gen_per_step = a.prompts_per_step * a.num_gen
    assert gen_per_step % a.micro == 0, "prompts_per_step*num_gen must be divisible by micro"
    accum = gen_per_step // a.micro
    steps = a.steps or math.ceil(a.epochs * len(rows) / a.prompts_per_step)
    print(f"{steps} steps x {a.prompts_per_step} prompts x {a.num_gen} completions "
          f"(= {steps * a.prompts_per_step / len(rows):.2f} epochs); micro {a.micro}, accum {accum}", flush=True)

    a.output.mkdir(parents=True, exist_ok=True)
    cfg_dump = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    cfg_dump.update(trainable_parameters=n, steps_resolved=steps, grad_accum=accum, rows_per_template=counts)
    (a.output / "config.json").write_text(json.dumps(cfg_dump, indent=2))

    cfg = GRPOConfig(
        output_dir=str(a.output), max_steps=steps, per_device_train_batch_size=a.micro,
        gradient_accumulation_steps=accum, num_generations=a.num_gen,
        max_prompt_length=None, max_completion_length=a.max_new,
        learning_rate=a.lr, lr_scheduler_type=a.sched, warmup_steps=a.warmup,
        temperature=a.temp, top_p=1.0, top_k=None, beta=a.beta, loss_type=a.loss_type,
        scale_rewards=not a.no_scale_rewards, num_iterations=1,
        fp16=(device == "cuda" and not bf16), bf16=bf16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False, logging_steps=5, save_strategy="steps", save_steps=a.save_every, save_only_model=True,
        report_to="none", remove_unused_columns=False, seed=a.seed, use_cpu=(device == "cpu"),
        dataloader_num_workers=0,
    )
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok,
                          reward_funcs=reward_fn, train_dataset=ds)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    trainer.train()
    secs = time.monotonic() - start

    trainer.save_model(str(a.output / "adapter"))
    tok.save_pretrained(str(a.output / "adapter"))
    (a.output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = {"trainable_parameters": n, "seconds": secs, "steps": steps, "seed": a.seed,
             "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None,
             "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu"}
    (a.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


if __name__ == "__main__":
    main(parse_args())
