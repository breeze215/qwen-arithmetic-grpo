"""Hold out 50 training questions per template (300 total) as a second evaluation set.

Runs that pass --exclude_csv holdout.csv never train on these, so validation (300) + holdout (300) gives 600 unseen
labelled questions for comparing checkpoints. Deterministic (seed 0); train_0005 (prompt p2's worked example) is never picked.
"""
import argparse, csv, random
from collections import defaultdict

from prompts import P2_EXAMPLE_ID
from shaping import template

p = argparse.ArgumentParser()
p.add_argument("--data", default="train.csv")
p.add_argument("--output", default="holdout.csv")
p.add_argument("--per_template", type=int, default=50)
a = p.parse_args()

with open(a.data, newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["id"] != P2_EXAMPLE_ID]
by = defaultdict(list)
for r in rows:
    by[template(r["expression"])].append(r)
rng = random.Random(0)
held = []
for t in sorted(by):
    held += rng.sample(by[t], a.per_template)
held.sort(key=lambda r: r["id"])
with open(a.output, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "expression", "difficulty", "answer"])
    w.writeheader()
    w.writerows({k: r[k] for k in w.fieldnames} for r in held)
print(f"wrote {len(held)} held-out rows to {a.output}")
