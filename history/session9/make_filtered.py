"""Merge passrate.py shards and keep the questions the model gets right sometimes but not always (0 < n_correct < k).

  python make_filtered.py --passrates filt/x_shard0.csv filt/x_shard1.csv --merged filt/x_passrates.csv --output filt/x_train.csv

The output has train.csv's columns, so train.py can use it directly as --data.
"""
import argparse, csv
from collections import Counter

p = argparse.ArgumentParser()
p.add_argument("--passrates", nargs="+", required=True)
p.add_argument("--merged", required=True, help="all pass rates in one file (for the report)")
p.add_argument("--output", required=True)
p.add_argument("--min_rows", type=int, default=20, help="fail rather than train on a tiny set")
a = p.parse_args()

rows = []
for f in a.passrates:
    with open(f, newline="") as fh:
        rows += list(csv.DictReader(fh))
rows.sort(key=lambda r: r["id"])
assert len({r["id"] for r in rows}) == len(rows), "duplicate ids across shards"
with open(a.merged, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

keep = [r for r in rows if 0 < int(r["n_correct"]) < int(r["k"])]
k = int(rows[0]["k"])
print(f"{len(rows)} questions sampled {k}x: {len(keep)} mixed (kept), "
      f"{sum(int(r['n_correct']) == k for r in rows)} always right, {sum(int(r['n_correct']) == 0 for r in rows)} always wrong")
tot, kept = Counter(r["template"] for r in rows), Counter(r["template"] for r in keep)
for t in sorted(tot):
    acc = sum(int(r["n_correct"]) for r in rows if r["template"] == t) / (k * tot[t])
    print(f"  {t:7s} sampled accuracy {acc:.3f}   kept {kept[t]:4d} of {tot[t]}")
assert len(keep) >= a.min_rows, f"only {len(keep)} mixed questions; too few to train on"
with open(a.output, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "expression", "difficulty", "answer"])
    w.writeheader()
    w.writerows({c: r[c] for c in w.fieldnames} for r in keep)
print(f"wrote {len(keep)} rows to {a.output}")
