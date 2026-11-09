"""Reproducibility check: do two results.csv files contain the same numbers?

Run from the project root:
    python -m experiments.compare_results results_before.csv results/results.csv

Matches experiments on (problem, setup, method, feature_set, train_on, test_on) and
compares every *_mean metric. Differences below the tolerance count as identical:
multithreaded tree libraries can differ in the last few decimal places between runs.
"""
import argparse

import pandas as pd

from src.metrics import KEY_COLS

ap = argparse.ArgumentParser()
ap.add_argument("before")
ap.add_argument("after")
ap.add_argument("--tol", type=float, default=1e-6)
args = ap.parse_args()

a = pd.read_csv(args.before).fillna({c: "" for c in KEY_COLS})
b = pd.read_csv(args.after).fillna({c: "" for c in KEY_COLS})
merged = a.merge(b, on=KEY_COLS, how="outer", suffixes=("_a", "_b"), indicator=True)

only_a = merged[merged["_merge"] == "left_only"]
only_b = merged[merged["_merge"] == "right_only"]
both = merged[merged["_merge"] == "both"]
metrics = sorted({c[:-2] for c in merged.columns if c.endswith("_mean_a")})

worst = []
for _, r in both.iterrows():
    diffs = {m: abs(r[f"{m}_a"] - r[f"{m}_b"]) for m in metrics
             if pd.notna(r[f"{m}_a"]) and pd.notna(r[f"{m}_b"])}
    if diffs:
        m = max(diffs, key=diffs.get)
        worst.append((diffs[m], m.removesuffix("_mean"), r["problem"], r["method"], r["feature_set"],
                      str(r["train_on"]).replace("_5hr_daily", "")))

worst.sort(reverse=True)
n_diff = sum(d > args.tol for d, *_ in worst)
print(f"experiments in both: {len(both)}   only in before: {len(only_a)}   "
      f"only in after: {len(only_b)}")
print(f"differences above {args.tol:g}: {n_diff}\n")
worst = [w for w in worst if w[0] > 0]
if worst:
    print("largest differences (any metric mean):")
    print(f"{'diff':>10}  {'metric':16s} {'prob':4s} {'method':16s} {'features':15s} data")
    for d, m, p, meth, fs, data in worst[:8]:
        print(f"{d:10.2e}  {m:16s} {p:4s} {meth:16s} {fs:15s} {data}")
for label, rows in [("only in before", only_a), ("only in after", only_b)]:
    for _, r in rows.iterrows():
        print(f"{label}: {r['problem']} {r['method']} {r['feature_set']} {r['train_on']}")
print("\nREPRODUCED" if n_diff == 0 and only_a.empty and only_b.empty else "\nCHECK THE ROWS ABOVE")
