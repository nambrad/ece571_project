"""Raw vs timestamp-aligned Amherst, scored on the SAME test rows.

The aligned sheet has no target at 14:30 and 15:00 on daylight-saving days, so its
test set is smaller. Comparing each sheet on its own test set would mix the effect
of the fix with the effect of dropping late-afternoon rows. This script keeps only
test timestamps present in both and recomputes nRMSE from the saved seed-0
predictions (nothing is retrained).

Run from the project root, after p2_same_city.py on both sheets:
    python -m experiments.p2_compare_aligned
"""
from pathlib import Path

import numpy as np
import pandas as pd

PRED_DIR = Path("results/predictions")
RAW, ALIGNED = "amhst_5hr_daily_18_20", "amhst_5hr_daily_18_20_aligned"


def load(slug):
    out = {}
    for f in PRED_DIR.glob(f"P2_same_city_*_{slug}.npz"):
        label = f.stem.removeprefix("P2_same_city_").removesuffix(f"_{slug}")
        if slug == RAW and label.endswith("_aligned"):
            continue
        z = np.load(f)
        out[label] = pd.DataFrame({"t": z["timestamp"], "err": z["y_pred"] - z["y_true"]})
    return out


raw, aligned = load(RAW), load(ALIGNED)
models = sorted(set(raw) & set(aligned))
if not models:
    raise SystemExit("Run p2_same_city.py on amhst:18 and amhst:18:aligned first.")

rows = []
for m in models:
    both = raw[m].merge(aligned[m], on="t", suffixes=("_raw", "_aln"))
    nr_raw = np.sqrt((both["err_raw"] ** 2).mean())
    nr_aln = np.sqrt((both["err_aln"] ** 2).mean())
    rows.append({"model": m, "n_rows": len(both), "nrmse_raw": nr_raw,
                 "nrmse_aligned": nr_aln, "improvement": 1 - nr_aln / nr_raw})
table = pd.DataFrame(rows).sort_values("nrmse_aligned")
table.to_csv("results/p2_amherst_raw_vs_aligned.csv", index=False)

w = max(len(m) for m in models) + 1
print(f"Amherst raw vs aligned, same {table['n_rows'].iloc[0]} test rows (seed 0)\n")
print(f"{'model':<{w}} {'raw':>8} {'aligned':>8} {'better by':>10}")
for _, r in table.iterrows():
    print(f"{r['model']:<{w}} {r['nrmse_raw']:8.4f} {r['nrmse_aligned']:8.4f} {r['improvement']:10.1%}")
print("\nSaved results/p2_amherst_raw_vs_aligned.csv")
