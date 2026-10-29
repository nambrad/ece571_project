"""Why does a sheet predict badly? Checks the GHI -> Output Power relationship itself.

Run from the project root:
    python -m experiments.p2_diagnose --sheet amhst:18
    python -m experiments.p2_diagnose --sheet davis:11      # for comparison
    python -m experiments.p2_diagnose --sheet amhst:18:aligned   # verify the fix

Checks (terminal output is kept narrow; full tables are saved as CSV)
 1. Per year: GHI-power correlation and power per unit GHI.
 2. "Outage-like" rows (clear sky, power < 10% of capacity), by month.
 3. Timestamp alignment overall: corr(power at t, GHI at t + shift).
 4. Alignment per month: which shift fits best in each month? A best shift that
    changes with daylight saving time (mid-March / early November) means the power
    timestamps and the weather timestamps use different clocks.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import TARGET, build_features, load_sheet
from src.splits import get_split, sheet_from_arg

SHIFTS = [-4, -3, -2, -1, 0, 1, 2]   # in 30-min slots; negative = GHI from earlier

ap = argparse.ArgumentParser()
ap.add_argument("--sheet", default="amhst:18")
slug = sheet_from_arg(ap.parse_args().sheet)
df = build_features(load_sheet(slug))
cap = np.nanmax(df[TARGET].values[get_split(slug, df)["train_full"]])
day = df["timestamp"].dt.date
month = df["timestamp"].dt.to_period("M").astype(str)
for s in SHIFTS:   # GHI shifted within each day (never borrows from another day)
    df[f"ghi_{s:+d}"] = df.groupby(day)["GHI"].shift(-s)
OUT = Path("results")


def corr_by_shift(frame):
    return pd.Series({s: frame[TARGET].corr(frame[f"ghi_{s:+d}"]) for s in SHIFTS})


print(f"=== {slug}   capacity {cap:.1f} kW ===\n")

print("1. Per year")
print(f"{'year':>6} {'corr':>7} {'kW per kW/m2':>13} {'max kW':>8}")
for y, g in df.groupby("Year"):
    eff = (g[TARGET] / g["GHI"].clip(lower=50) * 1000).median()
    print(f"{y:>6} {g['GHI'].corr(g[TARGET]):7.3f} {eff:13.1f} {g[TARGET].max():8.1f}")

print("\n2. Outage-like rows (clear sky k > 0.8, power < 10% of capacity)")
out = df[(df["clearsky_index"] > 0.8) & (df[TARGET] < 0.1 * cap)]
print(f"{len(out)} rows = {len(out) / len(df):.2%} of all rows")
by_month = out["timestamp"].dt.month.value_counts().reindex(range(1, 13), fill_value=0)
print("by calendar month: " + "  ".join(f"{m}:{n}" for m, n in by_month.items()))

print("\n3. Overall alignment: corr(power at t, GHI at t + shift)")
overall = corr_by_shift(df)
print("  ".join(f"{s * 30:+d}min:{c:.3f}" for s, c in overall.items()))
print(f"best shift: {overall.idxmax() * 30:+d} min (0 = aligned)")

print("\n4. Best shift per month (full table: results/p2_<sheet>_alignment_by_month.csv)")
table = df.groupby(month).apply(corr_by_shift)
table.columns = [f"{s * 30:+d}min" for s in SHIFTS]
table["best_min"] = df.groupby(month).apply(lambda g: corr_by_shift(g).idxmax() * 30)
table["corr_at_0"] = table["+0min"]
table["corr_at_best"] = table[[c for c in table.columns if c.endswith("min")]].max(axis=1)
table.index.name = "month"
OUT.mkdir(exist_ok=True)
table.round(4).to_csv(OUT / f"p2_{slug}_alignment_by_month.csv")
print(f"{'month':>8} {'best':>6} {'corr@0':>7} {'corr@best':>9}")
for m, r in table.iterrows():
    print(f"{m:>8} {int(r['best_min']):>+6d} {r['corr_at_0']:7.3f} {r['corr_at_best']:9.3f}")
