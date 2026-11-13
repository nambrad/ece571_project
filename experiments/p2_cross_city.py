"""Problem 2, cross-city zero-shot: train on Davis, predict other cities untouched.

Run from the project root:
    python -m experiments.p2_cross_city
    python -m experiments.p2_cross_city --methods ridge lightgbm     # some methods only

Protocol
  - Every model is fit ONCE per seed on the source city's training period (Davis
    2011 - Oct 2015), exactly as in the same-city experiments, then applied to each
    target city with no retraining.
  - Targets are scored on their OWN test periods, so zero-shot and same-city numbers
    for a target use identical rows. The source never sees any target-period weather
    (Davis training ends before every target's test period starts).
  - Inputs are standardized with the SOURCE scaler. Power (target and lags) is divided
    by each city's own capacity, so a model predicts "fraction of capacity".
  - Amherst uses the timestamp-aligned sheet.
  - Each target is scored twice from the SAME trained model: with raw inputs
    (setup "cross_city") and with inputs clipped to the range seen in the source's
    training data (setup "cross_city_clipped"). Clipping uses training information
    only. It is a no-op for tree models (a value beyond the training maximum already
    falls in the same leaf) but stops a ReLU network extrapolating: Amherst snow
    pushes Surface Albedo to 67 Davis standard deviations, and the raw MLP then
    predicts up to 2x capacity. The clipped setup is the headline result.

Also prints the transfer gap: zero-shot nRMSE / same-city nRMSE for the same method,
when the same-city run exists (run p2_same_city.py on the targets first).
"""
import argparse
import time

import numpy as np
import pandas as pd

from experiments.p2_same_city import METHODS
from src.metrics import log_run, regression_metrics, summarize
from src.splits import SEEDS, prepare_cross_city, set_seed, sheet_from_arg

PROBLEM, SETUP, SETUP_CLIP = "P2", "cross_city", "cross_city_clipped"
DEFAULT_TARGETS = ["huron:11", "snt_barb:11", "lajolla:11", "amhst:18:aligned"]
TRANSFERABLE = ["linear_ghi", "ridge", "random_forest", "lightgbm", "mlp"]


def short(slug):
    return slug.replace("_5hr_daily", "")


def run(source, targets, methods):
    rows = []
    for name in methods:
        fn, feature_sets = METHODS[name]
        for fs in feature_sets:
            # One prepared copy per target: same source arrays, target test arrays
            # scaled with the source scaler and normalized by the target's capacity.
            per_target = [prepare_cross_city(source, t, fs) for t in targets]
            src = per_target[0]
            lo, hi = src["X_train_full"].min(axis=0), src["X_train_full"].max(axis=0)
            sizes = [len(p["y_target_test"]) for p in per_target]
            # Fit once; predict every target, raw and clipped, in one call by stacking
            blocks = [p["X_target_test"] for p in per_target] + \
                     [np.clip(p["X_target_test"], lo, hi) for p in per_target]
            stacked = {**src, "X_test": np.vstack(blocks)}
            for seed in SEEDS:
                set_seed(seed)
                t0 = time.perf_counter()
                pred_all, params, fs_label = fn(stacked, seed)
                secs = round(time.perf_counter() - t0, 2)
                fs_label = fs_label or fs
                chunks = np.split(pred_all, np.cumsum(sizes * 2)[:-1])
                for i, pred in enumerate(chunks):
                    p, setup = per_target[i % len(targets)], (SETUP if i < len(targets) else SETUP_CLIP)
                    m = regression_metrics(p["y_target_test"], pred, p["target_capacity"])
                    log_run(PROBLEM, setup, name, seed, m, feature_set=fs_label,
                            train_on=source, test_on=p["target_slug"],
                            n_train=len(src["y_train_full"]), n_test=len(pred),
                            fit_seconds=secs, params=params)
                    rows.append({"method": name, "features": fs_label, "target": p["target_slug"],
                                 "setup": setup, "seed": seed, "nrmse": m["nrmse"]})
            done = pd.DataFrame([r for r in rows if r["method"] == name and r["features"] == fs_label
                                 and r["setup"] == SETUP_CLIP])
            line = "  ".join(f"{short(t)[:8]} {g['nrmse'].mean():.4f}"
                             for t, g in done.groupby("target", sort=False))
            print(f"{name:13s} {fs_label:15s} {line}")
    return pd.DataFrame(rows)


def clipping_effect(rows):
    """Raw vs clipped nRMSE from the same trained models (only rows that changed)."""
    t = (rows.groupby(["method", "features", "target", "setup"])["nrmse"].mean()
             .unstack("setup").reset_index())
    t["change"] = t[SETUP_CLIP] - t[SETUP]
    t.to_csv("results/p2_cross_city_clipping_effect.csv", index=False)
    changed = t[t["change"].abs() > 0.0005].sort_values("change")
    print("\nEffect of clipping inputs to the source training range (same models)")
    if changed.empty:
        print("  no method changed by more than 0.0005")
    else:
        print(f"{'target':20s} {'method':13s} {'features':15s} {'raw':>7s} {'clipped':>8s}")
        for _, r in changed.iterrows():
            print(f"{short(r['target']):20s} {r['method']:13s} {r['features']:15s} "
                  f"{r[SETUP]:7.4f} {r[SETUP_CLIP]:8.4f}")
    print(f"  ({len(t) - len(changed)} of {len(t)} method/target pairs unchanged; "
          "trees are always unchanged)")


def transfer_gap(source, targets):
    """Zero-shot vs same-city for each target and method (results.csv, mean of seeds)."""
    s = pd.read_csv("results/results.csv")
    zs = s[(s.setup == SETUP_CLIP) & (s.train_on == source)]
    sc = s[s.setup == "same_city"]
    merged = zs.merge(sc, left_on=["method", "feature_set", "test_on"],
                      right_on=["method", "feature_set", "train_on"],
                      suffixes=("_zs", "_sc"), how="left")
    out = merged[["method", "feature_set", "test_on_zs", "nrmse_mean_zs", "nrmse_mean_sc"]].rename(
        columns={"test_on_zs": "target", "nrmse_mean_zs": "zero_shot", "nrmse_mean_sc": "same_city"})
    out["ratio"] = out["zero_shot"] / out["same_city"]
    out = out[out["target"].isin(targets)].sort_values(["target", "zero_shot"])
    out.to_csv("results/p2_cross_city_vs_same_city.csv", index=False)

    print("\nZero-shot (trained on Davis, clipped inputs) vs same-city (trained on the target)")
    print("ratio = zero-shot / same-city nRMSE; 1.00 = no loss from transferring\n")
    print(f"{'target':20s} {'method':13s} {'features':15s} {'zero-shot':>9s} {'same-city':>9s} {'ratio':>6s}")
    for _, r in out.iterrows():
        sc_txt = f"{r['same_city']:9.4f}" if pd.notna(r["same_city"]) else f"{'-':>9s}"
        ra_txt = f"{r['ratio']:6.2f}" if pd.notna(r["ratio"]) else f"{'-':>6s}"
        print(f"{short(r['target']):20s} {r['method']:13s} {r['feature_set']:15s} "
              f"{r['zero_shot']:9.4f} {sc_txt} {ra_txt}")
    print("\nSaved results/p2_cross_city_vs_same_city.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="davis:11")
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--methods", nargs="+", default=TRANSFERABLE, choices=TRANSFERABLE)
    args = ap.parse_args()
    source = sheet_from_arg(args.source)
    targets = [sheet_from_arg(t) for t in args.targets]

    print(f"Source: {short(source)}   nRMSE on each target's test period, clipped inputs "
          "(mean of 3 seeds)\n")
    rows = run(source, targets, args.methods)
    clipping_effect(rows)
    summarize(verbose=False)
    transfer_gap(source, targets)
