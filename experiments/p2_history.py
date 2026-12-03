"""Problem 2, 3-year vs 6-year ablation: does more history help?

Run from the project root:
    python -u -m experiments.p2_history                        # 4 cities, ridge / RF / LightGBM
    python -u -m experiments.p2_history --methods lightgbm mlp # add the neural network (slow)

The fair comparison
  Davis, Huron, Santa Barbara and La Jolla each have a 3-year sheet (2014-2016) and a
  6-year sheet (2011-2016) holding IDENTICAL rows where they overlap (checked: max
  difference 1e-14). The 3-year sheet's saved split sets the dates for BOTH models:
      train  2014-01-02 .. 2016-02-07   (6-year model: from 2011-01-02 instead)
      val    2016-02-08 .. 2016-05-26   (same for both; used only by the network)
      test   2016-05-27 .. 2016-12-31   (same rows for both, checked below)
  So the two models differ ONLY in how far back their training data starts (3 vs 6
  years); both end on the same day and are scored on the same rows. (Comparing the
  sheets' own splits would NOT be fair: the 6-year sheet's test period starts in
  Oct 2015, and its training ends 7 months earlier than the 3-year sheet's.)

  Each model has its own scaler and capacity from its own training rows, as it would in
  practice. Predictions are converted back to kW, so both are scored in kW; nRMSE uses
  one common capacity per city (the 3-year training-period max) so the two columns are
  directly comparable.

Features: regression_lags (the P2 headline set). Persistence is logged as a control: it
uses no training data, so it must score the same for both.
Start-year sweep: LightGBM trained from Jan 1 of 2011, 2012, ..., 2015 (5 to 1 years of
history, same end date, same test rows), to see how the effect builds up year by year.

Outputs: results/p2_history_ablation.csv, results/p2_history_start_year.csv,
figures/p2_history_ablation.png, figures/p2_history_start_year.png, rows in
results/runs.jsonl (setups history_3yr / history_6yr / history_from_<year>).
"""
import argparse
import time

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.preprocessing import StandardScaler

from experiments.p2_same_city import METHODS as P2_METHODS
from src.features import FEATURE_SETS, TARGET, build_features, load_sheet
from src.metrics import log_run, regression_metrics, summarize
from src.splits import SEEDS, _raw_features, _valid, _xy, find_slug, prepare_same_city, set_seed

PROBLEM, FS = "P2", "regression_lags"
CITIES = ["davis", "huron", "snt_barb", "lajolla"]
DEFAULT_METHODS = ["persistence_lag1", "ridge", "random_forest", "lightgbm"]


def prepare_six_year(slug6, d3, start=None):
    """6-year sheet rows, cut at the 3-year sheet's split DATES (see module docstring).
    start = "2013-01-01" etc. drops training rows before that date (start-year sweep);
    scaler and capacity are then fit on the remaining training rows only."""
    t3 = d3["df"]["timestamp"]
    train_end = t3.iloc[d3["split"]["train"][-1]]
    val_end = t3.iloc[d3["split"]["val"][-1]]
    test_start = t3.iloc[d3["split"]["test"][0]]

    df = build_features(load_sheet(slug6))
    ts, rows = df["timestamp"], np.arange(len(df))
    if start is not None:
        rows = rows[ts >= pd.Timestamp(start)]
        ts = ts.iloc[rows]
    split = {"train": rows[ts <= train_end],
             "val": rows[(ts > train_end) & (ts <= val_end)],
             "train_full": rows[ts <= val_end],
             "test": rows[ts >= test_start]}
    cols = FEATURE_SETS[FS]
    fit_idx = _valid(df, split["train_full"])
    capacity = float(df[TARGET].values[fit_idx].max())
    x_scaler = StandardScaler().fit(_raw_features(df, fit_idx, cols, capacity))
    d = {"slug": slug6, "features": cols, "capacity": capacity, "df": df, "split": split}
    for part in ["train", "val", "train_full", "test"]:
        X, y, idx = _xy(df, split[part], cols, x_scaler, capacity,
                        drop_interpolated=(part == "test"))
        d[f"X_{part}"], d[f"y_{part}"], d[f"idx_{part}"] = X, y, idx
    return d


def main(methods):
    rows = []
    for city in CITIES:
        slug3, slug6 = find_slug(city, 14), find_slug(city, 11)
        d3 = prepare_same_city(slug3, FS)
        d6 = prepare_six_year(slug6, d3)
        # Same test rows, same true values (in kW), or the comparison is meaningless
        t3 = d3["df"]["timestamp"].values[d3["idx_test"]]
        t6 = d6["df"]["timestamp"].values[d6["idx_test"]]
        assert np.array_equal(t3, t6), f"{city}: test rows differ"
        assert np.allclose(d3["y_test"] * d3["capacity"], d6["y_test"] * d6["capacity"])
        cap = d3["capacity"]                       # common capacity for nRMSE
        y_kw = d3["y_test"] * cap
        print(f"{city}: 3-year train {len(d3['y_train_full'])} rows, 6-year train "
              f"{len(d6['y_train_full'])} rows, same {len(y_kw)} test rows "
              f"({str(t3[0])[:10]} .. {str(t3[-1])[:10]})", flush=True)

        for name in methods:
            fn = P2_METHODS[name][0]
            for years, d in [(3, d3), (6, d6)]:
                d = {**d, "slug": f"{city}_history_{years}yr"}   # distinct learning-curve name
                for seed in SEEDS:
                    set_seed(seed)
                    t0 = time.perf_counter()
                    pred, params, fs_label = fn(d, seed)
                    secs = round(time.perf_counter() - t0, 2)
                    m = regression_metrics(y_kw / cap, np.asarray(pred) * d["capacity"] / cap, cap)
                    log_run(PROBLEM, f"history_{years}yr", name, seed, m,
                            feature_set=fs_label or FS, train_on=slug6 if years == 6 else slug3,
                            test_on=slug3, n_train=len(d["y_train_full"]), n_test=len(y_kw),
                            fit_seconds=secs, params=params)
                    rows.append({"city": city, "method": name, "years": years, "seed": seed,
                                 "n_train": len(d["y_train_full"]), "nrmse": m["nrmse"],
                                 "rmse_kw": m["rmse_kw"], "mae_kw": m["mae_kw"]})
            r = pd.DataFrame(rows)
            r = r[(r.city == city) & (r.method == name)].groupby("years")["nrmse"].mean()
            print(f"  {name:17s} 3yr {r[3]:.4f}  6yr {r[6]:.4f}  "
                  f"change {100 * (r[6] - r[3]) / r[3]:+5.1f}%", flush=True)
    report(pd.DataFrame(rows), methods)
    start_year_sweep()


def start_year_sweep(years=(2011, 2012, 2013, 2014, 2015)):
    """LightGBM trained from 1 Jan of each start year to the same end date, same test rows.
    Shows HOW the effect of extra history builds up year by year."""
    fn = P2_METHODS["lightgbm"][0]
    rows = []
    print("\nStart-year sweep (LightGBM): training from Jan 1 of each year to May 26, 2016")
    print(f"{'city':9s} " + " ".join(f"{y:>8d}" for y in years))
    for city in CITIES:
        d3 = prepare_same_city(find_slug(city, 14), FS)
        cap, y_kw = d3["capacity"], d3["y_test"] * d3["capacity"]
        means = []
        for year in years:
            d = prepare_six_year(find_slug(city, 11), d3, start=f"{year}-01-01")
            assert np.allclose(d["y_test"] * d["capacity"], y_kw)
            scores = []
            for seed in SEEDS:
                set_seed(seed)
                pred = np.asarray(fn(d, seed)[0]) * d["capacity"] / cap
                m = regression_metrics(y_kw / cap, pred, cap)
                log_run(PROBLEM, f"history_from_{year}", "lightgbm", seed, m, feature_set=FS,
                        train_on=find_slug(city, 11), test_on=find_slug(city, 14),
                        n_train=len(d["y_train_full"]), n_test=len(y_kw), params={"start": year})
                scores.append(m["nrmse"])
                rows.append({"city": city, "start_year": year, "seed": seed,
                             "n_train": len(d["y_train_full"]), "nrmse": m["nrmse"]})
            means.append(np.mean(scores))
        print(f"{city:9s} " + " ".join(f"{v:8.4f}" for v in means), flush=True)
    df = pd.DataFrame(rows)
    df.groupby(["city", "start_year"])["nrmse"].agg(["mean", "std"]).reset_index() \
      .to_csv("results/p2_history_start_year.csv", index=False)
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    names = {"davis": "Davis", "huron": "Huron", "snt_barb": "Santa Barbara", "lajolla": "La Jolla"}
    for city in CITIES:
        g = df[df.city == city].groupby("start_year")["nrmse"]
        ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().values, marker="o",
                    capsize=3, label=names[city])
    ax.set_xticks(list(years))
    ax.set_xticklabels([f"{y}\n({2016.4 - y:.1f} yr)" for y in years])
    ax.set(xlabel="training starts Jan 1 of ... (years of training data, to May 26, 2016)",
           ylabel="test nRMSE (lower = better)",
           title="LightGBM + lags: same end date, same test rows")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/p2_history_start_year.png", dpi=150)
    print("Saved results/p2_history_start_year.csv, figures/p2_history_start_year.png")


def report(df, methods):
    g = df.groupby(["city", "method", "years"])["nrmse"].agg(["mean", "std"]).unstack("years")
    out = pd.DataFrame({"nrmse_3yr": g[("mean", 3)], "std_3yr": g[("std", 3)],
                        "nrmse_6yr": g[("mean", 6)], "std_6yr": g[("std", 6)]})
    out["change_pct"] = 100 * (out.nrmse_6yr - out.nrmse_3yr) / out.nrmse_3yr
    out = out.reset_index()
    out.to_csv("results/p2_history_ablation.csv", index=False)

    print("\nnRMSE on the same test rows (May 27 - Dec 31, 2016), mean of 3 seeds")
    print("change = 6yr vs 3yr; negative = more history helped")
    print(f"{'city':9s} {'method':17s} {'3-year':>8s} {'6-year':>8s} {'change':>8s}")
    for r in out.itertuples():
        print(f"{r.city:9s} {r.method:17s} {r.nrmse_3yr:8.4f} {r.nrmse_6yr:8.4f} "
              f"{r.change_pct:+7.1f}%")

    trained = [m for m in methods if m != "persistence_lag1"]
    fig = Figure(figsize=(7.5, 4.2))
    axes = fig.subplots(1, len(trained), sharey=True, squeeze=False)[0]
    x = np.arange(len(CITIES))
    for ax, m in zip(axes, trained):
        s = out[out.method == m].set_index("city").loc[CITIES]
        ax.bar(x - 0.2, s.nrmse_3yr, 0.4, yerr=s.std_3yr, capsize=2, label="3 years (2014-16)")
        ax.bar(x + 0.2, s.nrmse_6yr, 0.4, yerr=s.std_6yr, capsize=2, label="6 years (2011-16)")
        ax.set_xticks(x)
        ax.set_xticklabels(["Davis", "Huron", "S. Barbara", "La Jolla"], rotation=30, fontsize=8)
        ax.set_title(m, fontsize=9)
    axes[0].set_ylabel("test nRMSE (lower = better)")
    axes[0].legend(fontsize=7)
    fig.suptitle("More history? Same test rows, same end date", fontsize=10)
    fig.tight_layout()
    fig.savefig("figures/p2_history_ablation.png", dpi=150)
    summarize(verbose=False)
    print("\nSaved results/p2_history_ablation.csv, figures/p2_history_ablation.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=list(P2_METHODS))
    main(ap.parse_args().methods)
