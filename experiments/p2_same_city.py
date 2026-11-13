"""Problem 2, same-city regression: baselines and classical models.

Run from the project root:
    python -m experiments.p2_same_city                               # Davis 6-year, all methods
    python -m experiments.p2_same_city --sheets davis:11 amhst:18    # several sheets
    python -m experiments.p2_same_city --sheets amhst:18:aligned     # timestamp-corrected Amherst
    python -m experiments.p2_same_city --methods ridge random_forest # some methods only

Every run (method x feature set x seed) is appended to results/runs.jsonl, then
results/results.csv is rebuilt. Seed-0 test predictions are saved to
results/predictions/ for plots and error analysis.
"""
import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge

from src.metrics import log_run, regression_metrics, summarize
from src.splits import SEEDS, prepare_same_city, set_seed, sheet_from_arg

PROBLEM, SETUP = "P2", "same_city"
PRED_DIR = Path("results/predictions")


# ── Methods ─────────────────────────────────────────────────────────────
# Each returns (normalized test predictions, params to log, feature-set label to log).
def persistence_lag1(d, seed):
    """Reference only: 'power 30 min ago'. A FORECAST baseline (no training), included
    so the nowcasting models can be compared against it in one table."""
    pred = d["df"]["power_lag1"].values[d["idx_test"]] / d["capacity"]
    return pred, {}, "none"


def linear_ghi(d, seed):
    """The nowcasting baseline: Output Power ~ a * GHI + b (EDA: r = 0.97)."""
    j = d["features"].index("GHI")
    model = LinearRegression().fit(d["X_train_full"][:, [j]], d["y_train_full"])
    return model.predict(d["X_test"][:, [j]]), {}, "ghi_only"


def ridge(d, seed):
    """Linear regression on every feature. Small L2 penalty because the cloud one-hot
    columns always sum to 1, which makes plain least squares numerically fragile."""
    params = {"alpha": 1.0}
    model = Ridge(**params).fit(d["X_train_full"], d["y_train_full"])
    return model.predict(d["X_test"]), params, None


def random_forest(d, seed):
    """Untuned defaults for now; tuning on the validation set comes in week 2."""
    params = {"n_estimators": 300, "min_samples_leaf": 2, "n_jobs": -1}
    model = RandomForestRegressor(random_state=seed, **params)
    model.fit(d["X_train_full"], d["y_train_full"])
    return model.predict(d["X_test"]), params, None


def lightgbm(d, seed):
    """Gradient-boosted trees (Geron ch. 7, 'Gradient Boosting'). Each tree fits the
    errors left by the trees before it. Untuned; row/column subsampling makes the
    seed matter, so the std over seeds is not zero."""
    from lightgbm import LGBMRegressor
    params = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31,
              "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
              "n_jobs": -1, "verbose": -1}
    model = LGBMRegressor(random_state=seed, **params)
    model.fit(d["X_train_full"], d["y_train_full"])
    return model.predict(d["X_test"]), params, None


def mlp(d, seed):
    """Neural network (Geron ch. 10, 'Building a Regression MLP'): 2 hidden layers of
    128 and 64 ReLU units with 10% dropout, Adam, MSE loss. Early stopping on the
    validation split picks the epoch count, then it is retrained on train + val
    (src/nn.py). Seed 0 also saves its learning curve."""
    from src.nn import mlp as build_mlp, save_learning_curve, train_two_phase
    n = d["X_train"].shape[1]
    arch = {"hidden": (128, 64), "dropout": 0.1, "lr": 1e-3}
    model, info = train_two_phase(
        lambda: build_mlp(n, **arch), d["X_train"], d["y_train"], d["X_val"], d["y_val"],
        d["X_train_full"], d["y_train_full"], seed)
    if seed == SEEDS[0]:
        fs = "regression_lags" if "power_lag1" in d["features"] else "regression"
        Path("figures").mkdir(exist_ok=True)
        save_learning_curve(info["history"], info["best_epoch"],
                            f"{d['slug']}  MLP  [{fs}]  seed {seed}",
                            Path("figures") / f"p2_{d['slug']}_mlp_{fs}_learning_curve.png")
    params = {**arch, **{k: v for k, v in info.items() if k != "history"}}
    return model.predict(d["X_test"], verbose=0).ravel(), params, None


# method name -> (function, feature sets to run it on)
METHODS = {
    "persistence_lag1": (persistence_lag1, ["regression"]),
    "linear_ghi": (linear_ghi, ["regression"]),
    "ridge": (ridge, ["regression", "regression_lags"]),
    "random_forest": (random_forest, ["regression", "regression_lags"]),
    "lightgbm": (lightgbm, ["regression", "regression_lags"]),
    "mlp": (mlp, ["regression", "regression_lags"]),
}


# ── Runner ──────────────────────────────────────────────────────────────
def save_predictions(d, method, fs_label, pred):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    idx = d["idx_test"]
    np.savez(PRED_DIR / f"{PROBLEM}_{SETUP}_{method}_{fs_label}_{d['slug']}.npz",
             timestamp=d["df"]["timestamp"].values[idx].astype("datetime64[m]"),
             y_true=d["y_test"], y_pred=pred, capacity=d["capacity"])


def run(sheets, methods):
    cache = {}  # (slug, feature set) -> prepared arrays, built once and reused
    for slug in sheets:
        for name in methods:
            fn, feature_sets = METHODS[name]
            for fs in feature_sets:
                if (slug, fs) not in cache:
                    cache[slug, fs] = prepare_same_city(slug, fs)
                d = cache[slug, fs]
                scores = []
                for seed in SEEDS:
                    set_seed(seed)
                    t0 = time.perf_counter()
                    pred, params, fs_label = fn(d, seed)
                    secs = round(time.perf_counter() - t0, 2)
                    fs_label = fs_label or fs
                    m = regression_metrics(d["y_test"], pred, d["capacity"])
                    log_run(PROBLEM, SETUP, name, seed, m, feature_set=fs_label,
                            train_on=slug, test_on=slug, n_train=len(d["y_train_full"]),
                            n_test=len(d["y_test"]), fit_seconds=secs, params=params)
                    if seed == SEEDS[0]:
                        save_predictions(d, name, fs_label, pred)
                    scores.append(m["nrmse"])
                short = slug.replace("_5hr_daily", "")
                print(f"{short:20s} {name:17s} {fs_label:15s} {np.mean(scores):.4f} "
                      f"± {np.std(scores, ddof=1):.4f} {secs:5.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", nargs="+", default=["davis:11"],
                    help="city:start_year[:aligned], e.g. davis:11 amhst:18 amhst:18:aligned")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    args = ap.parse_args()
    sheets = [sheet_from_arg(s) for s in args.sheets]

    print(f"{'sheet':20s} {'method':17s} {'features':15s} {'nRMSE mean ± std':16s} {'fit':>5s}")
    run(sheets, args.methods)
    print("\n=== results/results.csv ===")
    summarize()
