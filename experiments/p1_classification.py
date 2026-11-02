"""Problem 1, same-city classification: sky condition and generation regime.

Run from the project root:
    python -m experiments.p1_classification                     # default sheets, all methods
    python -m experiments.p1_classification --methods logreg     # some methods only
    python -m experiments.p1_classification --sky-sheets davis:11 --regime-sheets none

Which sheet for which task:
  sky    - label AND features are weather only, so the Amherst clock defect does not
           matter: use the raw sheet (all rows, nothing dropped).
  regime - label comes from Output Power, so the power must line up with the
           weather: use the aligned Amherst sheet.

Every run is logged to results/runs.jsonl; results/results.csv is rebuilt.
Seed-0 confusion matrices go to figures/p1/, seed-0 predictions to results/predictions/.
"""
import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.labels import prepare_classification
from src.metrics import classification_metrics, log_run, save_confusion_matrix, summarize
from src.splits import SEEDS, set_seed, sheet_from_arg

PROBLEM = "P1"
FIG_DIR = Path("figures/p1")
PRED_DIR = Path("results/predictions")

# task -> feature sets. sky_no_cloud is the ablation: how much does Cloud Type give away?
TASK_FEATURES = {"sky": ["sky", "sky_no_cloud"], "regime": ["regression"]}


# ── Methods ─────────────────────────────────────────────────────────────
# class_weight="balanced" weights each class by 1 / its frequency, so the rare
# classes (overcast is 5-11% of rows) count as much as the common one during
# training. That matches the metric: balanced accuracy = mean of per-class recall.
def majority(seed):
    """Floor: always predicts the most common training class -> balanced acc 1/3."""
    return DummyClassifier(strategy="most_frequent"), {}


def logreg(seed):
    """Multinomial logistic regression (Geron ch. 4, Softmax Regression): one linear
    score per class, turned into probabilities. The linear baseline."""
    params = {"max_iter": 3000, "class_weight": "balanced", "C": 1.0}
    return LogisticRegression(random_state=seed, **params), params


def random_forest(seed):
    params = {"n_estimators": 300, "min_samples_leaf": 2, "class_weight": "balanced",
              "n_jobs": -1}
    return RandomForestClassifier(random_state=seed, **params), params


def lightgbm(seed):
    from lightgbm import LGBMClassifier
    params = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31,
              "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
              "class_weight": "balanced", "n_jobs": -1, "verbose": -1}
    return LGBMClassifier(random_state=seed, **params), params


METHODS = {"majority": majority, "logreg": logreg,
           "random_forest": random_forest, "lightgbm": lightgbm}


# ── Runner ──────────────────────────────────────────────────────────────
def run_one(slug, task, fs, methods):
    d = prepare_classification(slug, task, fs)
    labels, short = d["labels"], slug.replace("_5hr_daily", "")
    for name in methods:
        bal, recalls = [], []
        for seed in SEEDS:
            set_seed(seed)
            model, params = METHODS[name](seed)
            t0 = time.perf_counter()
            model.fit(d["X_train_full"], d["y_train_full"])
            pred = model.predict(d["X_test"])
            secs = round(time.perf_counter() - t0, 2)
            m = classification_metrics(d["y_test"], pred, labels)
            log_run(PROBLEM, task, name, seed, m, feature_set=fs, train_on=slug,
                    test_on=slug, n_train=len(d["y_train_full"]), n_test=len(d["y_test"]),
                    fit_seconds=secs, params=params)
            bal.append(m["balanced_acc"])
            recalls.append([m[f"recall_{lab}"] for lab in labels])
            if seed == SEEDS[0]:
                FIG_DIR.mkdir(parents=True, exist_ok=True)
                PRED_DIR.mkdir(parents=True, exist_ok=True)
                tag = f"{task}_{name}_{fs}_{slug}"
                save_confusion_matrix(
                    d["y_test"], pred, labels,
                    f"{short}  {task}  {name}  [{fs}]\nbalanced acc {m['balanced_acc']:.3f}",
                    FIG_DIR / f"{tag}.png")
                np.savez(PRED_DIR / f"P1_{tag}.npz",
                         timestamp=d["df"]["timestamp"].values[d["idx_test"]].astype("datetime64[m]"),
                         y_true=d["y_test"], y_pred=pred)
        r = np.mean(recalls, axis=0)
        print(f"{short:19s} {task:6s} {name:13s} {fs:12s} {np.mean(bal):.3f} ± "
              f"{np.std(bal, ddof=1):.3f}  " + "/".join(f"{x:.2f}" for x in r)
              + f" {secs:5.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sky-sheets", nargs="+", default=["davis:11", "amhst:18"])
    ap.add_argument("--regime-sheets", nargs="+", default=["davis:11", "amhst:18:aligned"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    args = ap.parse_args()

    jobs = []
    for task, sheets in [("sky", args.sky_sheets), ("regime", args.regime_sheets)]:
        for s in sheets:
            if s != "none":
                jobs += [(sheet_from_arg(s), task, fs) for fs in TASK_FEATURES[task]]

    print(f"{'sheet':19s} {'task':6s} {'method':13s} {'features':12s} "
          f"{'bal.acc ± std':13s}  recall per class   fit")
    print(f"{'':54s}sky: overcast/partly/clear  regime: low/medium/high")
    for slug, task, fs in jobs:
        run_one(slug, task, fs, args.methods)
    print("\n=== results/results.csv ===")
    summarize()
