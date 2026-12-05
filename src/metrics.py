"""Metrics, confusion-matrix figures, and the results logger shared by every problem.

Usage from other scripts (run from the project root):
    from src.metrics import regression_metrics, classification_metrics, \
        save_confusion_matrix, log_run, summarize

    m = regression_metrics(d["y_test"], pred, d["capacity"])
    log_run(problem="P2", setup="same_city", method="random_forest", seed=0,
            metrics=m, feature_set="regression", train_on=slug, test_on=slug,
            n_train=len(d["y_train_full"]), n_test=len(d["y_test"]))
    summarize()   # rebuilds results/results.csv (mean ± std over seeds)

Self-test:  python -m src.metrics
"""
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure  # object-oriented: no pop-up windows, no backend issues
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             r2_score, recall_score)

RESULTS_DIR = Path("results")
RUNS_PATH = RESULTS_DIR / "runs.jsonl"       # raw log: one line per run, append-only
SUMMARY_PATH = RESULTS_DIR / "results.csv"   # derived: mean ± std over seeds
# One experiment = one unique combination of these; seeds are repeats of it
KEY_COLS = ["problem", "setup", "method", "feature_set", "train_on", "test_on"]


# ── Metrics ─────────────────────────────────────────────────────────────
def regression_metrics(y_true, y_pred, capacity: float) -> dict:
    """y_true and y_pred are NORMALIZED (fraction of capacity, as returned by src.splits).

    nrmse = RMSE / capacity, which is just RMSE on the normalized scale.
    rmse_kw / mae_kw convert back to physical units for that city.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse_n = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae_n = float(mean_absolute_error(y_true, y_pred))
    return {
        "rmse_kw": rmse_n * capacity,
        "mae_kw": mae_n * capacity,
        "nrmse": rmse_n,
        "nmae": mae_n,
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(y_true, y_pred, labels) -> dict:
    """Balanced accuracy is the headline (classes are imbalanced); per-class recall
    shows WHICH class is hard. Raw accuracy is kept only for comparison."""
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        **{f"recall_{lab}": float(r) for lab, r in zip(labels, recalls)},
    }


def save_confusion_matrix(y_true, y_pred, labels, title: str, path) -> None:
    """Row-normalized confusion matrix (each row sums to 1 = per-class recall on the
    diagonal), with raw counts in brackets."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig = Figure(figsize=(5, 4.5))
    ax = fig.subplots()
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label="fraction of true class")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


# ── Logging ─────────────────────────────────────────────────────────────
def _git_commit() -> str:
    """Short hash of the code that produced a result; '-dirty' if code had uncommitted edits."""
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, check=True).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--", ".", ":(exclude)results",
             ":(exclude)figures", ":(exclude)notes", ":(exclude)notes.md",
             ":(exclude)README.md", ":(exclude)data",
             ":(exclude)report"],
            capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if changed else "")
    except Exception:
        return "unknown"


def log_run(problem, setup, method, seed, metrics: dict, feature_set="", train_on="",
            test_on="", n_train=None, n_test=None, fit_seconds=None, params=None,
            notes="", path=RUNS_PATH) -> dict:
    """Append one run (one method, one setup, one seed) to the raw log."""
    record = {
        "logged_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "problem": problem, "setup": setup, "method": method,
        "feature_set": feature_set, "train_on": train_on, "test_on": test_on,
        "seed": seed, "n_train": n_train, "n_test": n_test,
        "fit_seconds": fit_seconds,
        "params": json.dumps(params or {}, default=str),
        "notes": notes,
        **{f"m_{k}": v for k, v in metrics.items()},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return record


def summarize(path=RUNS_PATH, out=SUMMARY_PATH, verbose=True) -> pd.DataFrame:
    """Collapse seeds: mean, std, and n_seeds per experiment. If an experiment/seed was
    run more than once, only the LATEST run counts, so re-running after a fix is safe."""
    runs = pd.read_json(path, lines=True)
    for c in KEY_COLS:
        runs[c] = runs[c].fillna("").astype(str)
    runs = (runs.sort_values("logged_at")
                .drop_duplicates(KEY_COLS + ["seed"], keep="last"))
    metric_cols = [c for c in runs.columns if c.startswith("m_")]

    g = runs.groupby(KEY_COLS)
    mean = g[metric_cols].mean().add_suffix("_mean")
    std = g[metric_cols].std().add_suffix("_std")          # sample std over seeds
    summary = pd.concat([g.size().rename("n_seeds"), mean, std], axis=1)
    summary = summary.dropna(axis=1, how="all")             # drop metrics a problem never uses
    ordered = ["n_seeds"] + [c for m in metric_cols
                             for c in (f"{m}_mean", f"{m}_std") if c in summary]
    summary = summary[ordered].reset_index()
    summary.columns = [c.replace("m_", "", 1) if c.startswith("m_") else c
                       for c in summary.columns]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)

    if verbose:
        _print_summary(summary)
    return summary


def _print_summary(summary):
    """Narrow printout grouped by problem and setup. The CSV has every column."""
    def short(slug):
        return str(slug).replace("_5hr_daily", "")

    for (problem, setup), grp in summary.groupby(["problem", "setup"]):
        reg = "nrmse_mean" in grp and grp["nrmse_mean"].notna().any()
        metrics = (["nrmse", "mae_kw"] if reg else ["balanced_acc", "macro_f1"])
        best_first = grp.sort_values(f"{metrics[0]}_mean", ascending=reg)
        print(f"\n[{problem} / {setup}]  best first; all columns in results/results.csv")
        print(f"{'method':16s} {'features':15s} {'data':19s} n  "
              + "  ".join(f"{m:>16s}" for m in metrics))
        for _, r in best_first.iterrows():
            data = short(r["train_on"]) if r["train_on"] == r["test_on"] \
                else f"{short(r['train_on'])[:8]}>{short(r['test_on'])[:10]}"
            vals = "  ".join(
                f"{r[f'{m}_mean']:7.4f} ± {0 if pd.isna(r[f'{m}_std']) else r[f'{m}_std']:.4f}"
                for m in metrics)
            print(f"{r['method'][:16]:16s} {r['feature_set'][:15]:15s} {data[:19]:19s} "
                  f"{int(r['n_seeds'])}  {vals}")


# ── Self-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Metric math on hand-checkable numbers
    m = regression_metrics([0, 0.5, 1.0], [0, 0.5, 0.5], capacity=100)
    assert np.isclose(m["nrmse"], np.sqrt(0.25 / 3)) and np.isclose(m["rmse_kw"], 100 * np.sqrt(0.25 / 3))
    assert np.isclose(m["mae_kw"], 100 * 0.5 / 3)
    c = classification_metrics(["a", "a", "b", "c"], ["a", "b", "b", "c"], labels=["a", "b", "c"])
    assert np.isclose(c["balanced_acc"], (0.5 + 1 + 1) / 3) and np.isclose(c["recall_a"], 0.5)
    save_confusion_matrix(["a", "a", "b", "c"], ["a", "b", "b", "c"], ["a", "b", "c"],
                          "self-test", "figures/_selftest_confusion.png")
    print("Metric math checks passed.\n")

    # 2. End-to-end on real data: two trivial baselines, logged to a SEPARATE self-test file
    from src.splits import SEEDS, find_slug, prepare_same_city
    test_runs = RESULTS_DIR / "selftest_runs.jsonl"
    test_runs.unlink(missing_ok=True)
    slug = find_slug("davis", 11)
    d = prepare_same_city(slug, "regression_lags")
    df, idx, cap = d["df"], d["idx_test"], d["capacity"]
    baselines = {
        "train_mean": np.full(len(idx), d["y_train_full"].mean()),
        "persistence_lag1": df["power_lag1"].values[idx] / cap,     # value 30 min ago (or yesterday 15:00)
        "persistence_lag11": df["power_lag11"].values[idx] / cap,   # same slot yesterday
    }
    for name, pred in baselines.items():
        for seed in SEEDS:   # deterministic, so std will be 0: that's expected
            log_run("selftest", "same_city", name, seed, regression_metrics(d["y_test"], pred, cap),
                    feature_set="regression_lags", train_on=slug, test_on=slug,
                    n_train=len(d["y_train_full"]), n_test=len(idx), path=test_runs)
    print("Self-test summary (Davis 6-yr test set):")
    summarize(path=test_runs, out=RESULTS_DIR / "selftest_results.csv")
    print("\nAll checks passed.")
