"""Problem 1 labels: sky condition (from the clear-sky index) and generation regime
(Output Power terciles per city), plus ready-to-train classification arrays.

Usage from other scripts (run from the project root):
    from src.labels import prepare_classification
    d = prepare_classification(find_slug("davis", 11), task="sky", feature_set="sky")
    clf.fit(d["X_train_full"], d["y_train_full"])
    m = classification_metrics(d["y_test"], clf.predict(d["X_test"]), d["labels"])

Self-test:  python -m src.labels
"""
import numpy as np
import pandas as pd

from src.features import FEATURE_SETS, TARGET, available_sheets
from src.splits import prepare_same_city

# ── Sky condition ───────────────────────────────────────────────────────
# Spec: Overcast k < 0.4, Partly cloudy 0.4-0.85, Clear 0.85-1.0.
# k > 1 never occurs in this data (EDA), but if it did it would count as clear.
SKY_LABELS = ["overcast", "partly", "clear"]
SKY_BINS = [-np.inf, 0.4, 0.85, np.inf]

# Columns that must never be inputs for the sky task (EDA: R^2 = 1.0000 rebuild of GHI)
SKY_FORBIDDEN = {"GHI", "DHI", "DNI", "Clearsky GHI", "clearsky_index", TARGET,
                 "power_lag1", "power_lag2", "power_lag11"}

# ── Generation regime ───────────────────────────────────────────────────
REGIME_LABELS = ["low", "medium", "high"]


def sky_label(df: pd.DataFrame) -> np.ndarray:
    """Fixed physical thresholds, so nothing is fit and nothing can leak.
    right=False: a value exactly 0.4 is 'partly', exactly 0.85 is 'clear'."""
    return pd.cut(df["clearsky_index"], SKY_BINS, labels=SKY_LABELS,
                  right=False).astype(str).values


def regime_thresholds(power_train) -> tuple:
    """Tercile cut points from the TRAINING period only. Computed on test data they
    would use future information (and guarantee a perfect 1/3 split that real
    deployment would never see)."""
    q1, q2 = np.quantile(np.asarray(power_train, dtype=float), [1 / 3, 2 / 3])
    return float(q1), float(q2)


def regime_label(power, thresholds) -> np.ndarray:
    q1, q2 = thresholds
    return pd.cut(np.asarray(power, dtype=float), [-np.inf, q1, q2, np.inf],
                  labels=REGIME_LABELS).astype(str)


# ── Ready-to-train arrays ───────────────────────────────────────────────
def prepare_classification(slug: str, task: str, feature_set: str) -> dict:
    """Same splits, scaling, and row indices as Problem 2, with class labels as y.

    task = "sky"    -> labels from the clear-sky index (feature_set must be leak-free)
    task = "regime" -> labels from Output Power terciles of this city's training period
    """
    if task not in ("sky", "regime"):
        raise ValueError("task must be 'sky' or 'regime'")
    if task == "sky":
        leaks = SKY_FORBIDDEN & set(FEATURE_SETS[feature_set])
        if leaks:
            raise ValueError(f"Feature set {feature_set!r} leaks the sky label via {sorted(leaks)}")
    if task == "regime" and any(c.startswith("power_lag") for c in FEATURE_SETS[feature_set]):
        raise ValueError("Use a feature set without power lags for the regime task")

    d = prepare_same_city(slug, feature_set)
    df = d["df"]

    if task == "sky":
        labels_all = sky_label(df)
        d["labels"] = SKY_LABELS
    else:
        d["regime_thresholds_kw"] = regime_thresholds(df[TARGET].values[d["idx_train_full"]])
        labels_all = regime_label(df[TARGET].values, d["regime_thresholds_kw"])
        d["labels"] = REGIME_LABELS

    for part in ["train", "val", "train_full", "test"]:
        d[f"y_{part}"] = labels_all[d[f"idx_{part}"]]   # replaces the regression target
    d["task"] = task
    return d


# ── Self-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    pd.set_option("display.width", 200)

    # 1. Threshold edges behave as documented
    edge = sky_label(pd.DataFrame({"clearsky_index": [0.0, 0.3999, 0.4, 0.8499, 0.85, 1.0, 1.2]}))
    assert list(edge) == ["overcast", "overcast", "partly", "partly", "clear", "clear", "clear"], edge
    assert list(regime_label([1, 2, 3, 4], (1.5, 3.0))) == ["low", "medium", "medium", "high"]

    # 2. The guard refuses leaky feature sets
    for bad in ["regression", "regression_lags"]:
        try:
            prepare_classification(next(iter(available_sheets())), "sky", bad)
            raise AssertionError(f"leak guard failed for {bad}")
        except ValueError:
            pass
    print("Label edge cases and leak guard: passed.\n")

    # 3. Class shares per sheet, training period vs test period
    rows = []
    for slug in available_sheets():
        s = prepare_classification(slug, "sky", "sky")
        r = prepare_classification(slug, "regime", "regression")
        row = {"sheet": slug}
        for name, d in [("sky", s), ("regime", r)]:
            for part in ["train_full", "test"]:
                shares = pd.Series(d[f"y_{part}"]).value_counts(normalize=True)
                row[f"{name}_{part}"] = " / ".join(f"{shares.get(l, 0):.0%}" for l in d["labels"])
        q1, q2 = r["regime_thresholds_kw"]
        row["regime_cuts_kw"] = f"{q1:.1f}, {q2:.1f}"
        rows.append(row)

    print("Class shares  sky = overcast / partly / clear   regime = low / medium / high")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nA classifier that always predicts one class scores balanced accuracy = 1/3 = 0.333.")
    print("All checks passed.")
