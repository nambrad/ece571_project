"""Chronological splits, saved split indices, train-only scaling, and seeds.

Usage from other scripts (run from the project root):
    from src.splits import SEEDS, set_seed, find_slug, prepare_same_city, prepare_cross_city
    d = prepare_same_city(find_slug("davis", 11), "regression")
    model.fit(d["X_train_full"], d["y_train_full"])
    pred = model.predict(d["X_test"])                 # normalized power (fraction of capacity)
    pred_kw = pred * d["capacity"]                    # back to kW

Self-test:  python -m src.splits
"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.features import (FEATURE_SETS, LAGS, SLOTS_PER_DAY, TARGET,
                          available_sheets, build_features, load_sheet)

SPLIT_DIR = Path("data/splits")   # committed to git: these ARE your reproducible splits
SEEDS = [0, 1, 2]
TRAIN_FRAC = 0.8                  # first 80% of days = training period, last 20% = test
VAL_FRAC = 0.1                    # last 10% of all days, carved from the END of training


# ── Seeds ───────────────────────────────────────────────────────────────
def set_seed(seed: int) -> None:
    """Seed Python and NumPy. Keras is seeded too, but only if a neural-network method
    has already imported it: importing TensorFlow here would slow every scikit-learn
    experiment. Networks seed themselves through src.nn.seed_keras."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if "keras" in sys.modules:
        sys.modules["keras"].utils.set_random_seed(seed)


# ── Sheet lookup ────────────────────────────────────────────────────────
def find_slug(city: str, start_year: int, aligned: bool = False) -> str:
    """find_slug('davis', 11) -> 'davis_5hr_daily_11_16'. Amherst is 'amhst'.
    aligned=True picks the timestamp-corrected copy (Amherst only)."""
    key = f"_{start_year:02d}_"
    matches = [s for s in available_sheets()
               if s.startswith(city.lower()) and key in s and s.endswith("_aligned") == aligned]
    if len(matches) != 1:
        raise ValueError(f"Expected one sheet for {city!r} {start_year} "
                         f"(aligned={aligned}), found {matches}")
    return matches[0]


def sheet_from_arg(arg: str) -> str:
    """Command-line form: 'davis:11', 'amhst:18', or 'amhst:18:aligned'."""
    parts = arg.split(":")
    if len(parts) not in (2, 3) or (len(parts) == 3 and parts[2] != "aligned"):
        raise ValueError(f"Expected city:year or city:year:aligned, got {arg!r}")
    return find_slug(parts[0], int(parts[1]), aligned=len(parts) == 3)


# ── Chronological split, saved to disk ──────────────────────────────────
def _make_split_spec(df) -> dict:
    """Split at whole-day boundaries so every part starts at 10:00."""
    n = len(df)
    n_days = n // SLOTS_PER_DAY
    train_full_end = int(n_days * TRAIN_FRAC) * SLOTS_PER_DAY
    train_end = train_full_end - int(n_days * VAL_FRAC) * SLOTS_PER_DAY
    ranges = {
        "train": [0, train_end],
        "val": [train_end, train_full_end],
        "train_full": [0, train_full_end],      # train + val, for the final fit
        "test": [train_full_end, n],
    }
    ts = df["timestamp"]
    return {
        "n_rows": n,
        "train_frac": TRAIN_FRAC,
        "val_frac": VAL_FRAC,
        "ranges": ranges,
        "dates": {k: [str(ts.iloc[a]), str(ts.iloc[b - 1])] for k, (a, b) in ranges.items()},
    }


def get_split(slug: str, df) -> dict:
    """Load the saved split for this sheet, or create and save it the first time.

    Returns {"train", "val", "train_full", "test"} -> arrays of row positions in `df`.
    Every method and every seed uses these same indices.
    """
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    path = SPLIT_DIR / f"{slug}.json"
    if path.exists():
        spec = json.loads(path.read_text())
        if spec["n_rows"] != len(df) or spec["train_frac"] != TRAIN_FRAC or spec["val_frac"] != VAL_FRAC:
            raise ValueError(f"{path} no longer matches the data or settings. "
                             "Delete it deliberately if you really mean to re-split.")
    else:
        spec = _make_split_spec(df)
        path.write_text(json.dumps(spec, indent=2))
    return {k: np.arange(a, b) for k, (a, b) in spec["ranges"].items()}


# ── Scaling helpers ─────────────────────────────────────────────────────
def _raw_features(df, idx, cols, capacity):
    """Feature matrix with power lags divided by capacity (same units as the target)."""
    X = df.iloc[idx][cols].astype(float)
    lag_cols = [c for c in cols if c in LAGS]
    if lag_cols:
        X[lag_cols] = X[lag_cols] / capacity
    return X.values


def _valid(df, idx):
    """Keep only rows with a real target (all rows, except where the Amherst
    timestamp fix left a row without one)."""
    return idx[df["target_valid"].values[idx]]


def _xy(df, idx, cols, x_scaler, capacity, drop_interpolated=False):
    idx = _valid(df, idx)  # never train or score on a row without a target
    if drop_interpolated:  # never score a model against a made-up target value
        idx = idx[~df["power_interpolated"].values[idx]]
    X = x_scaler.transform(_raw_features(df, idx, cols, capacity))
    y = df[TARGET].values[idx] / capacity
    return X, y, idx


# ── Public: ready-to-train arrays ───────────────────────────────────────
def prepare_same_city(slug: str, feature_set: str) -> dict:
    """Train and test inside one sheet.

    - capacity = max Output Power in the TRAINING period; target and lags are
      divided by it, so y is "fraction of capacity" and nRMSE = RMSE on y.
    - StandardScaler is fit on the training period only, then applied to test.
    - Interpolated targets are removed from the test set only.
    """
    df = build_features(load_sheet(slug))
    split = get_split(slug, df)
    cols = FEATURE_SETS[feature_set]

    fit_idx = _valid(df, split["train_full"])
    capacity = float(df[TARGET].values[fit_idx].max())
    x_scaler = StandardScaler().fit(_raw_features(df, fit_idx, cols, capacity))

    out = {"slug": slug, "features": cols, "capacity": capacity,
           "x_scaler": x_scaler, "df": df, "split": split}
    for part in ["train", "val", "train_full", "test"]:
        X, y, idx = _xy(df, split[part], cols, x_scaler, capacity,
                        drop_interpolated=(part == "test"))
        out[f"X_{part}"], out[f"y_{part}"], out[f"idx_{part}"] = X, y, idx
    return out


def prepare_cross_city(source_slug: str, target_slug: str, feature_set: str) -> dict:
    """Zero-shot: everything fit on the SOURCE city, evaluated on the TARGET's test period.

    Testing on the target's own test period (not its whole sheet) means zero-shot
    and same-city results for that target are scored on identical rows.
    The target's capacity comes from its training period: a real plant's
    nameplate capacity is known metadata, and no test data is used.
    """
    out = prepare_same_city(source_slug, feature_set)
    cols = out["features"]

    tdf = build_features(load_sheet(target_slug))
    tsplit = get_split(target_slug, tdf)
    tcap = float(tdf[TARGET].values[_valid(tdf, tsplit["train_full"])].max())
    X, y, idx = _xy(tdf, tsplit["test"], cols, out["x_scaler"], tcap, drop_interpolated=True)

    out.update({"target_slug": target_slug, "target_df": tdf, "target_capacity": tcap,
                "X_target_test": X, "y_target_test": y, "idx_target_test": idx})
    return out


# ── Self-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Available sheets:", list(available_sheets()), "\n")

    print("=== Split boundaries (saved to data/splits/) ===")
    for slug in available_sheets():
        df = build_features(load_sheet(slug))
        s = get_split(slug, df)
        assert s["train"][-1] < s["val"][0] and s["val"][-1] < s["test"][0], "order broken"
        assert len(np.intersect1d(s["train_full"], s["test"])) == 0, "train/test overlap"
        assert df["Hour"].iloc[s["test"][0]] == 10, "test does not start at 10:00"
        s2 = get_split(slug, df)  # second call must load identical indices
        assert all(np.array_equal(s[k], s2[k]) for k in s)
        print(f"{slug:28s} train {len(s['train']):6d}  val {len(s['val']):5d}  "
              f"test {len(s['test']):5d}   test = {df['timestamp'].iloc[s['test'][0]].date()}"
              f" .. {df['timestamp'].iloc[s['test'][-1]].date()}")

    davis = find_slug("davis", 11)
    print(f"\n=== prepare_same_city({davis!r}, 'regression_lags') ===")
    d = prepare_same_city(davis, "regression_lags")
    print("capacity (kW):", round(d["capacity"], 1))
    for part in ["train", "val", "test"]:
        print(f"X_{part}: {d[f'X_{part}'].shape}   y range {d[f'y_{part}'].min():.3f}..{d[f'y_{part}'].max():.3f}")
    print("Train feature means ~0:", np.allclose(d["X_train_full"].mean(axis=0), 0, atol=1e-6))
    print("Test feature means (NOT exactly 0, proves scaler never saw test):",
          np.round(d["X_test"].mean(axis=0)[:4], 3))

    target = find_slug("huron", 11)
    print(f"\n=== prepare_cross_city({davis!r}, {target!r}, 'regression') ===")
    c = prepare_cross_city(davis, target, "regression")
    print("source capacity:", round(c["capacity"], 1), " target capacity:", round(c["target_capacity"], 1))
    print("X_target_test:", c["X_target_test"].shape)
    print("\nAll checks passed.")
