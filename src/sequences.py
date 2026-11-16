"""Sliding windows for the P2 forecasting variant: from the last K steps, predict the next.

A TRUE forecast: to predict power at step t+1, the model sees only what is known at
time t:
  - past window, steps t-K+1 .. t: every "regression" feature (weather incl. measured
    GHI, cloud type, time encodings) PLUS Output Power at each step;
  - "future-known" features AT t+1: time of day, day of year, and the clear-sky values
    and sun angle. These are astronomy, computable in advance for any time, so using
    them is not leakage. Measured weather at t+1 is NOT used.

With 11 slots per day, a 12-step window always reaches back into the previous day
(across the overnight gap, as the lags do). The time-of-day features tell the model
where the gap falls.

Same splits, scaler and capacity as same-city P2 (src/splits.py): a window may use
rows from an earlier split as INPUT history (that is just the past), but each sample
belongs to the split of its TARGET row. Targets without a real value (aligned Amherst)
are never trained or scored on; interpolated targets are not scored.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.features import TARGET
from src.splits import _raw_features, prepare_same_city

PAST_SET = "regression"
FUTURE_KNOWN = ["tod_sin", "tod_cos", "doy_sin", "doy_cos",
                "Clearsky GHI", "Clearsky DNI", "Clearsky DHI", "Solar Zenith Angle"]
# Per-step inputs for the recurrent networks. Chosen on the VALIDATION split (Davis,
# seed 0): all 31 per-step features over-fit within ~14 epochs (best val nRMSE
# 0.0774); this compact set reached 0.0655. Tree and linear models use everything.
RNN_STEP = ["power", "GHI", "DNI", "DHI", "clearsky_index", "Clearsky GHI", "Temperature"]


def prepare_forecast(slug: str, K: int = 12) -> dict:
    """Returns, for each part in train/val/train_full/test:
       W_<part>  (n, K, F)  past windows: scaled features + normalized power per step
       F_<part>  (n, 8)     future-known features at the target step (scaled)
       y_<part>  (n,)       target power / capacity
       p_<part>  (n,)       persistence forecast (power at the last window step)
       idx_<part>           target row positions in df
    plus capacity, K, df, feature names."""
    d = prepare_same_city(slug, PAST_SET)       # same split, scaler, capacity as P2
    df, cols, cap = d["df"], d["features"], d["capacity"]
    X_all = d["x_scaler"].transform(_raw_features(df, np.arange(len(df)), cols, cap))
    power = df[TARGET].ffill().values / cap      # ffill: most recent real reading
    past = np.column_stack([X_all, power]).astype("float32")
    windows = sliding_window_view(past, K, axis=0).transpose(0, 2, 1)  # row i = steps i..i+K-1
    fut_cols = [cols.index(c) for c in FUTURE_KNOWN]
    valid = df["target_valid"].values
    interp = df["power_interpolated"].values

    out = {"slug": slug, "K": K, "capacity": cap, "df": df,
           "past_features": cols + ["power"], "future_features": FUTURE_KNOWN}
    for part in ["train", "val", "train_full", "test"]:
        idx = d["split"][part]
        idx = idx[(idx >= K) & valid[idx]]
        if part == "test":
            idx = idx[~interp[idx]]
        out[f"W_{part}"] = windows[idx - K]               # steps idx-K .. idx-1
        out[f"F_{part}"] = X_all[idx][:, fut_cols].astype("float32")
        out[f"y_{part}"] = df[TARGET].values[idx] / cap
        out[f"p_{part}"] = power[idx - 1]
        out[f"idx_{part}"] = idx
    return out


def flat(d, part):
    """Window + future-known features as one flat row, for scikit-learn models."""
    W = d[f"W_{part}"]
    return np.hstack([W.reshape(len(W), -1), d[f"F_{part}"]])


def rnn_inputs(d, part):
    """[compact window (n, K, 7), future-known features (n, 8)] for the two-input RNN."""
    cols = [d["past_features"].index(c) for c in RNN_STEP]
    return [d[f"W_{part}"][:, :, cols], d[f"F_{part}"]]
