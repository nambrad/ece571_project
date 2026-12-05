"""Problem 2, forecasting variant: from the last K = 12 steps, predict the next step.

Run from the project root:
    python -u -m experiments.p2_forecast                          # Davis + Amherst aligned
    python -u -m experiments.p2_forecast --methods persistence lstm --sheets davis:11

Unlike the same-city "nowcasting" runs, the model never sees measured weather at the
step it predicts (see src/sequences.py). The honest baseline is persistence.

Methods
  persistence  power at the last step (no training)
  ridge        linear model on the flattened window (classical)
  lightgbm     gradient-boosted trees on the flattened window (classical)
  lstm         deep (Geron ch. 15): LSTM(32) reads the window of 7 key inputs per step
               (src/sequences.RNN_STEP); its summary is joined with the 8 future-known
               features at the target step -> Dense(32, ReLU) -> 1
  gru          same with a GRU layer instead of the LSTM (added Dec 5: the GRU was the best
               model in Sauter et al. 2023, the paper this dataset comes from). It reuses
               the LSTM's validation-chosen design; it was not tuned separately.
Networks use the two-phase recipe in src/nn.py (early stopping on val, retrain on
train + val), patience 15, at most 200 epochs.

Architecture choice was made on the VALIDATION split (Davis, seed 0), never test:
  all 39 inputs per step, LSTM(64)         best val nRMSE 0.0774 (over-fit by epoch 14)
  all 39, LSTM(32) + 20% dropout           0.0988
  compact 7 per step + future joined after 0.0655   <- used
  compact + 20% dropout                    0.0685
"""
import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from src.metrics import log_run, regression_metrics, summarize
from src.sequences import flat, prepare_forecast, rnn_inputs
from src.splits import SEEDS, set_seed, sheet_from_arg

PROBLEM, SETUP, K = "P2", "forecast", 12
PRED_DIR = Path("results/predictions")


def persistence(d, seed):
    return d["p_test"], {}


def ridge(d, seed):
    params = {"alpha": 1.0}
    m = Ridge(**params).fit(flat(d, "train_full"), d["y_train_full"])
    return m.predict(flat(d, "test")), params


def lightgbm(d, seed):
    from lightgbm import LGBMRegressor
    params = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31,
              "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
              "n_jobs": -1, "verbose": -1}
    m = LGBMRegressor(random_state=seed, **params).fit(flat(d, "train_full"), d["y_train_full"])
    return m.predict(flat(d, "test")), params


def _rnn(d, seed, cell):
    import keras
    from src.nn import save_learning_curve, train_two_phase
    win, fut = (x.shape[1:] for x in rnn_inputs(d, "train"))
    arch = {"cell": cell, "units": 32, "dense": 32, "lr": 1e-3, "step_inputs": int(win[1])}

    def build():
        layer = keras.layers.LSTM if cell == "lstm" else keras.layers.GRU
        w_in, f_in = keras.Input(win), keras.Input(fut)
        h = keras.layers.Concatenate()([layer(32)(w_in), f_in])
        h = keras.layers.Dense(32, activation="relu")(h)
        model = keras.Model([w_in, f_in], keras.layers.Dense(1)(h))
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
        return model

    model, info = train_two_phase(build, rnn_inputs(d, "train"), d["y_train"],
                                  rnn_inputs(d, "val"), d["y_val"],
                                  rnn_inputs(d, "train_full"), d["y_train_full"],
                                  seed, max_epochs=200, patience=15)
    if seed == SEEDS[0]:
        save_learning_curve(info["history"], info["best_epoch"],
                            f"{d['slug']}  {cell.upper()} forecast  K={K}  seed {seed}",
                            Path("figures") / f"p2_{d['slug']}_{cell}_forecast_learning_curve.png")
    params = {**arch, **{k: v for k, v in info.items() if k != "history"}}
    return model.predict(rnn_inputs(d, "test"), verbose=0).ravel(), params


def lstm(d, seed):
    return _rnn(d, seed, "lstm")


def gru(d, seed):
    return _rnn(d, seed, "gru")


METHODS = {"persistence": persistence, "ridge": ridge, "lightgbm": lightgbm,
           "lstm": lstm, "gru": gru}
DEFAULT = ["persistence", "ridge", "lightgbm", "lstm", "gru"]


def run(sheets, methods):
    print(f"{'sheet':20s} {'method':12s} {'nRMSE mean ± std':17s} {'skill':>6s} {'fit':>7s}")
    print(f"{'':39s}skill = 1 - nRMSE / persistence nRMSE")
    for slug in sheets:
        d = prepare_forecast(slug, K)
        base = regression_metrics(d["y_test"], d["p_test"], d["capacity"])["nrmse"]
        short = slug.replace("_5hr_daily", "")
        for name in methods:
            scores = []
            for seed in SEEDS:
                set_seed(seed)
                t0 = time.perf_counter()
                pred, params = METHODS[name](d, seed)
                secs = round(time.perf_counter() - t0, 1)
                m = regression_metrics(d["y_test"], pred, d["capacity"])
                log_run(PROBLEM, SETUP, name, seed, m, feature_set=f"window{K}",
                        train_on=slug, test_on=slug, n_train=len(d["y_train_full"]),
                        n_test=len(d["y_test"]), fit_seconds=secs, params=params)
                scores.append(m["nrmse"])
                if seed == SEEDS[0]:
                    PRED_DIR.mkdir(parents=True, exist_ok=True)
                    np.savez(PRED_DIR / f"P2_forecast_{name}_window{K}_{slug}.npz",
                             timestamp=d["df"]["timestamp"].values[d["idx_test"]].astype("datetime64[m]"),
                             y_true=d["y_test"], y_pred=pred, capacity=d["capacity"])
            mean = np.mean(scores)
            print(f"{short:20s} {name:12s} {mean:.4f} ± {np.std(scores, ddof=1):.4f}  "
                  f"{1 - mean / base:6.1%} {secs:6.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", nargs="+", default=["davis:11", "amhst:18:aligned"])
    ap.add_argument("--methods", nargs="+", default=DEFAULT, choices=list(METHODS))
    args = ap.parse_args()
    run([sheet_from_arg(s) for s in args.sheets], args.methods)
    print()
    summarize(verbose=False)
    print("Results logged (setup 'forecast'); results/results.csv rebuilt.")
