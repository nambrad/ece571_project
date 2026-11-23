"""Problem 4: semi-supervised learning. Most power labels are hidden; can the unlabeled
rows still help?

Run from the project root:
    python -u -m experiments.p4_semi_supervised
    python -u -m experiments.p4_semi_supervised --fractions 0.1 0.3 0.5   # spec values only

Design
  - Base task: P2 power regression, Davis 6-yr, feature set "regression" (NO lags: lags
    are past power readings, i.e. labels, so they would be missing too when sensors fail).
  - For each seed, a random p% of the training-period rows keep their label (the same p%
    of the training and the validation split); the rest are unlabeled. Every model is
    scored on the FULL test period. p = 2, 5, 10, 30, 50, 100% (spec: 10/30/50).
  - Two pairs, each SSL method against a supervised-only twin trained on the same labels:
      classical  rf            random forest on the labeled rows only
                 rf_self_train self-training (pseudo-labelling): the forest predicts the
                               unlabeled rows; the 1/3 it is most confident about (lowest
                               spread across its trees) get pseudo-labels; retrain; repeat
                               once more (2/3 of the unlabeled rows used in total)
      deep       mlp           64 -> 32 ReLU network, labeled rows only
                 mlp_pretrain  same network, but its two hidden layers are first trained
                               as the encoder of an autoencoder on ALL training-period
                               inputs (labels not needed), then fine-tuned on the labeled
                               rows (Geron ch. 11, "Unsupervised Pretraining")
    plus lightgbm (supervised only) as a reference curve.
  - Networks use the two-phase recipe in src/nn.py; early stopping uses only the
    LABELED validation rows. The autoencoder is pretrained once per seed. The regressor
    has L2 weight decay (1e-3) and its outputs are limited to 0-110% of capacity: with
    few labels and no decay it was unstable (see _regressor).
  - gain = nRMSE(supervised twin) - nRMSE(SSL); positive = the unlabeled data helped.
    Curve summary (spec "AUC"): mean nRMSE over p = 10-50% by the trapezoid rule
    (lower = better, since nRMSE is an error).

Outputs: figures/p4/, results/p4_<sheet>_summary.csv, rows in results/runs.jsonl
(setup "power_010pct" etc.).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.ensemble import RandomForestRegressor

from src.metrics import log_run, regression_metrics, summarize
from src.splits import SEEDS, prepare_same_city, set_seed, sheet_from_arg

PROBLEM, FEATURES = "P4", "regression"
FIG = Path("figures/p4")
FRACTIONS = [0.02, 0.05, 0.10, 0.30, 0.50, 1.00]
RF_PARAMS = {"n_estimators": 200, "min_samples_leaf": 2, "n_jobs": -1}
PAIRS = [("rf", "rf_self_train"), ("mlp", "mlp_pretrain")]
ORDER = ["rf", "rf_self_train", "mlp", "mlp_pretrain", "lightgbm"]


def label_mask(n, frac, rng):
    """Boolean mask: which of n rows keep their label (at least 20)."""
    k = max(20, int(round(frac * n)))
    keep = np.zeros(n, bool)
    keep[rng.choice(n, min(k, n), replace=False)] = True
    return keep


# ── Classical ───────────────────────────────────────────────────────────
def rf(L, U, d, seed):
    m = RandomForestRegressor(random_state=seed, **RF_PARAMS).fit(*L)
    return m.predict(d["X_test"]), {}


def rf_self_train(L, U, d, seed, rounds=2, share=1 / 3):
    X, y = L
    if len(U) == 0:                      # 100% labeled: nothing to pseudo-label
        return rf(L, U, d, seed)
    remaining = np.arange(len(U))
    step = int(len(U) * share)
    added_X, added_y = [], []
    for _ in range(rounds):
        m = RandomForestRegressor(random_state=seed, **RF_PARAMS).fit(
            np.vstack([X] + added_X), np.concatenate([y] + added_y))
        per_tree = np.stack([t.predict(U[remaining]) for t in m.estimators_])
        confident = np.argsort(per_tree.std(axis=0))[:step]   # trees agree most
        added_X.append(U[remaining[confident]])
        added_y.append(per_tree.mean(axis=0)[confident])
        remaining = np.delete(remaining, confident)
    m = RandomForestRegressor(random_state=seed, **RF_PARAMS).fit(
        np.vstack([X] + added_X), np.concatenate([y] + added_y))
    return m.predict(d["X_test"]), {"pseudo_labelled": int(sum(len(a) for a in added_y))}


def lightgbm(L, U, d, seed):
    from lightgbm import LGBMRegressor
    m = LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8,
                      subsample_freq=1, colsample_bytree=0.8, n_jobs=-1, verbose=-1,
                      random_state=seed, min_child_samples=min(20, max(2, len(L[1]) // 20)))
    return m.fit(*L).predict(d["X_test"]), {}


# ── Deep ────────────────────────────────────────────────────────────────
def _regressor(n, encoder_weights=None, l2=1e-3):
    """64 -> 32 ReLU regressor with L2 weight decay (Geron ch. 11). Without it the network
    was unstable with few labels: at 2% (385 rows) it predicted up to 16x capacity and
    scored nRMSE 0.51; with L2 = 1e-3 (a standard default, not tuned) 0.08."""
    import keras
    reg = keras.regularizers.l2(l2)
    x = keras.Input((n,))
    h1 = keras.layers.Dense(64, activation="relu", kernel_initializer="he_normal",
                            kernel_regularizer=reg)
    h2 = keras.layers.Dense(32, activation="relu", kernel_initializer="he_normal",
                            kernel_regularizer=reg)
    out = keras.layers.Dense(1, kernel_regularizer=reg)(h2(h1(x)))
    model = keras.Model(x, out)
    if encoder_weights is not None:      # start from the pretrained encoder
        h1.set_weights(encoder_weights[0])
        h2.set_weights(encoder_weights[1])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model


def pretrain_encoder(d, seed):
    """Autoencoder n -> 64 -> 32 -> 64 -> n on every training-period input (no labels).
    Returns the weights of its two encoder layers."""
    import keras
    from src.nn import train_two_phase
    n = d["X_train"].shape[1]

    def build():
        x = keras.Input((n,))
        h = keras.layers.Dense(64, activation="relu", kernel_initializer="he_normal", name="e1")(x)
        h = keras.layers.Dense(32, activation="relu", kernel_initializer="he_normal", name="e2")(h)
        h = keras.layers.Dense(64, activation="relu", kernel_initializer="he_normal")(h)
        m = keras.Model(x, keras.layers.Dense(n)(h))
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
        return m

    ae, info = train_two_phase(build, d["X_train"], d["X_train"], d["X_val"], d["X_val"],
                               d["X_train_full"], d["X_train_full"], seed,
                               max_epochs=100, patience=10)
    return [ae.get_layer("e1").get_weights(), ae.get_layer("e2").get_weights()], info["best_epoch"]


def _mlp(L, Lv, d, seed, encoder_weights=None):
    from src.nn import train_two_phase
    (X, y), (Xv, yv) = L, Lv
    n_lab = len(y) + len(yv)
    batch = int(np.clip(n_lab // 10, 32, 512))       # small label sets: smaller batches
    model, info = train_two_phase(
        lambda: _regressor(X.shape[1], encoder_weights), X, y, Xv, yv,
        np.vstack([X, Xv]), np.concatenate([y, yv]), seed,
        max_epochs=300, batch_size=batch, patience=20)
    # Physical range: an array cannot produce negative power or far above its capacity.
    # Trees never leave this range; it only guards the network.
    pred = np.clip(model.predict(d["X_test"], verbose=0).ravel(), 0.0, 1.1)
    return pred, {"best_epoch": info["best_epoch"], "batch_size": batch, "l2": 1e-3}


# ── Runner ──────────────────────────────────────────────────────────────
def main(slug, fractions):
    FIG.mkdir(parents=True, exist_ok=True)
    d = prepare_same_city(slug, FEATURES)
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    short = slug.replace("_5hr_daily", "")
    print(f"{short}: {len(ytr) + len(yva)} training-period rows; test {len(d['y_test'])} rows; "
          f"nRMSE on the full test set (mean of {len(SEEDS)} seeds)\n")
    print(f"{'labels':>7s} {'n lab':>6s}  " + "  ".join(f"{m:>13s}" for m in ORDER), flush=True)

    rows = []
    encoders = {}
    for frac in fractions:
        res = {m: [] for m in ORDER}
        t0 = time.perf_counter()
        for seed in SEEDS:
            set_seed(seed)
            rng = np.random.default_rng(1000 + seed)
            ktr, kva = label_mask(len(ytr), frac, rng), label_mask(len(yva), frac, rng)
            # labeled rows of the whole training period (train + val) for classical models
            L = (np.vstack([Xtr[ktr], Xva[kva]]), np.concatenate([ytr[ktr], yva[kva]]))
            U = np.vstack([Xtr[~ktr], Xva[~kva]])
            if seed not in encoders:
                encoders[seed] = pretrain_encoder(d, seed)
            runs = {
                "rf": lambda: rf(L, U, d, seed),
                "rf_self_train": lambda: rf_self_train(L, U, d, seed),
                "lightgbm": lambda: lightgbm(L, U, d, seed),
                "mlp": lambda: _mlp((Xtr[ktr], ytr[ktr]), (Xva[kva], yva[kva]), d, seed),
                "mlp_pretrain": lambda: _mlp((Xtr[ktr], ytr[ktr]), (Xva[kva], yva[kva]), d,
                                             seed, encoders[seed][0]),
            }
            for name in ORDER:
                set_seed(seed)
                pred, params = runs[name]()
                m = regression_metrics(d["y_test"], pred, d["capacity"])
                log_run(PROBLEM, f"power_{round(frac * 100):03d}pct", name, seed, m,
                        feature_set=FEATURES, train_on=slug, test_on=slug, n_train=len(L[1]),
                        n_test=len(pred), params={"label_fraction": frac, **params})
                res[name].append(m["nrmse"])
                rows.append({"fraction": frac, "method": name, "seed": seed,
                             "n_labeled": len(L[1]), "nrmse": m["nrmse"]})
        mins = (time.perf_counter() - t0) / 60
        print(f"{frac:7.0%} {len(L[1]):6d}  " + "  ".join(
            f"{np.mean(res[m]):6.4f}±{np.std(res[m], ddof=1):.4f}" for m in ORDER)
            + f"  ({mins:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    summary = df.groupby(["fraction", "method"])["nrmse"].agg(["mean", "std"]).reset_index()
    report(summary, df, slug, fractions)


def report(summary, df, slug, fractions):
    wide = summary.pivot(index="fraction", columns="method", values="mean")
    gains = pd.DataFrame({f"{ssl} vs {sup}": wide[sup] - wide[ssl] for sup, ssl in PAIRS})
    print("\nGain from unlabeled data = nRMSE(supervised) - nRMSE(SSL); positive = helped")
    print(f"{'labels':>7s}  " + "  ".join(f"{c:>24s}" for c in gains.columns))
    for f, r in gains.iterrows():
        print(f"{f:7.0%}  " + "  ".join(f"{v:+24.4f}" for v in r))

    # spec "AUC": mean nRMSE over the 10-50% range (trapezoid rule; lower = better)
    band = [f for f in fractions if 0.10 <= f <= 0.50]
    auc = {}
    if len(band) >= 2:
        for m in ORDER:
            y = wide.loc[band, m].values
            auc[m] = np.trapezoid(y, band) / (band[-1] - band[0])
        print("\nCurve summary: mean nRMSE over 10-50% labels (lower = better)")
        print("  " + "  ".join(f"{m} {v:.4f}" for m, v in auc.items()))

    out = summary.merge(pd.DataFrame(df.groupby(["fraction", "method"])["n_labeled"].first()).reset_index())
    out.to_csv(f"results/p4_{slug}_summary.csv", index=False)

    styles = {"rf": ("tab:green", "--", "o"), "rf_self_train": ("tab:green", "-", "o"),
              "mlp": ("tab:blue", "--", "^"), "mlp_pretrain": ("tab:blue", "-", "^"),
              "lightgbm": ("grey", ":", "s")}
    fig = Figure(figsize=(12, 4.5))
    a, b = fig.subplots(1, 2)
    for m in ORDER:
        s = summary[summary.method == m]
        c, ls, mk = styles[m]
        a.errorbar(s["fraction"] * 100, s["mean"], yerr=s["std"], color=c, ls=ls, marker=mk,
                   capsize=3, label=m)
    a.set(xscale="log", xlabel="% of training labels used", ylabel="test nRMSE (lower = better)",
          title=f"{slug}: label-efficiency curve")
    a.set_xticks([f * 100 for f in fractions])
    a.set_xticklabels([f"{f:.0%}" for f in fractions])
    a.axvspan(10, 50, color="grey", alpha=0.08, label="spec range 10-50%")
    a.legend(fontsize=8)
    for (sup, ssl), c in zip(PAIRS, ["tab:green", "tab:blue"]):
        b.plot(np.array(gains.index) * 100, gains[f"{ssl} vs {sup}"], marker="o", color=c,
               label=f"{ssl} vs {sup}")
    b.axhline(0, color="black", lw=0.8)
    b.set(xscale="log", xlabel="% of training labels used",
          ylabel="gain = nRMSE(sup) - nRMSE(SSL)", title="value of the unlabeled data (> 0 = helped)")
    b.set_xticks([f * 100 for f in fractions])
    b.set_xticklabels([f"{f:.0%}" for f in fractions])
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"label_efficiency_{slug}.png", dpi=150)
    summarize(verbose=False)
    print(f"\nSaved figures/p4/label_efficiency_{slug}.png and results/p4_{slug}_summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="davis:11")
    ap.add_argument("--fractions", nargs="+", type=float, default=FRACTIONS)
    a = ap.parse_args()
    main(sheet_from_arg(a.sheet), sorted(a.fractions))
