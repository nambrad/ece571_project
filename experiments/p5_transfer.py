"""Problem 5: transfer learning. Data-rich SOURCE (Davis 6-yr) -> data-poor TARGET
(Amherst, timestamp-aligned) with only k labeled target rows.

Run from the project root:
    python -u -m experiments.p5_transfer
    python -u -m experiments.p5_transfer --ks 10 50 100        # spec values only

Setup
  - Features "regression" (no lags: lags would need extra target labels).
  - Inputs scaled with the SOURCE scaler (fixed preprocessing for every method); power
    divided by each city's own capacity (Amherst: max of its training period).
  - k labeled target rows are drawn at random from Amherst's TRAINING period (new draw
    per seed). Everything is scored on Amherst's full test period (May-Dec 2020).
  - k = 10, 50, 100 (spec) and 1000 (to show the trend).

Methods
  Baselines to beat
    zero_shot_lgbm, zero_shot_mlp   Davis model applied to Amherst unchanged (MLP inputs
                                    clipped to the Davis training range, as in P2)
    target_linear_ghi, target_ridge,
    target_mlp                      trained ONLY on the k target rows ("few-shot")
  Transfer
    transfer_recal    (classical)   keep the Davis LightGBM; learn a 2-number correction
                                    on the k rows: power = a * davis_prediction + b
    transfer_finetune (deep)        start from the Davis MLP and keep training ALL its
                                    layers on the k rows with a 10x smaller learning rate
  Reference
    target_all_lgbm                 LightGBM on ALL Amherst training rows (~9,600): the
                                    "plenty of local data" ceiling

Choosing settings WITHOUT touching Amherst: a DEVELOPMENT target (Huron)
  With k = 10 there is no target validation data, and Amherst's test period must never
  drive choices. So the network settings are chosen on a different city: the same Davis
  models are transferred to Huron with k rows drawn from Huron's TRAINING split and scored
  on Huron's VALIDATION split. For each k, the recipe with the lowest Huron error is then
  used, unchanged, on Amherst:
    fine-tuning recipes   none (keep the Davis network as is); all layers, Adam 1e-4,
                          30 or 100 steps; or only the output layer ("head", Geron
                          ch. 11 'Reusing Pretrained Layers'), Adam 1e-3, 100 or 300 steps
    few-shot MLP length   300, 1,000, 3,000, 10,000 or 30,000 gradient steps (64 -> 32, L2 1e-3)
  Network outputs are limited to 0-110% of capacity.

gain = nRMSE(baseline) - nRMSE(transfer); positive = transfer helped.
Outputs: figures/p5/, results/p5_summary.csv, rows in results/runs.jsonl.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.linear_model import LinearRegression, Ridge

from src.labels import SKY_LABELS, sky_label
from src.metrics import log_run, regression_metrics, summarize
from src.splits import (SEEDS, _xy, get_split, prepare_cross_city, set_seed,
                        sheet_from_arg)

PROBLEM, FS = "P5", "regression"
FIG = Path("figures/p5")
KS = [10, 50, 100, 1000]
BASELINES = ["target_linear_ghi", "target_ridge", "target_mlp"]
TRANSFER = ["transfer_recal", "transfer_finetune"]
ZERO = ["zero_shot_lgbm", "zero_shot_mlp"]


def lgbm(seed):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.8, n_jobs=-1, verbose=-1,
                         random_state=seed)


def fit_steps(model, X, y, steps, seed):
    """Train for exactly `steps` gradient steps (no validation data exists at k = 10).

    The k rows are reshuffled every pass and repeated as one long stream, so Keras runs a
    single "epoch" of `steps` batches. Same training as epochs=steps/(k/32) with
    shuffle=True, but with k = 10 that would be 10,000 tiny epochs, each with Keras'
    per-epoch overhead (measured: 18x slower)."""
    import tensorflow as tf
    from src.nn import seed_keras
    seed_keras(seed)
    batch = min(32, len(y))
    ds = (tf.data.Dataset.from_tensor_slices((X.astype("float32"), y.astype("float32")))
          .shuffle(len(y), seed=seed, reshuffle_each_iteration=True).repeat().batch(batch))
    model.fit(ds, epochs=1, steps_per_epoch=steps, verbose=0)
    return model


def small_mlp(n, seed):
    """Few-shot network, trained from scratch on the k target rows only."""
    import keras
    from src.nn import seed_keras
    seed_keras(seed)                     # same starting weights for a given seed
    reg = keras.regularizers.l2(1e-3)
    m = keras.Sequential([keras.Input((n,)),
                          keras.layers.Dense(64, activation="relu", kernel_initializer="he_normal",
                                             kernel_regularizer=reg),
                          keras.layers.Dense(32, activation="relu", kernel_initializer="he_normal",
                                             kernel_regularizer=reg),
                          keras.layers.Dense(1, kernel_regularizer=reg)])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m


FT_RECIPES = {"none": (False, 0.0, 0),        # = zero-shot: fine-tuning may not help
              "all_1e-4_30": (False, 1e-4, 30), "all_1e-4_100": (False, 1e-4, 100),
              "head_1e-3_100": (True, 1e-3, 100), "head_1e-3_300": (True, 1e-3, 300)}
MLP_STEPS = [300, 1000, 3000, 10000, 30000]


def finetune(net, X, y, recipe, seed):
    """Copy the Davis network and keep training it on the k target rows."""
    import keras
    head_only, lr, steps = FT_RECIPES[recipe]
    ft = keras.models.clone_model(net)
    ft.set_weights(net.get_weights())
    if steps == 0:
        return ft
    if head_only:                        # freeze everything except the output layer
        for layer in ft.layers[:-1]:
            layer.trainable = False
    ft.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return fit_steps(ft, X, y, steps, seed)


def source_models(c, seed):
    """Davis LightGBM and Davis MLP (the P2 network, two-phase training), one per seed."""
    import keras
    from src.nn import mlp as build_mlp, train_two_phase
    gb = lgbm(seed).fit(c["X_train_full"], c["y_train_full"])
    n = c["X_train"].shape[1]
    net, info = train_two_phase(lambda: build_mlp(n, hidden=(128, 64), dropout=0.1, lr=1e-3),
                                c["X_train"], c["y_train"], c["X_val"], c["y_val"],
                                c["X_train_full"], c["y_train_full"], seed)
    return gb, net, info["best_epoch"]


def select_on_dev(c, dev, nets, ks):
    """Pick, for each k, the fine-tuning recipe and few-shot MLP length with the lowest
    error on the DEVELOPMENT target's validation split (never Amherst)."""
    dc = prepare_cross_city(c["slug"], dev, FS)
    ddf, dcap = dc["target_df"], dc["target_capacity"]
    split = get_split(dev, ddf)
    Xd, yd, _ = _xy(ddf, split["train"], c["features"], c["x_scaler"], dcap)
    Xv, yv, _ = _xy(ddf, split["val"], c["features"], c["x_scaler"], dcap)
    lo, hi = c["X_train_full"].min(0), c["X_train_full"].max(0)
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(3000 + seed)
        for k in ks:
            pick = rng.choice(len(yd), k, replace=False)
            Xk, yk = np.clip(Xd[pick], lo, hi), yd[pick]
            for r in FT_RECIPES:
                p = np.clip(finetune(nets[seed], Xk, yk, r, seed).predict(
                    np.clip(Xv, lo, hi), verbose=0).ravel(), 0, 1.1)
                rows.append({"k": k, "kind": "finetune", "choice": r, "seed": seed,
                             "nrmse": float(np.sqrt(np.mean((p - yv) ** 2)))})
            for s in MLP_STEPS:
                m = fit_steps(small_mlp(Xd.shape[1], seed), Xd[pick], yk, s, seed)
                p = np.clip(m.predict(Xv, verbose=0).ravel(), 0, 1.1)
                rows.append({"k": k, "kind": "few_shot_mlp", "choice": s, "seed": seed,
                             "nrmse": float(np.sqrt(np.mean((p - yv) ** 2)))})
    df = pd.DataFrame(rows)
    df.to_csv("results/p5_dev_selection.csv", index=False)
    mean = df.groupby(["k", "kind", "choice"])["nrmse"].mean().reset_index()
    chosen = {}
    print(f"Settings chosen on the development target ({dev.replace('_5hr_daily', '')}, "
          "validation split; mean nRMSE of 3 seeds):")
    for k in ks:
        for kind in ["finetune", "few_shot_mlp"]:
            g = mean[(mean.k == k) & (mean.kind == kind)].sort_values("nrmse")
            chosen[(k, kind)] = g["choice"].iloc[0]
            opts = "  ".join(f"{ch} {v:.4f}" for ch, v in zip(g["choice"], g["nrmse"]))
            print(f"  k={k:<5d} {kind:13s} -> {str(g['choice'].iloc[0]):14s} ({opts})")
    print(flush=True)
    return chosen


def main(source, target, ks, dev):
    FIG.mkdir(parents=True, exist_ok=True)
    c = prepare_cross_city(source, target, FS)
    tdf, tcap = c["target_df"], c["target_capacity"]
    # Amherst training-period rows, scaled with the SOURCE scaler (same as the test rows)
    Xt, yt, _ = _xy(tdf, get_split(target, tdf)["train_full"], c["features"], c["x_scaler"], tcap)
    Xte, yte = c["X_target_test"], c["y_target_test"]
    lo, hi = c["X_train_full"].min(0), c["X_train_full"].max(0)
    clip = lambda X: np.clip(X, lo, hi)                 # noqa: E731
    out_clip = lambda p: np.clip(p, 0.0, 1.1)           # noqa: E731
    j_ghi = c["features"].index("GHI")
    sky = sky_label(tdf)[c["idx_target_test"]]
    print(f"source {source.replace('_5hr_daily', '')}: {len(c['y_train_full'])} rows | target "
          f"{target.replace('_5hr_daily', '')}: {len(yt)} training rows available, "
          f"{len(yte)} test rows\nnRMSE on the target test period, mean of {len(SEEDS)} seeds\n",
          flush=True)

    rows, preds_k100 = [], {}

    def record(setup, method, seed, pred, k, train_on, extra=None):
        m = regression_metrics(yte, pred, tcap)
        log_run(PROBLEM, setup, method, seed, m, feature_set=FS, train_on=train_on,
                test_on=target, n_train=k, n_test=len(pred), params={"k": k, **(extra or {})})
        rows.append({"k": k, "method": method, "seed": seed, "nrmse": m["nrmse"], **(extra or {})})

    t0 = time.perf_counter()
    sources = {}
    for seed in SEEDS:                    # Davis models: trained once, used for dev AND target
        set_seed(seed)
        sources[seed] = source_models(c, seed)
    print(f"Davis models trained ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    chosen = select_on_dev(c, dev, {s: v[1] for s, v in sources.items()}, ks)

    for seed in SEEDS:
        t0 = time.perf_counter()
        gb, net, best_epoch = sources[seed]
        f_test = gb.predict(Xte)
        record("zero_shot", "zero_shot_lgbm", seed, f_test, 0, source)
        record("zero_shot", "zero_shot_mlp", seed, out_clip(net.predict(clip(Xte), verbose=0).ravel()),
               0, source, {"best_epoch": best_epoch})
        set_seed(seed)
        all_gb = lgbm(seed).fit(Xt, yt)
        record("target_all", "target_all_lgbm", seed, all_gb.predict(Xte), len(yt), target)

        rng = np.random.default_rng(2000 + seed)
        for k in ks:
            pick = rng.choice(len(yt), k, replace=False)
            Xk, yk = Xt[pick], yt[pick]
            setup = f"k{k:04d}"
            # few-shot baselines: target rows only
            p = LinearRegression().fit(Xk[:, [j_ghi]], yk).predict(Xte[:, [j_ghi]])
            record(setup, "target_linear_ghi", seed, p, k, target)
            record(setup, "target_ridge", seed, Ridge(alpha=1.0).fit(Xk, yk).predict(Xte), k, target)
            steps = int(chosen[(k, "few_shot_mlp")])
            m = fit_steps(small_mlp(Xk.shape[1], seed), Xk, yk, steps, seed)
            record(setup, "target_mlp", seed, out_clip(m.predict(Xte, verbose=0).ravel()), k, target,
                   {"steps": steps})
            # transfer 1 (classical): recalibrate the Davis model's output
            cal = LinearRegression().fit(gb.predict(Xk)[:, None], yk)
            p = cal.predict(f_test[:, None])
            record(setup, "transfer_recal", seed, p, k, f"{source}>{target}",
                   {"a": float(cal.coef_[0]), "b": float(cal.intercept_)})
            # transfer 2 (deep): fine-tune a copy of the Davis network on the k rows
            recipe = chosen[(k, "finetune")]
            ft = finetune(net, clip(Xk), yk, recipe, seed)
            p_ft = out_clip(ft.predict(clip(Xte), verbose=0).ravel())
            record(setup, "transfer_finetune", seed, p_ft, k, f"{source}>{target}",
                   {"recipe": recipe})
            if k == 100 and seed == SEEDS[0]:
                preds_k100 = {"zero_shot_lgbm": f_test, "transfer_recal": p,
                              "transfer_finetune": p_ft,
                              "target_linear_ghi": LinearRegression().fit(Xk[:, [j_ghi]], yk)
                              .predict(Xte[:, [j_ghi]])}
        print(f"  seed {seed} done ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)

    report(pd.DataFrame(rows), ks, preds_k100, yte, sky)


def report(df, ks, preds_k100, yte, sky):
    mean = df.groupby(["k", "method"])["nrmse"].agg(["mean", "std"]).reset_index()
    zero = {m: df[df.method == m]["nrmse"].mean() for m in ZERO}
    ceiling = df[df.method == "target_all_lgbm"]["nrmse"].mean()
    print(f"\nZero-shot (no target labels): LightGBM {zero['zero_shot_lgbm']:.4f}, "
          f"MLP {zero['zero_shot_mlp']:.4f}")
    print(f"Ceiling (LightGBM on all {int(df[df.method == 'target_all_lgbm'].k.iloc[0])} target "
          f"rows): {ceiling:.4f}\n")
    cols = BASELINES + TRANSFER
    print(f"{'k':>5s}  " + "  ".join(f"{c:>17s}" for c in cols))
    for k in ks:
        r = mean[mean.k == k].set_index("method")
        print(f"{k:5d}  " + "  ".join(f"{r.loc[c, 'mean']:.4f}±{r.loc[c, 'std']:.4f}" for c in cols))

    print("\nTransfer gain over the BEST few-shot baseline and over the BEST zero-shot")
    print("(gain = baseline nRMSE - transfer nRMSE; positive = transfer helped)")
    print(f"{'k':>5s} {'best few-shot':>24s} {'best transfer':>24s} {'vs few-shot':>11s} {'vs zero-shot':>12s}")
    best_zero = min(zero.values())
    table = []
    for k in ks:
        r = mean[mean.k == k].set_index("method")["mean"]
        bb, bt = r[BASELINES].idxmin(), r[TRANSFER].idxmin()
        table.append({"k": k, "best_few_shot": bb, "few_shot_nrmse": r[bb], "best_transfer": bt,
                      "transfer_nrmse": r[bt], "gain_vs_few_shot": r[bb] - r[bt],
                      "gain_vs_zero_shot": best_zero - r[bt]})
        t = table[-1]
        print(f"{k:5d} {bb + f' {r[bb]:.4f}':>24s} {bt + f' {r[bt]:.4f}':>24s} "
              f"{t['gain_vs_few_shot']:+11.4f} {t['gain_vs_zero_shot']:+12.4f}")

    recal = df[df.method == "transfer_recal"].groupby("k")[["a", "b"]].mean()
    print("\nRecalibration learned (mean over seeds): power = a * davis_prediction + b")
    for k, r in recal.iterrows():
        print(f"  k={k:5d}  a = {r['a']:.3f}  b = {r['b']:+.3f}")

    if preds_k100:
        print("\nWhere the error is (k = 100, seed 0): nRMSE by sky condition")
        print(f"{'method':18s} " + " ".join(f"{s:>9s}" for s in SKY_LABELS))
        for name, p in preds_k100.items():
            print(f"{name:18s} " + " ".join(
                f"{np.sqrt(np.mean((p[sky == s] - yte[sky == s]) ** 2)):9.4f}" for s in SKY_LABELS))

    pd.DataFrame(table).to_csv("results/p5_gain_table.csv", index=False)
    mean.to_csv("results/p5_summary.csv", index=False)

    styles = {"target_linear_ghi": ("tab:orange", ":", "s"), "target_ridge": ("tab:orange", "--", "o"),
              "target_mlp": ("tab:orange", "-.", "^"), "transfer_recal": ("tab:green", "-", "o"),
              "transfer_finetune": ("tab:blue", "-", "^")}
    fig = Figure(figsize=(7.5, 4.8))
    ax = fig.subplots()
    for m in BASELINES + TRANSFER:
        s = mean[mean.method == m]
        col, ls, mk = styles[m]
        ax.errorbar(s["k"], s["mean"], yerr=s["std"], color=col, ls=ls, marker=mk, capsize=3,
                    label=("few-shot: " if m in BASELINES else "transfer: ") + m.split("_", 1)[1])
    ax.axhline(zero["zero_shot_lgbm"], color="grey", ls="--", lw=1, label="zero-shot LightGBM")
    ax.axhline(zero["zero_shot_mlp"], color="grey", ls=":", lw=1, label="zero-shot MLP")
    ax.axhline(ceiling, color="black", lw=1, label="all target rows (ceiling)")
    ax.set(xscale="log", yscale="log", xlabel="k = labeled target (Amherst) rows",
           ylabel="test nRMSE (lower = better)", title="Davis -> Amherst transfer")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "transfer_curve.png", dpi=150)
    summarize(verbose=False)
    print("\nSaved figures/p5/transfer_curve.png, results/p5_summary.csv, results/p5_gain_table.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="davis:11")
    ap.add_argument("--target", default="amhst:18:aligned")
    ap.add_argument("--dev", default="huron:11", help="development target for choosing settings")
    ap.add_argument("--ks", nargs="+", type=int, default=KS)
    a = ap.parse_args()
    main(sheet_from_arg(a.source), sheet_from_arg(a.target), sorted(a.ks), sheet_from_arg(a.dev))
