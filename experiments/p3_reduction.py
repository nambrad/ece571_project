"""Problem 3: dimension reduction, judged by how well the downstream model still does.

Run from the project root:
    python -u -m experiments.p3_reduction                 # Davis 6-yr
    python -u -m experiments.p3_reduction --sheet amhst:18:aligned

Design
  - Two tasks, each compressing the SAME leak-free inputs used before:
      sky    P1 sky-condition classifier, features "sky" (25; no irradiance or power)
      power  P2 power regressor, features "regression_lags" (33)
  - Reducers, all UNSUPERVISED (never see the labels), fit on the training period only:
      pca    linear projection onto the directions of largest variance (Geron ch. 8)
      kpca   RBF Kernel PCA, nonlinear (Geron ch. 8); kernel methods scale with n^2, so it
             is fit on a random 2,000-row sample of the training period (seed-dependent)
      ae     autoencoder (deep): n -> 32 -> d -> 32 -> n, ReLU, linear bottleneck, MSE;
             two-phase training (src/nn.py: early stopping on val, retrain on train + val)
  - d = 2, 5, 10, plus "raw" (no reduction) as the reference.
  - Downstream model fixed per task, so any difference comes from the reduction:
      sky -> random forest (best P1 sky model), power -> LightGBM (best P2 model).
  - Metrics: downstream balanced accuracy / nRMSE on the test period; reconstruction MSE
    of the test inputs (standardized units) for every reducer; PCA explained variance.

Outputs: figures/p3/*.png, results/p3_<sheet>_summary.csv, rows in results/runs.jsonl.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.decomposition import PCA, KernelPCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import TSNE, trustworthiness

from src.labels import SKY_LABELS, prepare_classification
from src.metrics import classification_metrics, log_run, regression_metrics, summarize
from src.splits import SEEDS, prepare_same_city, set_seed, sheet_from_arg

PROBLEM = "P3"
DIMS = [2, 5, 10]
KPCA_SAMPLE = 2000
FIG = Path("figures/p3")
TASKS = {"sky": "sky", "power": "regression_lags"}   # task -> feature set
SKY_COLORS = {"overcast": "#4c6a92", "partly": "#d9a441", "clear": "#7fb77e"}


# ── Reducers: each returns (Z_train_full, Z_test, reconstruction MSE on test, info) ──
def reduce_pca(d, dim, seed):
    p = PCA(n_components=dim).fit(d["X_train_full"])
    rec = p.inverse_transform(p.transform(d["X_test"]))
    return (p.transform(d["X_train_full"]), p.transform(d["X_test"]),
            float(np.mean((rec - d["X_test"]) ** 2)),
            {"explained_var": float(p.explained_variance_ratio_.sum())})


def reduce_kpca(d, dim, seed):
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(d["X_train_full"]), KPCA_SAMPLE, replace=False)
    k = KernelPCA(n_components=dim, kernel="rbf", fit_inverse_transform=True,
                  random_state=seed).fit(d["X_train_full"][sample])
    Z_te = k.transform(d["X_test"])
    rec = k.inverse_transform(Z_te)   # approximate pre-image
    return k.transform(d["X_train_full"]), Z_te, float(np.mean((rec - d["X_test"]) ** 2)), {}


def reduce_ae(d, dim, seed):
    import keras
    from src.nn import train_two_phase
    n = d["X_train"].shape[1]

    def build():
        x = keras.Input((n,))
        h = keras.layers.Dense(32, activation="relu", kernel_initializer="he_normal")(x)
        code = keras.layers.Dense(dim, name="code")(h)               # linear bottleneck
        h = keras.layers.Dense(32, activation="relu", kernel_initializer="he_normal")(code)
        model = keras.Model(x, keras.layers.Dense(n)(h))
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
        return model

    model, info = train_two_phase(build, d["X_train"], d["X_train"], d["X_val"], d["X_val"],
                                  d["X_train_full"], d["X_train_full"], seed,
                                  max_epochs=200, patience=15)
    enc = keras.Model(model.input, model.get_layer("code").output)
    rec = model.predict(d["X_test"], verbose=0)
    return (enc.predict(d["X_train_full"], verbose=0), enc.predict(d["X_test"], verbose=0),
            float(np.mean((rec - d["X_test"]) ** 2)), {"best_epoch": info["best_epoch"]})


REDUCERS = {"pca": reduce_pca, "kpca": reduce_kpca, "ae": reduce_ae}


# ── Downstream models ───────────────────────────────────────────────────
def downstream(task, d, Z_tr, Z_te, seed):
    if task == "sky":
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                     class_weight="balanced", n_jobs=-1, random_state=seed)
        clf.fit(Z_tr, d["y_train_full"])
        return classification_metrics(d["y_test"], clf.predict(Z_te), d["labels"])
    from lightgbm import LGBMRegressor
    reg = LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8,
                        subsample_freq=1, colsample_bytree=0.8, n_jobs=-1, verbose=-1,
                        random_state=seed)
    reg.fit(Z_tr, d["y_train_full"])
    return regression_metrics(d["y_test"], reg.predict(Z_te), d["capacity"])


# ── Figures ─────────────────────────────────────────────────────────────
def fig_variance_and_reconstruction(task, d, rows, slug):
    """Left: PCA cumulative explained variance. Right: hold-out reconstruction MSE vs d
    (PCA at every d; KPCA and AE at 2/5/10, seed-0)."""
    n = d["X_train_full"].shape[1]
    full = PCA().fit(d["X_train_full"])
    cum = np.cumsum(full.explained_variance_ratio_)
    pca_rec = []
    for k in range(1, n + 1):
        p = PCA(n_components=k).fit(d["X_train_full"])
        pca_rec.append(np.mean((p.inverse_transform(p.transform(d["X_test"])) - d["X_test"]) ** 2))
    fig = Figure(figsize=(11, 4))
    a, b = fig.subplots(1, 2)
    a.plot(range(1, n + 1), cum, "o-", ms=3)
    for t, ls in [(0.90, "--"), (0.95, ":")]:
        a.axhline(t, color="grey", ls=ls, lw=1)
        a.text(n, t, f"{t:.0%}: d={int(np.argmax(cum >= t)) + 1}", ha="right", va="bottom", fontsize=8)
    for dim in DIMS:
        a.axvline(dim, color="tab:red", lw=0.6, alpha=0.5)
    a.set(xlabel="number of PCA components d", ylabel="cumulative explained variance",
          title=f"{task}: PCA explained variance ({n} inputs)")
    b.plot(range(1, n + 1), pca_rec, "o-", ms=3, label="PCA")
    for name, mk in [("kpca", "s"), ("ae", "^")]:
        r = rows[(rows.reducer == name) & (rows.seed == SEEDS[0])].sort_values("d")
        b.plot(r["d"], r["recon_mse"], mk + "-", ms=7, label=name.upper())
    # Linear scale: PCA reconstructs EXACTLY once d reaches the rank of the inputs
    # (the cloud one-hot columns sum to 1), which would stretch a log axis to 1e-30.
    b.set(xlabel="d", ylabel="test reconstruction MSE (standardized units)",
          title=f"{task}: hold-out reconstruction error", ylim=(0, None))
    b.legend()
    fig.tight_layout()
    fig.savefig(FIG / f"variance_reconstruction_{task}_{slug}.png", dpi=150)
    return cum


def fig_downstream(task, summary, slug):
    metric = "balanced_acc" if task == "sky" else "nrmse"
    s = summary[summary.task == task]
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    raw = s[s.reducer == "raw"]
    ax.axhline(raw[f"{metric}_mean"].iloc[0], color="black", ls="--", lw=1, label="raw features")
    for name, mk in [("pca", "o"), ("kpca", "s"), ("ae", "^")]:
        r = s[s.reducer == name].sort_values("d")
        ax.errorbar(r["d"], r[f"{metric}_mean"], yerr=r[f"{metric}_std"], marker=mk,
                    capsize=3, label=name.upper())
    ax.set(xlabel="d (reduced dimensions)", xticks=DIMS,
           ylabel="balanced accuracy (higher = better)" if task == "sky" else "nRMSE (lower = better)",
           title=f"{task}: downstream {'random forest' if task == 'sky' else 'LightGBM'}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"downstream_{task}_{slug}.png", dpi=150)


def fig_embeddings(d, slug, n=3000, seed=0):
    """2-D maps of the sky inputs (test period sample), colored by sky label:
    PCA (d=2), autoencoder (d=2), t-SNE. Trustworthiness: do nearest neighbours in the
    map match nearest neighbours in the original 25-D space? (1 = perfectly)."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(d["X_test"]), min(n, len(d["X_test"])), replace=False)
    X, y = d["X_test"][pick], d["y_test"][pick]
    maps = {"PCA (d=2)": reduce_pca(d, 2, seed)[1][pick],
            "Autoencoder (d=2)": reduce_ae(d, 2, seed)[1][pick],
            "t-SNE": TSNE(n_components=2, perplexity=30, random_state=seed,
                          init="pca").fit_transform(X)}
    fig = Figure(figsize=(15, 4.8))
    out = {}
    for ax, (name, Z) in zip(fig.subplots(1, 3), maps.items()):
        tw = trustworthiness(X, Z, n_neighbors=10)
        out[name] = tw
        for lab in SKY_LABELS:
            m = y == lab
            ax.scatter(Z[m, 0], Z[m, 1], s=3, alpha=0.5, color=SKY_COLORS[lab],
                       label=f"{lab} ({m.sum()})")
        ax.set_title(f"{name}   trustworthiness {tw:.3f}", fontsize=10)
        # Robust limits: a few extreme points would otherwise squash the map into a corner
        lo, hi = np.percentile(Z, [1, 99], axis=0)
        pad = 0.05 * (hi - lo)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_xticks([])
        ax.set_yticks([])
    fig.axes[0].legend(fontsize=8, markerscale=3)
    fig.suptitle(f"{slug}: sky inputs (no irradiance), {len(pick)} test rows, colored by sky label",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"embeddings_sky_{slug}.png", dpi=150)
    return out


# ── Runner ──────────────────────────────────────────────────────────────
def main(slug):
    FIG.mkdir(parents=True, exist_ok=True)
    short = slug.replace("_5hr_daily", "")
    rows = []
    for task, fs in TASKS.items():
        d = (prepare_classification(slug, "sky", fs) if task == "sky"
             else prepare_same_city(slug, fs))
        n_in = d["X_train_full"].shape[1]
        metric = "balanced_acc" if task == "sky" else "nrmse"
        print(f"\n{short}  task={task}  inputs={n_in} ({fs})  downstream "
              f"{'random forest -> balanced acc' if task == 'sky' else 'LightGBM -> nRMSE'}")
        print(f"{'reducer':7s} {'d':>3s}  {'downstream mean ± std':22s} {'recon MSE':>9s} {'time':>7s}")
        configs = [("raw", n_in)] + [(r, k) for r in REDUCERS for k in DIMS]
        for name, dim in configs:
            scores, recs = [], []
            t0 = time.perf_counter()
            for seed in SEEDS:
                set_seed(seed)
                if name == "raw":
                    Z_tr, Z_te, rec, info = d["X_train_full"], d["X_test"], 0.0, {}
                else:
                    Z_tr, Z_te, rec, info = REDUCERS[name](d, dim, seed)
                m = downstream(task, d, Z_tr, Z_te, seed)
                m["recon_mse"] = rec
                if "explained_var" in info:
                    m["explained_var"] = info["explained_var"]
                log_run(PROBLEM, task, name if name == "raw" else f"{name}_d{dim}", seed, m,
                        feature_set=fs, train_on=slug, test_on=slug,
                        n_train=len(Z_tr), n_test=len(Z_te), params={"d": dim, **info})
                rows.append({"task": task, "reducer": name, "d": dim, "seed": seed,
                             metric: m[metric], "recon_mse": rec,
                             "explained_var": info.get("explained_var", np.nan)})
                scores.append(m[metric])
                recs.append(rec)
            secs = (time.perf_counter() - t0) / len(SEEDS)
            print(f"{name:7s} {dim:3d}  {np.mean(scores):.4f} ± {np.std(scores, ddof=1):.4f}"
                  f"        {np.mean(recs):9.4f} {secs:6.1f}s", flush=True)
        r = pd.DataFrame([x for x in rows if x["task"] == task])
        cum = fig_variance_and_reconstruction(task, d, r, slug)
        print(f"PCA: 90% of variance needs d={int(np.argmax(cum >= 0.90)) + 1}, "
              f"95% needs d={int(np.argmax(cum >= 0.95)) + 1} (of {n_in}); "
              f"d=2/5/10 keep {cum[1]:.0%}/{cum[4]:.0%}/{cum[9]:.0%}")
        if task == "sky":
            tw = fig_embeddings(d, slug)
            print("2-D map trustworthiness: " + ", ".join(f"{k} {v:.3f}" for k, v in tw.items()))

    df = pd.DataFrame(rows)
    agg = {c: ["mean", "std"] for c in ["balanced_acc", "nrmse", "recon_mse"] if c in df}
    summary = df.groupby(["task", "reducer", "d"]).agg(agg)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(f"results/p3_{slug}_summary.csv", index=False)
    for task in TASKS:
        fig_downstream(task, summary, slug)
    summarize(verbose=False)
    print(f"\nSaved figures/p3/ and results/p3_{slug}_summary.csv; results.csv rebuilt.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="davis:11")
    main(sheet_from_arg(ap.parse_args().sheet))
