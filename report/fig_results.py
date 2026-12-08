"""Report figures for P3, P4 and P5, drawn from the summary CSVs in results/.

Run from the project root:  python report/fig_results.py
Writes report/figures/fig_p3_downstream_power.png, fig_p4_label_efficiency.png,
fig_p5_transfer_curve.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("report/figures")
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE, GREEN, GREY = "#2f6db5", "#d9822b", "#3a9a5b", "#8c8c8c"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})


def line(ax, x, m, s, color, ls="-", marker="o"):
    """Mean line with a shaded band of +/- one standard deviation."""
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, lw=0)
    ax.plot(x, m, color=color, ls=ls, marker=marker, ms=5, lw=2)


def end_label(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                fontsize=9, color=color)


# P3: downstream LightGBM nRMSE vs d
p3 = pd.read_csv("results/p3_davis_5hr_daily_11_16_summary.csv")
p3 = p3[p3.task == "power"]
raw = 0.0468  # LightGBM + lags on all 33 raw inputs (Table P2 same-city, Davis)
fig, ax = plt.subplots(figsize=(5.2, 3.2))
names = {"pca": ("PCA", BLUE), "kpca": ("Kernel PCA", ORANGE), "ae": ("Autoencoder", GREEN)}
offs = {"pca": -9, "kpca": 9, "ae": -1}
for r, (name, c) in names.items():
    s = p3[p3.reducer == r].sort_values("d")
    line(ax, s.d.values, s.nrmse_mean.values, s.nrmse_std.values, c)
    end_label(ax, 10, s.nrmse_mean.values[-1], name, c, offs[r])
ax.axhline(raw, color=INK, ls="--", lw=1.2)
ax.text(2, raw + 0.0012, f"Raw inputs, no compression ({raw})", fontsize=9, color=INK)
ax.set_xticks([2, 5, 10])
ax.set_xlim(1.6, 12.6)
ax.set_ylim(0.04, 0.095)
ax.set_xlabel("number of reduced dimensions $d$")
ax.set_ylabel("test nRMSE (lower is better)")
ax.grid(axis="y", color=GRID)
fig.tight_layout()
fig.savefig(OUT / "fig_p3_downstream_power.png", dpi=200)
plt.close(fig)

# P4: with vs without unlabeled data, one panel per model
p4 = pd.read_csv("results/p4_davis_5hr_daily_11_16_summary.csv")
x = np.array(sorted(p4.fraction.unique())) * 100
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, (plain, ssl, title, ssl_name) in zip(axes, [
        ("rf", "rf_self_train", "(a) Random forest + self-training", "with self-training"),
        ("mlp", "mlp_pretrain", "(b) MLP + autoencoder pretraining", "with pretraining")]):
    for m, c, lab in [(plain, GREY, "labels only"), (ssl, BLUE, ssl_name)]:
        s = p4[p4.method == m].sort_values("fraction")
        line(ax, x, s["mean"].values, s["std"].values, c)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}%" for v in x])
    ax.minorticks_off()
    ax.set_xlabel("share of training rows with labels")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID)
axes[0].set_ylabel("test nRMSE (lower is better)")
from matplotlib.lines import Line2D
axes[1].legend([Line2D([], [], color=GREY, marker="o", lw=2), Line2D([], [], color=BLUE, marker="o", lw=2)],
               ["labeled rows only", "+ unlabeled rows"], frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "fig_p4_label_efficiency.png", dpi=200)
plt.close(fig)

# P5: transfer vs training on Amherst rows only
p5 = pd.read_csv("results/p5_summary.csv")
ks = [10, 50, 100, 1000]
few = p5[p5.method.str.startswith("target_") & p5.k.isin(ks)]
best_few = few.loc[few.groupby("k")["mean"].idxmin()].sort_values("k")
zero = p5[p5.method == "zero_shot_mlp"]["mean"].iloc[0]
ceil = p5[p5.method == "target_all_lgbm"]["mean"].iloc[0]
fig, ax = plt.subplots(figsize=(5.8, 3.4))
for m, c, name in [("transfer_finetune", BLUE, "Fine-tuning (from Davis)"),
                   ("transfer_recal", GREEN, "Recalibration (from Davis)")]:
    s = p5[(p5.method == m) & p5.k.isin(ks)].sort_values("k")
    line(ax, s.k.values, s["mean"].values, s["std"].values, c)
    ax.plot([], [], color=c, marker="o", lw=2, label=name)
line(ax, best_few.k.values, best_few["mean"].values, best_few["std"].values, ORANGE, marker="s")
ax.plot([], [], color=ORANGE, marker="s", lw=2, label="Best model on Amherst rows only")
ax.legend(frameon=False, loc="upper right", fontsize=8.5)
ax.axhline(zero, color=INK, ls="--", lw=1.2)
ax.text(1250, zero, f"Zero-shot\n({zero:.3f})", fontsize=8.5, color=INK, va="center")
ax.axhline(ceil, color=MUTED, ls=":", lw=1.2)
ax.text(1250, ceil, f"All 8,524 Amherst\nrows ({ceil:.3f})", fontsize=8.5, color=MUTED, va="center")
ax.set_xscale("log")
ax.set_xticks(ks)
ax.set_xticklabels([str(k) for k in ks])
ax.minorticks_off()
ax.set_xlim(7, 4000)
ax.set_ylim(0.105, 0.235)
ax.set_xlabel("labeled Amherst rows $k$")
ax.set_ylabel("test nRMSE (lower is better)")
ax.grid(axis="y", color=GRID)
fig.tight_layout()
fig.savefig(OUT / "fig_p5_transfer_curve.png", dpi=200)
plt.close(fig)
print("wrote 3 figures; best few-shot per k:",
      dict(zip(best_few.k, best_few.method)))
