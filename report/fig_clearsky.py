"""Report figure: Davis clear-sky index and the P1 sky classes (replaces the EDA histogram,
whose spike at k = 1 hid everything else).

Run from the project root:  python report/fig_clearsky.py
Writes report/figures/fig_clearsky_davis.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE = "#2f6db5"
SHADE = {"overcast": "#d9d9d9", "partly": "#ececec", "clear": "#f7f7f7"}

df = pd.read_parquet("data/processed/davis_5hr_daily_11_16.parquet")
k = (df["GHI"] / df["Clearsky GHI"].replace(0, np.nan)).dropna()
labels = ["overcast", "partly", "clear"]
cls = pd.cut(k, [-np.inf, 0.4, 0.85, np.inf], right=False, labels=labels)
share = cls.value_counts(normalize=True).reindex(labels)
at_one = (k >= 0.999).mean()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [1, 2.2]})

# (a) class shares
y = np.arange(3)
ax1.barh(y, share.values * 100, color=BLUE, height=0.55)
for i, v in enumerate(share.values):
    ax1.text(v * 100 + 2, i, f"{100 * v:.1f}%", va="center", fontsize=9, color=INK)
ax1.set_yticks(y)
ax1.set_yticklabels(["Overcast\n(k < 0.4)", "Partly cloudy\n(0.4–0.85)", "Clear\n(k ≥ 0.85)"], fontsize=9)
ax1.invert_yaxis()
ax1.set_xlim(0, 100)
ax1.set_xlabel("share of rows (%)", fontsize=9, color=MUTED)
ax1.set_title("(a) Sky classes", fontsize=10, loc="left", color=INK)

# (b) distribution of k where the satellite saw some cloud (k < 1)
part = k[k < 0.999]
for (a, b), name in zip([(0, 0.4), (0.4, 0.85), (0.85, 1.0)], labels):
    ax2.axvspan(a, b, color=SHADE[name], zorder=0)
ax2.hist(part, bins=np.linspace(0, 1, 51), color=BLUE, edgecolor="white", linewidth=0.5, zorder=2)
for t in (0.4, 0.85):
    ax2.axvline(t, color=MUTED, ls="--", lw=1, zorder=3)
top = ax2.get_ylim()[1]
for x, name in [(0.2, "overcast"), (0.625, "partly cloudy"), (0.925, "clear")]:
    ax2.text(x, top * 0.95, name, ha="center", va="top", fontsize=9, color=MUTED)
ax2.set_xlim(0, 1)
ax2.set_xlabel("clear-sky index k = GHI / clear-sky GHI", fontsize=9, color=MUTED)
ax2.set_ylabel("rows", fontsize=9, color=MUTED)
ax2.set_title(f"(b) Rows with k < 1 ({100 * (1 - at_one):.0f}%); the other {100 * at_one:.0f}% have k = 1 exactly",
              fontsize=10, loc="left", color=INK)
ax2.grid(axis="y", color=GRID, lw=0.8, zorder=1)

for ax in (ax1, ax2):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)

fig.tight_layout()
out = Path("report/figures/fig_clearsky_davis.png")
fig.savefig(out, dpi=200)
print(f"saved {out}: shares {dict((share * 100).round(1))}, k = 1 exactly in {100 * at_one:.1f}% of rows")
