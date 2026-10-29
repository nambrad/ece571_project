"""Problem 2 error analysis: where do the models fail?

Uses the seed-0 predictions saved by p2_same_city.py, so nothing is retrained.
Run from the project root:
    python -m experiments.p2_plots --sheet davis:11

Outputs
    figures/p2_<sheet>_weeks.png         truth vs predictions: clearest and cloudiest test week
    figures/p2_<sheet>_scatter.png       predicted vs true, colored by sky class
    figures/p2_<sheet>_error_by_sky.png  nRMSE per sky class for every model
    results/p2_<sheet>_error_breakdown.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.features import build_features, load_sheet
from src.labels import SKY_LABELS, sky_label
from src.splits import sheet_from_arg

PRED_DIR = Path("results/predictions")
FIG_DIR = Path("figures")
SKY_COLORS = {"overcast": "#4c6a92", "partly": "#d9a441", "clear": "#7fb77e"}
SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def load_predictions(slug):
    """{model label: DataFrame(timestamp, y_true, y_pred)} plus the sheet's capacity."""
    preds, capacity = {}, None
    for f in sorted(PRED_DIR.glob(f"P2_same_city_*_{slug}.npz")):
        z = np.load(f)
        label = f.stem.removeprefix("P2_same_city_").removesuffix(f"_{slug}")
        preds[label] = pd.DataFrame({
            "timestamp": pd.to_datetime(z["timestamp"]).astype("datetime64[ns]"),
            "y_true": z["y_true"], "y_pred": z["y_pred"]})
        capacity = float(z["capacity"])
    if not preds:
        raise FileNotFoundError(f"No predictions for {slug}. Run p2_same_city.py first.")
    return preds, capacity


def add_context(pred, ctx):
    """Attach sky class, clear-sky index, and season to each test row."""
    out = pred.merge(ctx, on="timestamp", how="left", validate="one_to_one")
    assert out["sky"].notna().all(), "timestamps did not line up with the feature table"
    out["sq_err"] = (out["y_pred"] - out["y_true"]) ** 2
    return out


def breakdown(preds):
    """nRMSE overall, per sky class and per season, plus each sky class's share of rows
    and of the total squared error (the direct test of the cloudy-day hypothesis)."""
    rows = []
    for label, p in preds.items():
        row = {"model": label, "overall": np.sqrt(p["sq_err"].mean())}
        total = p["sq_err"].sum()
        for s in SKY_LABELS:
            g = p[p["sky"] == s]
            row[f"nrmse_{s}"] = np.sqrt(g["sq_err"].mean())
            row[f"rows_{s}"] = len(g) / len(p)
            row[f"sq_err_share_{s}"] = g["sq_err"].sum() / total
        for season in ["winter", "spring", "summer", "autumn"]:
            g = p[p["season"] == season]
            row[f"nrmse_{season}"] = np.sqrt(g["sq_err"].mean()) if len(g) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("overall").reset_index(drop=True)


def plot_weeks(preds, show, slug, capacity):
    """Truth vs predictions for the clearest and the cloudiest 7-day stretch of the test
    period. x is the sample number, so the overnight gaps do not stretch the plot."""
    base = preds[show[0]]
    daily_k = base.groupby(base["timestamp"].dt.date)["clearsky_index"].mean()
    week_k = daily_k.rolling(7).mean().dropna()
    picks = {"clearest": week_k.idxmax(), "cloudiest": week_k.idxmin()}

    fig = Figure(figsize=(13, 7))
    axes = fig.subplots(2, 1)
    for ax, (title, end_day) in zip(axes, picks.items()):
        days = daily_k.index[daily_k.index.get_loc(end_day) - 6: daily_k.index.get_loc(end_day) + 1]
        mask = base["timestamp"].dt.date.isin(days).values
        x = np.arange(mask.sum())
        ax.plot(x, base.loc[mask, "y_true"] * capacity, "k-o", ms=3, lw=1.2, label="truth")
        for label in show:
            ax.plot(x, preds[label].loc[mask, "y_pred"] * capacity, lw=1, label=label)
        dates = base.loc[mask, "timestamp"].dt.date.values   # days can have 9 or 11 rows
        for b in np.flatnonzero(dates[1:] != dates[:-1]):
            ax.axvline(b + 0.5, color="grey", lw=0.5, ls=":")
        ax.set_title(f"{title} test week: {days[0]} .. {days[-1]} "
                     f"(mean clear-sky index {week_k[end_day]:.2f})")
        ax.set_ylabel("Output Power (kW)")
    axes[1].set_xlabel("30-min sample (dotted lines = day boundaries)")
    axes[0].legend(fontsize=8, ncol=len(show) + 1)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"p2_{slug}_weeks.png", dpi=150)


def plot_scatter(preds, show, slug, capacity):
    fig = Figure(figsize=(5.5 * len(show), 5.2))
    axes = np.atleast_1d(fig.subplots(1, len(show)))
    for ax, label in zip(axes, show):
        p = preds[label]
        for s in SKY_LABELS:
            g = p[p["sky"] == s]
            ax.scatter(g["y_true"] * capacity, g["y_pred"] * capacity, s=4, alpha=0.4,
                       color=SKY_COLORS[s], label=f"{s} ({len(g)})")
        ax.plot([0, capacity], [0, capacity], "k--", lw=0.8)
        ax.set_title(f"{label}\nnRMSE {np.sqrt(p['sq_err'].mean()):.4f}", fontsize=10)
        ax.set_xlabel("true Output Power (kW)")
        ax.set_ylabel("predicted (kW)")
        ax.legend(fontsize=8, markerscale=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"p2_{slug}_scatter.png", dpi=150)


def plot_error_by_sky(table, slug):
    fig = Figure(figsize=(10, 4.5))
    ax = fig.subplots()
    width = 0.8 / len(SKY_LABELS)
    x = np.arange(len(table))
    for i, s in enumerate(SKY_LABELS):
        ax.bar(x + i * width, table[f"nrmse_{s}"], width, color=SKY_COLORS[s],
               label=f"{s} ({table[f'rows_{s}'].iloc[0]:.0%} of test rows)")
    ax.set_xticks(x + width)
    ax.set_xticklabels(table["model"], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("nRMSE")
    ax.set_title(f"{slug}: error by sky condition (test period)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"p2_{slug}_error_by_sky.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="davis:11", help="city:start_year or city:start_year:aligned")
    args = ap.parse_args()
    slug = sheet_from_arg(args.sheet)
    FIG_DIR.mkdir(exist_ok=True)

    df = build_features(load_sheet(slug))
    ctx = pd.DataFrame({"timestamp": df["timestamp"].astype("datetime64[ns]"),
                        "clearsky_index": df["clearsky_index"], "sky": sky_label(df),
                        "season": df["Month"].map(SEASONS)})
    raw, capacity = load_predictions(slug)
    preds = {k: add_context(v, ctx) for k, v in raw.items()}

    table = breakdown(preds)
    best = table["model"].iloc[0]
    show = list(dict.fromkeys(m for m in ["linear_ghi_ghi_only", best] if m in preds))
    plot_weeks(preds, show, slug, capacity)
    plot_scatter(preds, show, slug, capacity)
    plot_error_by_sky(table, slug)
    table.to_csv(Path("results") / f"p2_{slug}_error_breakdown.csv", index=False)

    w = max(len(m) for m in table["model"]) + 1
    print(f"=== {slug} ===\n")
    print("nRMSE by sky class")
    print(f"{'model':<{w}} {'overall':>8} {'overcast':>9} {'partly':>8} {'clear':>8}")
    for _, r in table.iterrows():
        print(f"{r['model']:<{w}} {r['overall']:8.4f} {r['nrmse_overcast']:9.4f} "
              f"{r['nrmse_partly']:8.4f} {r['nrmse_clear']:8.4f}")
    print("\nnRMSE by season")
    print(f"{'model':<{w}} {'winter':>8} {'spring':>8} {'summer':>8} {'autumn':>8}")
    for _, r in table.iterrows():
        print(f"{r['model']:<{w}} " + " ".join(f"{r[f'nrmse_{s}']:8.4f}"
              for s in ["winter", "spring", "summer", "autumn"]))
    print(f"\nShare of rows vs share of squared error, best model ({best})")
    r = table.iloc[0]
    for s in SKY_LABELS:
        print(f"  {s:9s} {r[f'rows_{s}']:6.1%} of rows  {r[f'sq_err_share_{s}']:6.1%} of error")
    print(f"\nSaved 3 figures to figures/ and results/p2_{slug}_error_breakdown.csv")
