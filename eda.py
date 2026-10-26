"""Block 2: exploratory data analysis.

Saves 6 figures to figures/ and prints the key numbers to the terminal.
Run from the project root:  python eda.py | tee results/eda_output.txt
Needs the parquet files and sheet_summary.csv created by inspect_data.py.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write figures to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROC = Path("data/processed")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

summary = pd.read_csv(PROC / "sheet_summary.csv")
data = {row.sheet: pd.read_parquet(PROC / f"{row.file}.parquet")
        for row in summary.itertuples()}

# Reference sheet for single-city plots: the Davis sheet with the most rows (6-year)
davis_name = max((n for n in data if "davis" in n.lower()), key=lambda n: len(data[n]))
davis = data[davis_name]
print(f"Reference sheet: {davis_name} ({len(davis)} rows)\n")


def to_datetime(df):
    parts = df[["Year", "Month", "Day", "Hour", "Minute"]].rename(columns=str.lower)
    return pd.to_datetime(parts)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print(f"  -> saved figures/{name}\n")


# ── 0. Temporal structure ───────────────────────────────────────────────
print("=== 0. Temporal structure (reference sheet) ===")
ts = to_datetime(davis)
print("Sorted chronologically:", ts.is_monotonic_increasing)
print("Duplicate timestamps:  ", int(ts.duplicated().sum()))
print("Time-of-day slots:     ", sorted(set(zip(davis.Hour, davis.Minute))))
rows_per_day = ts.dt.date.value_counts()
print("Days by number of rows:", rows_per_day.value_counts().sort_index().to_dict(), "\n")

# ── 1. Output Power scale per sheet ─────────────────────────────────────
print("=== 1. Output Power distribution by sheet ===")
names = list(data)
fig, ax = plt.subplots(figsize=(12, 5))
ax.boxplot([data[n]["Output Power"].dropna() for n in names], showfliers=False)
ax.set_xticks(range(1, len(names) + 1))
ax.set_xticklabels(names, rotation=30, ha="right")
ax.set_ylabel("Output Power (kW)")
ax.set_title("Output Power distribution by sheet (outliers hidden)")
save(fig, "eda_1_power_by_sheet.png")

# ── 2. Time series: one summer week + daily mean over all years ─────────
print("=== 2. Time series (reference sheet) ===")
d = davis.assign(ts=ts)
y0 = d.ts.dt.year.min()
week = d[(d.ts >= f"{y0}-07-01") & (d.ts < f"{y0}-07-08")]
daily = d.groupby(d.ts.dt.date)["Output Power"].mean()
fig, axes = plt.subplots(2, 1, figsize=(12, 7))
axes[0].plot(week.ts, week["Output Power"], marker="o", ms=3, ls="none")
axes[0].set_title(f"{davis_name}: one week, July {y0} (each dot = one 30-min sample)")
axes[0].set_ylabel("kW")
axes[1].plot(pd.to_datetime(daily.index), daily.values, lw=0.6)
axes[1].set_title("Daily mean Output Power, all years (seasonality and trend)")
axes[1].set_ylabel("kW")
save(fig, "eda_2_timeseries_davis.png")

# ── 3. Cloud Type frequencies ───────────────────────────────────────────
print("=== 3. Cloud Type frequency (% of rows per sheet) ===")
cloud = (pd.DataFrame({n: df["Cloud Type"].value_counts(normalize=True)
                       for n, df in data.items()})
         .fillna(0).T.sort_index(axis=1))
print((cloud * 100).round(1).to_string())
fig, ax = plt.subplots(figsize=(10, 5))
im = ax.imshow(cloud.values, aspect="auto", cmap="viridis")
ax.set_xticks(range(cloud.shape[1]))
ax.set_xticklabels(cloud.columns.astype(int))
ax.set_yticks(range(cloud.shape[0]))
ax.set_yticklabels(cloud.index)
ax.set_xlabel("Cloud Type code")
fig.colorbar(im, label="fraction of rows")
ax.set_title("Cloud Type frequency by sheet")
save(fig, "eda_3_cloud_types.png")

# ── 4. Correlations (reference sheet) ───────────────────────────────────
print("=== 4. Correlation with Output Power (reference sheet, sorted by |r|) ===")
corr = davis.select_dtypes("number").corr()
print(corr["Output Power"].drop("Output Power")
      .sort_values(key=abs, ascending=False).round(3).to_string())
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=90)
ax.set_yticks(range(len(corr)))
ax.set_yticklabels(corr.columns)
fig.colorbar(im, label="Pearson r")
ax.set_title(f"Feature correlations: {davis_name}")
save(fig, "eda_4_correlations_davis.png")

# ── 5. Leakage check: can DHI, DNI, zenith rebuild GHI? ─────────────────
print("=== 5. Leakage check: GHI vs DHI + DNI*cos(zenith) ===")
for n, df in data.items():
    rebuilt = df["DHI"] + df["DNI"] * np.cos(np.radians(df["Solar Zenith Angle"]))
    err = df["GHI"] - rebuilt
    r2 = 1 - (err ** 2).sum() / ((df["GHI"] - df["GHI"].mean()) ** 2).sum()
    print(f"{n:35s} R^2 = {r2:.4f}   median |error| = {err.abs().median():.1f} W/m^2")
sample = davis.sample(min(5000, len(davis)), random_state=0)
rebuilt = sample["DHI"] + sample["DNI"] * np.cos(np.radians(sample["Solar Zenith Angle"]))
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(rebuilt, sample["GHI"], s=3, alpha=0.4)
lim = [0, max(rebuilt.max(), sample["GHI"].max())]
ax.plot(lim, lim, "r--", lw=1, label="y = x")
ax.set_xlabel("DHI + DNI * cos(zenith)  (W/m^2)")
ax.set_ylabel("GHI (W/m^2)")
ax.set_title("Can GHI be rebuilt from other columns?")
ax.legend()
save(fig, "eda_5_ghi_leakage.png")

# ── 6. Clear-sky index and Problem 1 class balance ──────────────────────
print("=== 6. Clear-sky index k = GHI / Clearsky GHI: class shares ===")
for n, df in data.items():
    k = (df["GHI"] / df["Clearsky GHI"].replace(0, np.nan)).dropna()
    cls = pd.cut(k, [-np.inf, 0.4, 0.85, np.inf], labels=["overcast", "partly", "clear"])
    s = cls.value_counts(normalize=True)
    print(f"{n:35s} overcast {s['overcast']:6.1%}  partly {s['partly']:6.1%}  "
          f"clear {s['clear']:6.1%}   k>1: {(k > 1).mean():6.1%}")
k = (davis["GHI"] / davis["Clearsky GHI"].replace(0, np.nan)).dropna()
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(k.clip(upper=1.5), bins=100)
for t in (0.4, 0.85, 1.0):
    ax.axvline(t, color="r", ls="--", lw=1)
ax.set_xlabel("Clear-sky index k (clipped at 1.5)")
ax.set_ylabel("count")
ax.set_title(f"{davis_name}: k distribution with class thresholds 0.4 / 0.85")
save(fig, "eda_6_clearsky_index_davis.png")

print("Done.")
