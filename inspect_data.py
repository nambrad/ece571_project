"""Block 1: load every sheet, cache to parquet, print a per-sheet summary.

Run from the project root:  python inspect_data.py
Expects the Excel file at data/raw/Further Consolidated Data, HnL.xlsx
"""
from pathlib import Path
import re

import pandas as pd

RAW = Path("data/raw/Further Consolidated Data, HnL.xlsx")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

# sheet_name=None loads every sheet into a dict {sheet name: DataFrame}
sheets = pd.read_excel(RAW, sheet_name=None)

rows = []
for name, df in sheets.items():
    df.columns = [str(c).strip() for c in df.columns]  # guard against stray spaces
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    df.to_parquet(OUT / f"{slug}.parquet", index=False)  # fast reloads from now on

    rows.append({
        "sheet": name,
        "file": slug,
        "rows": len(df),
        "cols": df.shape[1],
        "years": f"{df['Year'].min()}-{df['Year'].max()}",
        "rows_per_year": df["Year"].value_counts().sort_index().to_dict(),
        "nan_power": int(df["Output Power"].isna().sum()),
        "rows_with_any_nan": int(df.isna().any(axis=1).sum()),
        "power_max": round(df["Output Power"].max(), 1),
        "power_mean": round(df["Output Power"].mean(), 1),
        "cloud_types": sorted(df["Cloud Type"].dropna().unique().tolist()),
    })

summary = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 80)
print(summary.to_string(index=False))
print("\nColumns in first sheet:", list(next(iter(sheets.values())).columns))
summary.to_csv(OUT / "sheet_summary.csv", index=False)
print(f"\nSaved {len(sheets)} parquet files and sheet_summary.csv to {OUT}/")
