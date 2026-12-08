"""Feature engineering shared by every problem.

Usage from other scripts (run from the project root):
    from src.features import load_sheet, build_features, FEATURE_SETS, TARGET
    df = build_features(load_sheet("davis_5hr_daily_11_16"))
    X, y = df[FEATURE_SETS["regression"]], df[TARGET]

Self-test over all sheets:  python -m src.features
"""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROC = Path("data/processed")
TARGET = "Output Power"
SLOTS_PER_DAY = 11  # 10:00 to 15:00 every 30 min (verified in EDA)

# Corrected copies of a sheet, each with its own slug, so experiments can run on
# either version. Amherst: the power meter records local clock time (EDT in summer)
# while the NSRDB weather uses standard time all year (see notes/amherst_timestamp_fix.md).
DERIVED_SHEETS = {"amhst_5hr_daily_18_20_aligned": "amhst_5hr_daily_18_20"}
DST_ZONE = ZoneInfo("America/New_York")
DST_SHIFT_SLOTS = 2  # 60 minutes

# Cloud Type: ONE fixed category list for every city, so one-hot columns always match.
# Codes 9, 10, 12 are near-absent and 5, 11 never occur, so they share "cloud_other".
CLOUD_CODES = [0, 1, 2, 3, 4, 6, 7, 8]
CLOUD_COLS = [f"cloud_{c}" for c in CLOUD_CODES] + ["cloud_other"]

# Feature groups
IRRADIANCE = ["GHI", "DHI", "DNI", "clearsky_index"]           # measured sunlight
GEOMETRY = ["Solar Zenith Angle", "Clearsky DHI", "Clearsky DNI", "Clearsky GHI"]
WEATHER = ["Dew Point", "Surface Albedo", "Wind Speed", "Precipitable Water",
           "Relative Humidity", "Temperature", "Pressure",
           "wind_dir_sin", "wind_dir_cos"]
TIME = ["tod_sin", "tod_cos", "doy_sin", "doy_cos"]
LAGS = ["power_lag1", "power_lag2", "power_lag11"]               # past Output Power

FEATURE_SETS = {
    # P2 (and P1 generation-regime): everything observable at time t, no past power
    "regression": IRRADIANCE + GEOMETRY + WEATHER + TIME + CLOUD_COLS,
    # P2 forecasting variant: add past Output Power
    "regression_lags": IRRADIANCE + GEOMETRY + WEATHER + TIME + CLOUD_COLS + LAGS,
    # P1 sky condition: no measured irradiance, no Clearsky GHI, no power (EDA: leakage)
    "sky": [c for c in GEOMETRY if c != "Clearsky GHI"] + WEATHER + TIME + CLOUD_COLS,
    # P1 ablation: also without Cloud Type, to measure how much it gives away
    "sky_no_cloud": [c for c in GEOMETRY if c != "Clearsky GHI"] + WEATHER + TIME,
}


def available_sheets() -> dict:
    """{file slug: sheet name}: the 9 original sheets plus the corrected copies."""
    s = pd.read_csv(PROC / "sheet_summary.csv")
    sheets = dict(zip(s.file, s.sheet))
    for slug, base in DERIVED_SHEETS.items():
        if base in sheets:
            sheets[slug] = sheets[base] + " (DST-aligned)"
    return sheets


def load_sheet(slug: str) -> pd.DataFrame:
    df = pd.read_parquet(PROC / f"{DERIVED_SHEETS.get(slug, slug)}.parquet")
    df.attrs["dst_align"] = slug in DERIVED_SHEETS   # tells build_features to realign
    return df


def dst_in_effect(dates) -> np.ndarray:
    """True for each date on which US Eastern daylight saving time is in effect.
    Clocks change at 2 am, so checking noon gives the right answer for 10:00-15:00."""
    flags = {d: bool(datetime(d.year, d.month, d.day, 12, tzinfo=DST_ZONE).dst())
             for d in set(dates)}
    return np.array([flags[d] for d in dates])


def _align_dst(df: pd.DataFrame) -> pd.DataFrame:
    """On daylight-saving days the power logged at 12:00 belongs with the weather at
    11:00, so each weather row is paired with the power reading 60 min LATER that day.
    The last two slots of such days (14:30, 15:00) would need readings at 15:30 and
    16:00, which are not in the data, so they are left without a target."""
    day = df["timestamp"].dt.date
    dst = dst_in_effect(day.values)
    for col in [TARGET, "power_interpolated"]:
        later = df.groupby(day)[col].shift(-DST_SHIFT_SLOTS)
        df[col] = later.where(dst, df[col])
    df["power_interpolated"] = df["power_interpolated"].fillna(False).astype(bool)
    df["dst_shifted"] = dst
    df["target_valid"] = df[TARGET].notna()
    return df


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw sheet -> cleaned table with every engineered feature.

    Keeps all original columns plus `timestamp` (for splitting/plotting, never a
    model input) and `power_interpolated` (True where the target was filled in).
    Drops the first SLOTS_PER_DAY rows, which lack a full lag history, so every
    feature set uses exactly the same rows.
    Also adds `target_valid` (False where a correction left a row without a real
    target; such rows are never trained or scored on) and `dst_shifted`.
    """
    align = bool(raw.attrs.get("dst_align", False))  # read before any operation drops attrs
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    df["timestamp"] = pd.to_datetime(
        df[["Year", "Month", "Day", "Hour", "Minute"]].rename(columns=str.lower))
    df = df.sort_values("timestamp").reset_index(drop=True)

    # 1. Missing values: flag the target, then fill short gaps linearly.
    #    No row is dropped, so the 11-slots-per-day structure (and the lags) stay intact.
    df["power_interpolated"] = df[TARGET].isna()
    num_cols = df.select_dtypes("number").columns
    df[num_cols] = df[num_cols].interpolate(limit=2, limit_direction="both")
    leftover = df[num_cols].isna().sum()
    if leftover.any():
        raise ValueError(f"NaNs remain after interpolation:\n{leftover[leftover > 0]}")

    # 1b. Timestamp correction (Amherst only, via its "_aligned" slug)
    df["dst_shifted"] = False
    df["target_valid"] = True
    if align:
        df = _align_dst(df)

    # 2. Cyclic encodings: the model should see Dec 31 as next to Jan 1 and
    #    359 degrees of wind as next to 1 degree. Raw Year is left out entirely:
    #    test years never appear in training, so a model can't learn from it.
    tod = df["Hour"] + df["Minute"] / 60
    df["tod_sin"] = np.sin(2 * np.pi * tod / 24)
    df["tod_cos"] = np.cos(2 * np.pi * tod / 24)
    doy = df["timestamp"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    wd = np.radians(df["Wind Direction"])
    df["wind_dir_sin"] = np.sin(wd)
    df["wind_dir_cos"] = np.cos(wd)

    # 3. Clear-sky index (fraction of clear-sky sunlight actually arriving)
    df["clearsky_index"] = (df["GHI"] / df["Clearsky GHI"].replace(0, np.nan)).fillna(0)

    # 4. Cloud Type as fixed one-hot columns
    codes = df["Cloud Type"].round().astype(int)
    for c in CLOUD_CODES:
        df[f"cloud_{c}"] = (codes == c).astype(np.int8)
    df["cloud_other"] = (~codes.isin(CLOUD_CODES)).astype(np.int8)

    # 5. Lags of Output Power. lag1/lag2 cross the overnight gap at 10:00/10:30;
    #    lag11 is always the same slot on the previous day. Forward-filling first
    #    means a lag never points at a row without a target: it takes the most
    #    recent real reading instead (only matters for the aligned Amherst sheet).
    power = df[TARGET].ffill()
    df["power_lag1"] = power.shift(1)
    df["power_lag2"] = power.shift(2)
    df["power_lag11"] = power.shift(SLOTS_PER_DAY)

    return df.iloc[SLOTS_PER_DAY:].reset_index(drop=True)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    rows = []
    for slug, name in available_sheets().items():
        raw = load_sheet(slug)
        df = build_features(raw)

        # Every feature in every set exists and has no NaN
        for set_name, cols in FEATURE_SETS.items():
            missing = [c for c in cols if c not in df.columns]
            assert not missing, f"{name}: {set_name} missing {missing}"
            assert not df[cols].isna().any().any(), f"{name}: NaN in {set_name}"

        # Is lag11 exactly 24 h earlier? (<100% means missing days in the sheet)
        ts = pd.to_datetime(raw[["Year", "Month", "Day", "Hour", "Minute"]]
                            .rename(columns=str.lower)).sort_values().reset_index(drop=True)
        lag11_exact = (ts.diff(SLOTS_PER_DAY) == pd.Timedelta(days=1)).iloc[SLOTS_PER_DAY:].mean()

        rows.append({
            "sheet": name,
            "rows": len(df),
            "target_interpolated": int(df["power_interpolated"].sum()),
            "no_target": int((~df["target_valid"]).sum()),
            "lag11_exactly_1_day": f"{lag11_exact:.2%}",
            "csi_min": round(df["clearsky_index"].min(), 3),
            "csi_max": round(df["clearsky_index"].max(), 3),
            "cloud_other_rows": int(df["cloud_other"].sum()),
        })

    print(pd.DataFrame(rows).to_string(index=False))
    print("\nFeature set sizes:", {k: len(v) for k, v in FEATURE_SETS.items()})
    print("All checks passed.")
