# Amherst timestamp defect and fix (Block 8, Oct 29)

The Amherst results that follow from this fix are in p2_regression.md.

### Amherst diagnosis (experiments/p2_diagnose.py)
- Raw Amherst is 2.6x worse than Davis, and even CLEAR rows are 4x worse, so cloudiness
  alone cannot explain it. Linear-on-GHI was worse than persistence (0.171 vs 0.163).
- Davis check: corr(GHI, power) 0.967-0.977 every year, best timestamp shift 0,
  0.09% outage-like rows. Huron, Santa Barbara, La Jolla: best shift 0. All clean.
- **Amherst timestamp defect:** best shift is -60 min in EVERY month Mar-Oct and 0 in
  every month Nov-Feb, in all 3 years = US daylight saving time. Power is logged in
  local clock time (EDT in summer); NSRDB weather is in standard time all year. Power
  logged at 12:00 belongs with weather at 11:00.
- **Amherst snow:** 91% of outage-like rows (clear sky, power < 10% capacity) fall in
  Dec-Mar (Jan 132, Feb 88, Mar 31, Dec 95; ~0 in May-Aug). Winter GHI-power corr as low
  as 0.38. Real physics, NOT corrected. Snow persists for days, so lags capture it.
- Possible inverter ceiling: annual max 132.0 / 130.2 / 130.0 kW. Minor.

### Amherst DST fix (decision, Oct 29)
- Decision: fix it AND keep the raw sheet, report both. New slug
  `amhst_5hr_daily_18_20_aligned` (CLI `amhst:18:aligned`), built in src/features.py.
- Method: on DST days (exact dates from the America/New_York time zone, so partial
  March/November are right), pair each weather row with the power reading 60 min later.
  14:30 and 15:00 on DST days get no target (their readings, 15:30/16:00, are not in
  the data): 1,428 rows flagged target_valid = False, never trained or scored.
  Lags use the most recent real reading (forward-fill). 11-slot grid and splits unchanged.
- Verified on real data: after the fix, best shift = 0 in all 36 months. Overall
  corr(GHI, power) 0.798 -> 0.859; per year 0.81/0.78/0.82 -> 0.86/0.84/0.88.
  Outage-like rows 380 -> 371 (9 were misalignment artifacts; the rest are real).

