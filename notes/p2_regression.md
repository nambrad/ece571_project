# Problem 2: Regression

Same-city results (Blocks 7-8). Amherst data defect and fix: see amherst_timestamp_fix.md.

### Davis 6-yr, same-city (nRMSE, mean of 3 seeds)
| method | regression | regression_lags |
|---|---|---|
| persistence_lag1 | 0.0836 (no features) | |
| linear_ghi | 0.0654 (GHI only) | |
| ridge | 0.0642 | 0.0519 |
| random_forest | 0.0590 | 0.0488 |
| lightgbm | 0.0574 | **0.0468** |

- Best: LightGBM + lags, nRMSE 0.0468 = 12.3 kW RMSE, 6.4 kW MAE, R2 0.969. Seed std <= 0.0004.
- Error by sky class (LightGBM + lags): overcast 11% of rows / 25% of squared error;
  partly cloudy 19% / 47%; clear 70% / 29%. Cloudy rows = 30% of rows, 71% of error.
- Partly cloudy is the hardest class (0.075), worse than overcast (0.070): broken cloud
  makes output jump between slots, and satellite GHI (km-scale average) cannot place
  cloud gaps over the array. Clear-sky nRMSE is only 0.030.
- Lags help EVENLY across sky classes (-16% overcast, -15% partly, -22% clear), so the
  Block 7 idea "lags fix satellite cloud errors" is rejected. Better explanation: lags
  correct slow, systematic array-vs-satellite differences (soiling, temperature,
  calibration offset).
- Seasons: spring hardest (0.066), summer easiest (0.025); matches EDA fig 2.
- On overcast rows persistence (0.092) beats linear-on-GHI (0.097): under overcast the
  last measured power is a better guide than the satellite GHI.

### Raw vs aligned, SAME 2,089 test rows (experiments/p2_compare_aligned.py, seed 0)
| model | raw | aligned | better by |
|---|---|---|---|
| random_forest + lags | 0.1217 | **0.1033** | 15% |
| lightgbm + lags | 0.1231 | 0.1066 | 13% |
| ridge + lags | 0.1324 | 0.1162 | 12% |
| random_forest | 0.1528 | 0.1183 | 23% |
| lightgbm | 0.1566 | 0.1204 | 23% |
| ridge | 0.1624 | 0.1256 | 23% |
| linear_ghi | 0.1706 | 0.1331 | 22% |
| persistence_lag1 | 0.1635 | 0.1696 | -4% |

- Weather-only models gain 22-23%. Lag models gain less (12-15%) because past power had
  already partly compensated for the misalignment.
- Persistence uses no weather, so it is a natural CONTROL: it does not improve (-4%)
  while every weather model improves ~22%. The gain comes from re-pairing weather with
  power, not from dropping late-afternoon rows (both versions scored on identical rows).
- Best Amherst (aligned): random forest + lags 0.1032 +/- 0.0002, R2 0.878. Beats
  LightGBM + lags (0.1069 +/- 0.0003) by ~10x the seed std, so the method ranking
  DIFFERS by city: LightGBM best in Davis, random forest best in Amherst.
- Aligned Amherst is still 2.2x Davis: snow, outages, cloudier climate remain.
  By sky (RF + lags): overcast 0.079, partly 0.133 (44% of error), clear 0.096.
  Partly cloudy is hardest again, as in Davis.

### Amherst figures (aligned)
- Scatter: a vertical stripe at true = 0 with predictions up to ~100 kW, mostly clear
  sky = outages/snow. Linear-on-GHI has many; RF + lags has few (lags know power is ~0).
- Clear June week: linear-on-GHI over-predicts by ~10 kW every midday; RF + lags tracks
  truth. Hypothesis: hot-panel efficiency loss in summer (temperature is a feature in
  RF, not in linear_ghi). Check later.
- Cloudy week Oct 24-30, 2020: last day true power ~0 while linear-on-GHI rises to
  20-30 kW; RF + lags predicts ~0. Likely snow on the panels (check: early-season
  snowstorm in New England around Oct 30, 2020). Good example of why lags help.
- Bug fixed: the weeks plot drew day boundaries every 11 samples; DST days in the
  aligned sheet have 9. Boundaries now come from the dates.

### Cautions for the report
- Amherst test period = May 27 - Dec 31, 2020: "spring" is 5 days, "winter" is December
  only. Report Amherst by sky class, not season.
- Untuned hyperparameters for RF and LightGBM so far; tune on the validation split
  (never test) in week 2.
- Output formatting: terminal tables kept under ~90 chars; full tables saved as CSV.
