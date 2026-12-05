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

## Block 11: MLP (Keras) and all five cities same-city (Nov 9-16)

MLP: 2 hidden layers (128, 64), ReLU, 10% dropout, He init, Adam 1e-3, MSE, batch 512.
Two-phase training (src/nn.py): early stopping on the validation split (patience 15,
max 200 epochs) picks the epoch count, then retrain from scratch on train + val for
that many epochs. Deterministic: rerun with same seed gives identical numbers.

### Same-city nRMSE, all five cities (mean of 3 seeds)
With lags (regression_lags):
| city | ridge | random forest | LightGBM | MLP | persistence | linear_ghi |
|---|---|---|---|---|---|---|
| Davis 6yr | 0.0519 | 0.0488 | **0.0468** | 0.0502 | 0.0836 | 0.0654 |
| Huron 6yr | 0.0507 | 0.0436 | **0.0416** | 0.0441 | 0.1027 | 0.0752 |
| Santa Barbara 6yr | 0.0955 | **0.0665** | 0.0669 | 0.0726 | 0.1513 | 0.1545 |
| La Jolla 6yr | 0.0663 | 0.0578 | **0.0574** | 0.0621 | 0.0963 | 0.0961 |
| Amherst aligned | 0.1161 | **0.1032** | 0.1069 | 0.1064 | 0.1695 | 0.1331 |

Without lags (regression):
| city | ridge | random forest | LightGBM | MLP |
|---|---|---|---|---|
| Davis | 0.0642 | 0.0590 | **0.0574** | 0.0593 |
| Huron | 0.0587 | 0.0515 | **0.0496** | 0.0520 |
| Santa Barbara | 0.1374 | 0.1234 | **0.1190** | 0.1313 |
| La Jolla | 0.0869 | **0.0755** | 0.0760 | 0.0794 |
| Amherst aligned | 0.1255 | **0.1181** | 0.1204 | 0.1203 |

- MLP beats ridge everywhere but never beats the best tree model (usual result for
  neural networks on small tabular data). Seed std 0.0003-0.0053, larger than trees
  (<= 0.001), from random initialization.
- Lags help the MLP as much as the trees (Davis 15%, Amherst 12%).
- Learning curves: smooth convergence, no over-fitting; validation loss still flat or
  slowly falling at the chosen epoch (Davis 151, Amherst 161 of 200) -> slight
  under-fitting; a bigger network might help (tuning). Validation loss sits BELOW
  training loss: dropout is active only in training (Geron ch. 10).
- Amherst validation loss floors ~0.01 (~6x Davis): snow/outage noise no model removes.
- Lag gain differs a lot by city (LightGBM): Santa Barbara 44%, La Jolla 24%, Davis 18%,
  Huron 16%, Amherst 11%. Santa Barbara's weather-only model is poor (linear_ghi R2 0.56).
- Huron is the easiest city (0.0416), easier than Davis.
- Reproducibility check (Nov 9): clean rebuild in the project .venv reproduced all 48
  experiments, max difference 1.8e-15.

## Cross-city zero-shot from Davis 6yr (Nov 13-16)

Script: experiments/p2_cross_city.py. Each model fit once per seed on Davis's training
period (ends Oct 2015, before every target's test period: no shared weather), applied
unchanged to each target's OWN test period (same rows as same-city). Inputs scaled with
the Davis scaler; power divided by each city's own capacity. Amherst = aligned sheet.

### MLP failure on Amherst, and the fix (input clipping)
- Raw inputs: MLP zero-shot on Amherst nRMSE 0.407 (0.371 with lags) = 3.4x its
  same-city score; every tree model fine.
- Cause: snow. Surface Albedo in Amherst's test period reaches 67.7 Davis standard
  deviations (Davis ground never gets snow albedo); 7% of rows outside Davis's range.
  The 148 rows with albedo beyond Davis's max (6% of rows) cause 91% of the MLP's squared
  error, with predictions up to 2.0x capacity (impossible).
- Why trees survive: a tree can only output values seen in training; a value beyond the
  training max falls in the same leaf as the max. A ReLU network extrapolates linearly.
- Fix: clip each input to the min/max of the source TRAINING data (training information
  only). Trees are mathematically unchanged by this (confirmed: all 20 tree/target pairs
  identical). Same trained models scored both ways (setups cross_city / cross_city_clipped).
- MLP raw -> clipped: Amherst 0.407 -> 0.136 (lags 0.371 -> 0.122), La Jolla 0.120 ->
  0.110, Huron 0.079 -> 0.076. So the MLP extrapolated a little everywhere, not only in
  snow. Ridge improves slightly in Amherst (0.139 -> 0.134). Clipped = headline.

### Zero-shot vs same-city (clipped inputs, mean of 3 seeds)
| target | best zero-shot | best same-city | ratio | linear_ghi ratio |
|---|---|---|---|---|
| Amherst aligned | 0.1166 (LightGBM + lags) | 0.1032 (RF + lags) | 1.13 | 0.99 |
| La Jolla | 0.0737 (RF + lags) | 0.0574 (LightGBM + lags) | 1.28 | 1.11 |
| Huron | 0.0586 (LightGBM + lags) | 0.0416 (LightGBM + lags) | 1.41 | 1.16 |
| Santa Barbara | 0.1170 (LightGBM + lags) | 0.0665 (RF + lags) | 1.76 | 1.06 |
Full table: results/p2_cross_city_vs_same_city.csv.

- Transfer cost does NOT follow distance or climate: farthest city (Amherst) transfers
  best relative to its own model; nearby Santa Barbara worst. Amherst's own model is
  already limited by snow/outage noise, so a local model has less to gain.
- linear_ghi transfers to Amherst with no loss (ratio 0.99): the core physics, power
  proportional to sunlight as a fraction of capacity, is the same everywhere.
- Lags help zero-shot in every city (e.g. Huron LightGBM 0.0790 -> 0.0586): the target's
  own live meter corrects part of the mismatch. Lags are legitimate in zero-shot: a new
  site has no training history but does have its meter.
- Best zero-shot method per target is a tree model + lags in all four cities.

### Why Santa Barbara and La Jolla differ: panel orientation (hypothesis)
Clear-sky power per unit GHI through the day, relative to each city's own peak:
| | 10:00 | 12:30 | 15:00 |
|---|---|---|---|
| Davis | 0.99 | 0.98 | 0.99 (flat) |
| Huron | 1.00 | 0.91 | 0.90 |
| Santa Barbara | 1.00 | 0.85 | 0.65 (falls 35%) |
| La Jolla | 0.73 | 0.83 | 1.00 (rises 37%) |
- GHI is sunlight on a FLAT surface; panels are tilted. Pattern is consistent with
  east-facing panels (or afternoon shading) in Santa Barbara and west-facing (or morning
  shading) in La Jolla. Cannot confirm without site metadata: present as "consistent with".
- A Davis model only knows Davis's flat profile -> Santa Barbara transfers worst.
- Santa Barbara's +30 min "best shift" in 27 of 72 months (mostly Dec-Feb) fits this:
  east-facing panels peak BEFORE GHI. Irregular, no daylight-saving pattern: an
  orientation effect, NOT a clock defect like Amherst.
- Santa Barbara GHI-power correlation also dips every spring/summer (Apr-Aug ~0.6-0.7 vs
  ~0.85-0.9 in winter), consistent with coastal marine layer ("May gray / June gloom")
  that satellite irradiance resolves poorly; May 2016 = 0.25 (possible outage).
  Yearly clear-sky efficiency is flat (0.072), so no panel degradation.
- Motivation for P5: a few local samples should let a model learn each site's profile.

### Other
- La Jolla MLP (regression) logged fit time 179,000 s: the laptop slept mid-run;
  timer kept counting. Result unaffected.

## Forecasting variant: last 12 steps -> next step (Nov 16)

Script: experiments/p2_forecast.py, windows built in src/sequences.py. A TRUE forecast:
to predict power at t+1 the model sees the 12 steps up to t (weather + power) plus only
what is known in advance at t+1 (time of day, day of year, clear-sky values, sun angle).
No measured weather at t+1. Verified: every window = rows t-12..t-1, target = row t.
Same splits/scaler/capacity as same-city P2; persistence 0.0836 on Davis matches Block 5,
confirming identical test rows.

### Results (nRMSE, mean of 3 seeds; skill = 1 - nRMSE / persistence)
| city | persistence | ridge (window) | LightGBM (window) | LSTM |
|---|---|---|---|---|
| Davis 6yr | 0.0836 | 0.0656 (21.5%) | **0.0632 (24.4%)** | 0.0658 +/- 0.0010 (21.2%) |
| Amherst aligned | 0.1695 | 0.1434 (15.4%) | **0.1389 (18.1%)** | 0.1465 +/- 0.0012 (13.6%) |

- Every trained method beats persistence: 21-24% skill in Davis, 14-18% in Amherst.
- LightGBM is best in both cities; the LSTM ties ridge in Davis and is the weakest trained
  model in Amherst. Same pattern as all of P2: trees win on this small tabular data.
- Knowing the CURRENT weather is worth ~26% error in both cities: best nowcast with lags
  vs best forecast = Davis 0.0468 vs 0.0632, Amherst 0.1032 vs 0.1389.
- Amherst has lower skill: snow and outages change output abruptly, which history
  cannot anticipate.

### LSTM design: chosen on the VALIDATION split (Davis, seed 0), never test
| version | parameters | best validation nRMSE |
|---|---|---|
| all 39 inputs per step, LSTM(64) | 28,737 | 0.0774 (over-fit by epoch 14) |
| all 39, LSTM(32) + 20% dropout | 10,305 | 0.0988 |
| **7 key inputs per step, future-known joined after the LSTM** | **6,465** | **0.0655** |
| same + 20% dropout | 6,465 | 0.0685 |
- First version over-fit (training loss kept falling, validation rose after epoch 14)
  and scored WORSE than persistence on test (0.0859 seed 0). Problem was too many
  redundant inputs per step, not network size; dropout made it worse.
- Final: 7 per-step inputs (power, GHI, DNI, DHI, clear-sky index, Clearsky GHI,
  temperature) -> LSTM(32); its output joined with the 8 future-known features ->
  Dense(32, ReLU) -> 1. Patience 15, max 200 epochs.
- Final learning curves healthy: train and validation fall together, small gap, stopped
  at the plateau (Davis epoch 159, Amherst 115). No dropout, so validation sits slightly
  ABOVE training here (opposite of the dropout MLP).
- Report point: fewer, better inputs beat a bigger or more regularized network.
- GRU added Dec 5 (the source paper's best model; same design as the LSTM, not tuned
  separately): Davis 0.0649 +/- 0.0017 (22% skill), Amherst 0.1449 +/- 0.0010 (15%). Beats the
  LSTM in both cities, ties ridge, LightGBM still best.

## 3-year vs 6-year history ablation (Dec 3)

Script: experiments/p2_history.py. Laptop run Dec 3, commit 3035642, ~10 min.
Outputs: results/p2_history_ablation.csv, results/p2_history_start_year.csv,
figures/p2_history_ablation.png, figures/p2_history_start_year.png.

### Design (the fair version)
- The 3-year (2014-16) and 6-year (2011-16) sheets hold IDENTICAL rows where they overlap
  (max difference 1e-14). The 3-year sheet's saved split sets the dates for BOTH models:
  train to 2016-02-07, val 2016-02-08 .. 2016-05-26, test 2016-05-27 .. 2016-12-31
  (2,409 rows, checked identical). The models differ ONLY in where training starts
  (2014 vs 2011): 9,636 vs 21,692 training rows. Same end date, same test rows.
- Comparing the sheets' own splits would NOT be fair: the 6-year sheet's test starts
  Oct 2015 and its training ends 7 months earlier (recency would be confounded with length).
- Each model has its own scaler and capacity; scored in kW, nRMSE with one common capacity
  per city (3-year training max). Features regression_lags. 3 seeds.
- Persistence = control (no training): identical for both in every city (confirms same rows).
- CAUTION: these test rows (May-Dec 2016) differ from the same-city tables (Oct 2015 -
  Dec 2016), so the numbers are not comparable with them (e.g. Davis 0.036 here vs 0.047).

### Results (nRMSE, mean of 3 seeds; change = 6-year vs 3-year, negative = history helped)
| city | ridge | random forest | LightGBM |
|---|---|---|---|
| Davis | 0.0417 -> 0.0430 (+3.2%) | 0.0383 -> 0.0375 (-2.0%) | 0.0383 -> 0.0363 (**-5.3%**) |
| Huron | 0.0404 -> 0.0410 (+1.6%) | 0.0358 -> 0.0356 (-0.4%) | 0.0339 -> 0.0338 (-0.4%) |
| La Jolla | 0.0668 -> 0.0663 (-0.7%) | 0.0584 -> 0.0571 (-2.2%) | 0.0583 -> 0.0560 (-3.9%) |
| Santa Barbara | 0.0870 -> 0.0905 (+4.1%) | 0.0576 -> 0.0652 (**+13.3%**) | 0.0602 -> 0.0676 (**+12.3%**) |

Start-year sweep, LightGBM (training from Jan 1 of each year to May 26, 2016):
| city | 2011 (5.4 yr) | 2012 | 2013 | 2014 | 2015 (1.4 yr) |
|---|---|---|---|---|---|
| Davis | 0.0363 | 0.0364 | 0.0374 | 0.0377 | 0.0376 |
| Huron | 0.0338 | 0.0337 | 0.0339 | 0.0338 | 0.0341 |
| Santa Barbara | 0.0676 | 0.0645 | 0.0637 | **0.0602** | 0.0608 |
| La Jolla | **0.0560** | 0.0576 | 0.0577 | 0.0582 | 0.0606 |

### Findings
1. **More history helps only where the past resembles the present.** Trees gain a little
   in Davis (-5%) and La Jolla (-4%), nothing in Huron (already saturated: 1.4 years is as
   good as 5.4), and LOSE 12-13% in Santa Barbara.
2. **Santa Barbara: every extra older year hurts** (0.0602 from 2014 -> 0.0676 from 2011).
   Concept drift: the weather-to-power relationship changed over time. Evidence: GHI-power
   correlation 0.82 in 2011 vs 0.70-0.76 in 2012-16; summer months 0.81-0.89 in 2011 vs
   ~0.6-0.7 later. Clear-sky power per unit GHI is the SAME every year at every hour, so the
   panels did not change. The 6-year model's extra error sits in summer (Jun-Sep), clear
   rows, at 10:00-10:30 (nRMSE 0.104 -> 0.129, under-predicting by 4% of capacity): consistent
   with the coastal morning marine layer, which satellite irradiance resolves poorly
   (hypothesis; see the "May gray / June gloom" note above).
3. **Ridge gets slightly worse with more history even in Davis (+3%)** while trees improve:
   one straight-line fit must average over all years; trees can fit different conditions
   separately. (Interpretation, not tested.)
4. Practical lesson for the report: "more data" is not automatically better for time
   series; recent data is more representative. Ties to P5 (Davis -> Amherst) and the
   cross-city results: what matters is how similar the training data is to the target.
