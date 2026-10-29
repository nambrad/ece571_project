\# Project Notes



\## Environment

\- Python version: 3.13.14

\- OS: Windows 11, Git Bash

\- Repo: github.com/nambrad/ece571\_project (private)



\## Block 1: Data inspection (Mon Oct 26)

\- Sheets loaded: 9 (names in results/sheet\_summary.txt)

\- Amherst actual years: 2018-2020

\- Missing Output Power rows (which sheet, how many): Amherst, 4 rows

\- Other NaNs: no other nans

\- Output Power max per city: Davis 262.8, Huron 77, Santa Barbara 76.7, La Jolla 72.3, Amherst 132

\- Rows per year complete? Any short years? Each year has about \~4000 rows

\- Cloud Type codes present: 0,1,2,3,4,6,7,8,9,10,12

\- Surprises / questions to resolve: none



\## Block 2: EDA



1. Temporal Structure

   * 2,192 days × 11 slots = 24,112 rows, which is exactly six full years with no gaps or duplicates.
   * The day runs 10:00–15:00 (11 slots), not 14:30
   * consecutive rows aren’t always 30 minutes apart. Every 10:00 row follows the previous day’s 15:00 row, 19 hours earlier. So a “t-1” lag at 10:00 is yesterday afternoon, and a K=12 window always spans two days.
2. Power By Sheet (Fig 1)

   * 3 and 6 year sheets of the same city have the same scale
3. \& Time Series (Fig 2)

   * errors will probably come from seasons
   * strong annual seasonality, summers means around 235-240kW while winters are down to 100kW
   * No trends across years, very similar
   * add a t-11 lag (same slot, previous day) as a feature in Block 3
   * 3 year test split has no spring days?
4. Cloud Types (Fig 3)

   * Amherst has a different climate

     * Codes 5 and 11 never appear
     * Codes 9, 10, 12 are almost completely absent (only 0.0-0.5%)

       * Could be merged into a single "other" category
     * Only 36% clear (Code 0) compared to 55-65% for other cities
     * Large shares of Code 4 and Code 7
     * Amherst is 2018-2020, does not share any years with other cities
5. Correlations (Fig 4)

   * GHI almost determines the output power

     * r = 0.971, so even a plain linear regression on GHI will score well. Use this as baseline
     * Ignore -0.576 for cloud type. Categorical code, so number is meaningless
     * Surface Albedo at 0.697 is oddly high. Proxy for season?
     * DHI r is approx. 0. Makes sense because diffuse light rises under thin clouds while total output falls, so it is not linearly related to power
6. Leakage (Fig 5)

   * R^2 = 1.0000 means DHI + DNI\*cos(zenith) is GHI
   * exclude GHI, DHI, DNI, Clear sky GHI, and output power in problem 1

     * Keep clear sky DHI/DNI and zenith

       * They describe the sun geometry and season but carry no info about clouds
7. Class Balance (Fig 6)

   * No k > 1 values at all, no edge cases to handle in block 6
   * Clear sky makes up 71-78% of the four western/plains cities but only 42% in Amherst
   * Overcast is rare at 5-9%, probably will be hardest class



\## Block 3:



1. Missing values. Why interpolate instead of dropping rows? (Hint: what would dropping one row do to power\_lag11 for the next 11 rows?) Why keep a power\_interpolated flag?

   * shift(11) works by position, not by time. If you drop one row, every row after it shifts up by one. For the next 11 rows, “11 rows back” no longer means “same slot yesterday”; it means one slot earlier than that, about 24.5 hours back. power\_lag1, power\_lag2, and the sequence windows break the same way. Interpolating keeps the grid of exactly 11 slots per day intact.
   * The flag exists because interpolated targets aren’t real measurements. You shouldn’t score a model against a value you invented, so the flag lets you exclude those rows from test evaluation. It’s also an honest record for the report. One caveat to state there: interpolation looks at neighboring rows on both sides, so a gap right at the train/test boundary could borrow a value from the test side. With about 4 rows, the effect is negligible, but say so.
2. Cyclic encodings. Why do sin and cos of day-of-year beat the raw day number? Why do you need both sin and cos? (Hint: sin alone gives the same value in spring and autumn.) Why is raw Year left out completely?

   * To a model, raw day 365 (Dec 31) and day 1 (Jan 1) look maximally far apart, even though they’re physically adjacent. A linear model would treat day 365 as “more” of something than day 1. Putting the day on a circle makes distances between dates match reality.
   * You need both sin and cos because either one alone maps two different dates to the same value. Cos, for example, is identical for late March and early October. Those dates have similar sun angles but different weather. The (sin, cos) pair pins down exactly one point on the circle, so it identifies one date.
   * Year is left out because of the chronological split: the test years never appear in training. A tree model can’t extrapolate, so it treats 2016 as if it were 2015. A linear model extrapolates a trend that doesn’t exist; your EDA showed no trend. For cross-city work it’s worse, since Amherst’s 2018–2020 lies entirely outside the training range.

3\. Clear-sky index. What does a value of 0.3 mean physically? Why is it in the regression set but not the sky set?

* A value of 0.3 means only 30% of the sunlight a cloudless sky would deliver is reaching the ground: thick, overcast cloud.

  * In regression, it’s a legitimate input measured at time t, and a useful one. It describes cloud effects on the same 0–1 scale across seasons and cities, which should help cross-city transfer.
  * In the sky task, it is the label. The classes are defined by thresholds on k, so a model given k just learns two cutoffs and scores 100%, which tells you nothing.

4\. Cloud one-hot. Why must the column list be fixed rather than built from whatever codes appear in each sheet? (Hint: train on Davis, test on Amherst.)

* If you build columns from the codes present, Davis’s training data might have no code-9 rows while Amherst’s has 0.5%. The two tables then have different numbers of columns, or the same number in a different order. In the best case, the code crashes. In the worst case, it runs silently with columns misaligned, so the model reads “code 9” as something else. The same problem can happen within one city if the training period and test period contain different codes. A fixed list guarantees identical columns everywhere, with any unexpected code landing in cloud\_other.

5\. Lags. Why is power\_lag1 at 10:00 a weaker feature than at 12:00? Why do the first 11 rows get dropped for every feature set, even ones without lags?

* At 12:00, power\_lag1 is the 11:30 value: 30 minutes ago, nearly the same sun angle, and probably the same weather. At 10:00, it’s yesterday’s 15:00 value, 19 hours earlier. The sun angle differs (15:00 output is naturally lower), and the weather may have changed completely. Weather persists over 30 minutes but not over 19 hours. A good model can learn to trust lag1 less early in the day by combining it with the time-of-day features.
* The first 11 rows are dropped for every feature set so that all methods train and test on exactly the same rows. That’s what keeps split indices identical across methods, which the spec requires. The cost is one day out of 2,192.

6\. Feature sets. Walk through why each excluded column is excluded from sky. Your EDA leakage result is the justification.

Excluded	Why

clearsky\_index	It is the label.

GHI	The label’s numerator.

Clearsky GHI	The label’s denominator; the spec forbids it explicitly.

DHI, DNI	With zenith kept, DHI + DNI·cos(zenith) rebuilds GHI at R² = 1.0000 (your EDA). Even alone, each carries strong cloud information: direct beam collapses under cloud, and diffuse light rises. Excluding both is the defensible choice.

Output Power and its lags	r = 0.97 with GHI, so it’s effectively GHI. The lags are the previous slot’s sky condition. That isn’t strict leakage, but it turns the task into “copy the last label” instead of “infer the sky from weather.”



What’s kept:



Zenith and Clearsky DHI/DNI describe sun position and a theoretical cloud-free atmosphere, so they carry no cloud information. Together they can rebuild Clearsky GHI, but a denominator without its numerator reveals nothing about the label.

Humidity, dew point, and precipitable water are genuine physical correlates of cloud, which is the signal the task wants you to use.

Cloud Type is the borderline case. NSRDB derives its irradiance from satellite-retrieved cloud properties, so Cloud Type sits upstream of the data that generates the label. It’s allowed, but it’s close. That’s why the sky\_no\_cloud ablation exists, and the accuracy gap between the two sets makes a good analysis point.



\## Block 4: Splits



* Split sizes: 3-year = 8,437 / 1,199 / 2,409; 6-year = 16,863 / 2,409 / 4,829 (train/val/test).
* Test periods: 3-year = May 27 – Dec 31, 2016 (Amherst: 2020); 6-year = Oct 20, 2015 – Dec 31, 2016.
* Capacities: Davis 262.8 kW, Huron 77.0 kW (record the rest as they come up).
* The 6-year test period is winter-heavy, so expect higher errors than a full-year average.
* Cross-city: source trained only before the target’s test dates, so there’s no concurrent-weather leakage.



\## Block 5: Metrics



* Davis 6-year test baselines: mean 0.273, lag11 0.169, lag1 0.084 nRMSE.
* Nowcasting baseline: linear regression on GHI (to run in Block 7).
* Forecasting baseline: persistence lag1 = 0.084.
* regression\_lags uses GHI at time t, so it’s nowcasting with history, not a forecast.



\## Block 6: Labels



1\. Sky labels use fixed thresholds.

The cut points 0.4 and 0.85 come from the spec, so nothing is learned from the data and nothing can leak. A value exactly at a boundary goes to the higher class: 0.4 counts as partly cloudy, and 0.85 as clear. If k ever exceeded 1, it would count as clear, though your EDA showed it never does.



2\. Regime terciles are fit on the training period only.

This is the same rule as the scaler. If you computed terciles on the whole sheet, the cut points would contain information from the test period. Each city gets its own cut points, as the spec says.



As a result, the test set won’t split exactly ⅓ / ⅓ / ⅓. Your 6-year test period is winter-heavy, so expect more “low” rows in test than in training. That’s real distribution shift, and worth a sentence in the report.



3\. A leak guard.

prepare\_classification refuses to build the sky task from any feature set containing GHI, DHI, DNI, Clearsky GHI, the clear-sky index, or power. The self-test proves it by trying regression and checking that it gets rejected. This turns your EDA finding into something the code enforces, not just a note.



4\. Which features the regime task uses.

It uses the regression set, which includes GHI. That’s legitimate, because the label comes from Output Power, not GHI. But with r = 0.97, expect very high scores. The interesting question becomes where it fails: probably near the cut points, where low and medium blur into each other. You’ll see this in the confusion matrices in Block 9.



5\. The baseline to beat is 0.333.

A classifier that always predicts the most common class scores balanced accuracy = 1/3. That’s why balanced accuracy is the headline metric: the same useless classifier would get about 75% raw accuracy on the sky task.



1\. Training and test periods differ, and the difference depends on the sheet.



6-year sheets: the test period is winter-heavy, as predicted. Davis’s test set is 45% “low,” compared with 33% in training.

3-year sheets: the test period runs late May to December, so it’s summer-heavy. Davis, Huron, and Santa Barbara test sets are 81–86% clear, versus 71–76% in training.



So the two Davis sheets have very different test sets: 39% “high” on the 3-year sheet versus 27% on the 6-year sheet. Scores from the two aren’t directly comparable. This is more evidence that the 3yr-vs-6yr ablation must score both models on the same test rows, as noted in Block 4.



2\. “Medium” will probably be the hardest regime class.

Convert the cut points to a fraction of capacity:



City	Medium band (kW)	Medium band (fraction of capacity)

Huron	47.7–60.8	0.62–0.79

Davis	143–212	0.54–0.81



Because the data covers only midday, most readings sit near the top of the range. That makes “low” a huge band from 0 up to about 0.6 of capacity, while “medium” is a narrow slice. Small prediction errors near a cut point will flip “medium” into a neighboring class. Write this prediction down now and check it against the Block 9 confusion matrices. A prediction that turns out right is strong analysis material.



3\. Overcast test samples are scarce in some sheets.

On the 3-year sheets, overcast is only 4–7% of 2,409 test rows. For Huron, that’s about 100 rows. Per-class recall for overcast will be noisy, so mention the sample size wherever you report it.



Amherst is the exception: its sky classes are nearly balanced (25 / 27 / 48%). Its balanced accuracy may come out higher simply because there are more examples of the rare classes, not because the model is better.



* medium will be the hardest regime class.






\## Block 7: first Problem 2 models on Davis


* Davis 6-year, same-city nRMSE: persistence 0.0836, linear on GHI 0.0654, ridge 0.0642 (0.0519 with lags), RF 0.0590 (0.0488 with lags).
* GHI carries nearly all linear information (ridge gains under 2%).
* RF improves MAE about 20% but RMSE only about 8%: large misses remain. Hypothesis: satellite GHI misses local cloud at the array. Check in the Block 8 plot.
* Lags give a 17–19% improvement, more than nonlinearity. Past power likely corrects for errors in the satellite weather data.
* RF seed std ≤ 0.0002, so results are stable.
* Best so far: random forest with lags, nRMSE 0.0488, which is 12.8 kW RMSE and 6.3 kW MAE on a 263 kW array.



\## Decisions log

(date: decision, and why)



date: 10/26/26

decision: using GitHub CLI



date: 10/26/26

decisions:

* Day = 11 slots (10:00–15:00), and data is complete. Lags and windows cross overnight gaps; decide handling in Block 3.
* Cloud Type uses a fixed category list across all cities; merge 9, 10, and 12 into “other.”
* P1 sky-condition features exclude GHI, DHI, DNI, Clearsky GHI, and Output Power (leakage proven: R² = 1.0). Run with and without Cloud Type.
* P2 baseline to beat: linear regression on GHI (r = 0.97).
* Amherst is 2018–2020 and much cloudier: domain shift for P5.
* Metric for P1 is balanced accuracy; overcast (5–9%) is the minority class.



Oct 29: Deep learning framework = Keras/TensorFlow, to match the course textbook (Géron). Set up at the start of week 2.

