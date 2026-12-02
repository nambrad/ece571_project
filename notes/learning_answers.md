# My answers to the learning questions

Write in your own words, short is fine. Then tell me the session is ready to check.

## Session 1: the data and the pipeline (most important)

*Worked through in chat, Dec 1-2. Written from your answers plus my corrections. Edit freely.*

**Q1.** Why would a random 80/20 split give a misleadingly good score on this data?

> Neighboring half-hours and days are strongly correlated (same weather system, season,
> panel condition). With random rows, the test row at 12:30 has 12:00 and 13:00 in
> training, so the model nearly copies its neighbors: the score measures memorization,
> not prediction of an unseen future. We cut in time order: test = last 20% of days.

**Q2.** Why does the split happen at a day boundary? What would go wrong mid-day?

> (Filled in by me, check it.) Every part starts at 10:00, so the 11-slots-per-day grid
> holds in each part and no day is split between train and test. A mid-day cut would put
> the same day's weather in both training and test (a small leak of that day's
> conditions), and the test would start at an odd slot. splits.py asserts the test
> starts at 10:00.

**Q3.** What is the validation split used for, and why must test never be used for it?

> Validation is used to make decisions: when to stop training a network (early
> stopping), which LSTM setup to keep. It is a dress rehearsal for the test, so it must
> look like the test: the END of the training period, a short "future" the model has
> not seen. Random validation days would sit between training days and reward
> memorizing. If test were used for decisions, the final score would be tuned to the
> test and no longer an honest estimate.

**Q4.** Why is the scaler fit on training rows only? Give the concrete leak if it were not.

> The scaler (mean/std per input column) is fit on train_full rows only and then applied
> to val and test. If it were fit on all years, the mean and std of 2016's weather would
> shape how every training row is scaled: the model would see a summary of the future.
> Small effect here, but in real use you cannot compute statistics on data that does not
> exist yet. (Note: the scaler is fit on train + val, so validation scores are very
> slightly optimistic; test is untouched.)

**Q5.** Why are missing targets interpolated instead of dropped? (Think about `power_lag11`.)

> Lags are row shifts (shift(11)), which only mean "same time yesterday" if every day
> has exactly 11 rows. Dropping 12:00 and 12:30 on one day would make the next day's
> 12:00 lag11 point at 11:00 of the gap day, and EVERY row of the next day would be
> 2 slots off, silently. So gaps of up to 2 slots are filled on a
> straight line (e.g. 40 -> 45, 50 -> 55), flagged power_interpolated = True, and those
> rows are never scored in the test. Longer gaps crash on purpose.

**Q6.** Why must the Cloud Type one-hot columns come from a fixed list? Give the cross-city example that would break otherwise.

> Models match columns by position, not by name. If Amherst had a code Davis never has,
> Amherst's table would have one more column and the Davis model would crash. Worse: if
> both had the same number of codes but different ones, column 17 would mean code 7 in
> Davis and code 8 in Amherst, and every prediction would be silently wrong. The fixed
> CLOUD_CODES list gives every city the same columns in the same order; unseen codes go
> to cloud_other.

**Q7.** Why are sin AND cos both needed for time of day? Why is raw Year left out?

> Together they place each time on a circle (a clock), so every time gets a unique point
> and 23:59 sits next to 00:01. One alone repeats values: cos is the same for 10:00 and
> 14:00 (-0.866), so cos alone cannot tell morning from afternoon (sin alone has the same
> problem around 6:00 and 18:00). Morning vs afternoon matters: panel orientation makes
> Santa Barbara fall and La Jolla rise through the day. Raw Year is left out because test
> years never appear in training, so the model could only learn useless or misleading
> per-year patterns.

**Q8.** What does `target_valid` mean, and which sheet has rows where it is False? Why?

> False = the row has no real power reading to train or score on. Only the aligned
> Amherst sheet has such rows (1,428): on daylight-saving days the fix pairs each weather
> row with the power 60 min later, and 14:30 / 15:00 would need readings at 15:30 / 16:00,
> which are not in the data. The rows are kept (grid and lags intact) but never used as
> targets.

**Q9.** Explain the Amherst timestamp defect in 3 sentences, including how persistence proved the cause.

> Amherst's power meter logs local clock time (EDT in summer), while the NSRDB weather
> uses standard time all year, so from March to October "12:00 power" really belongs with
> "11:00 weather" (best alignment shift -60 min in exactly those months, 0 in winter, all 3
> years). We fixed it by pairing each weather row with the power reading 60 min later on
> daylight-saving days, which raised the GHI-power correlation from 0.80 to 0.86 and
> improved weather-based models 22-23%. Persistence, which uses only past power and no
> weather, did not improve: it is the control group, showing the gain came from re-pairing
> power with weather and not from changing the power data.

**Q10.** If someone says "your nRMSE of 0.047 means 4.7% error", what exactly is it 4.7% of?

> Of capacity: the highest power reading in the training period (Davis 262.8 kW), so
> RMSE = 0.047 x 262.8 = 12.3 kW. Not 4.7% of each reading and not of the average; the
> average output is well below the peak, so relative to a typical reading the error is
> larger. Capacity is a training-period max, not a physical limit, so a test value can
> exceed 1 (it did not here: test maxima 0.96-0.99); network outputs are capped at 1.1.

## Session 2: metrics, logging, and Problem 1

*Worked through in chat, Dec 2. Written from your answers plus my corrections. Edit freely.*

**Q1.** A model always predicts "clear". What are its accuracy and balanced accuracy on Davis?

> About 70% of Davis test rows are clear, so accuracy = 0.70. Recalls: clear 1.0,
> partly 0, overcast 0; balanced accuracy = mean recall = 1/3 = 0.333. Accuracy makes a
> useless model look decent; balanced accuracy exposes it. 0.333 is the floor every
> P1 table starts from (the "majority" method).

**Q2.** Why can two models have the same balanced accuracy but different macro-F1? Use the Davis logistic regression vs random forest overcast numbers.

> Balanced accuracy averages recall only; macro-F1 also uses precision (F1 = 2PR/(P+R)).
> Davis sky: both 0.764 balanced accuracy, but logreg predicts overcast for 868 rows when
> only 535 are truly overcast: precision 446/868 = 0.51 vs RF 343/601 = 0.57. Logreg
> catches the overcast rows (recall .83) but raises more false alarms, so macro-F1 is
> 0.713 vs 0.733. Balanced class weights push its linear boundary toward the rare class.
> Report both metrics.

**Q3.** Which input columns are banned from the sky task, and the evidence for each ban?

> The label is k = GHI / Clearsky GHI, so:
> - clearsky_index IS the label's input (the model would read off the thresholds).
> - GHI with Clearsky GHI lets a model recompute k.
> - DHI, DNI: DHI + DNI*cos(zenith) rebuilds GHI exactly (EDA: R^2 = 1.0000) and zenith
>   is allowed, so banning GHI alone is not enough.
> - Output Power and lags: power follows sunlight (r ~ 0.97 with GHI), and lags show the
>   sky a moment ago, which persists.
> Clearsky GHI alone carries no cloud information (pure sun geometry); banning it is a
> cautious choice. The guard in labels.py raises an error if a sky feature set contains
> any banned column. What is left asks the real question: can OTHER weather predict the
> sky?

**Q4.** Why are regime cut points (terciles) computed on the training period only?

> (1) Leak: test-period power would define the classes. (2) The test shares would be
> exactly 1/3 each by construction, a balance real use never gives. With training
> cut points, test shares fall however the future falls (Amherst's summer-heavy test
> period has more "high"). You cannot define classes from data that does not exist yet.

**Q5.** Why is "medium" the hardest regime class? Why does that hold for EVERY model?

> Medium has two boundaries (low|medium|high), so it can be confused in both directions;
> low and high have one neighbor each, and the medium power band is narrow. It is the
> hardest for logreg, RF, LightGBM and the MLP, four very different learners, so the
> difficulty is in the DATA (the weather inputs do not separate medium from its
> neighbors; e.g. hot summer panels turn high-looking weather into medium power), not in
> any one method. More tuning or a fancier model will not fix it.

**Q6.** What does the Cloud Type ablation measure, and what did it show?

> It removes the Cloud Type input columns (sky vs sky_no_cloud) and measures the drop.
> Best balanced accuracy: Davis 0.764 -> 0.657, Amherst 0.818 -> 0.596. Cloud Type carries
> much of the sky information, which is suspicious: NSRDB's satellite cloud
> classification also feeds the GHI calculation, so Cloud Type is almost another encoding
> of the label (not a strict leak, so both numbers are reported). The no-Cloud-Type
> number is the honest answer to "can ordinary weather predict the sky?". Bigger drop in
> Amherst: in a cloudier climate Cloud Type is more informative.

**Q7.** What does `class_weight="balanced"` do mathematically?

> Each row of class c gets weight n / (n_classes x n_c). Example, 100 rows: clear 70 ->
> 10/21 = 0.48, partly 20 -> 5/3 = 1.67, overcast 10 -> 10/3 = 3.33. Total per class
> (weight x rows) = 33.3 each: every class counts equally in training, matching
> balanced accuracy, which counts every class's recall equally.

**Q8.** Why does `runs.jsonl` record the git commit, and what does "-dirty" mean?

> Every run appends one line to runs.jsonl (append-only: nothing is overwritten), stamped
> with the commit of the code that produced it. "-dirty" = the code had uncommitted edits,
> so the exact code is not in git and the number cannot be reproduced from the repository.
> results.csv is rebuilt from the log keeping only the latest run per experiment and seed,
> so a rerun after a bug fix replaces the summary while the log keeps the history.
> Rule: commit BEFORE every run (the final rerun must start from a clean commit).

## Session 3: Problem 2 (the core task)

**Q1.** Explain the two-phase training recipe and why phase 2 retrains from scratch.

> 

**Q2.** Why is linear-on-GHI the right baseline for nowcasting but persistence for forecasting?

> 

**Q3.** Lags helped more than nonlinearity. What do past power readings know that the satellite weather does not?

> 

**Q4.** Why did the transferred MLP predict 2x capacity in Amherst, and why are trees immune? Why is clipping inputs to the training range legitimate?

> 

**Q5.** Why does Santa Barbara transfer worst? What evidence supports panel orientation?

> 

**Q6.** What exactly does a forecast window contain, and what is deliberately excluded?

> 

**Q7.** The first LSTM over-fit. What fixed it, and why was the fix chosen on validation?

> 

**Q8.** Why do trees beat neural networks on this data?

> 

## Session 4: Problems 3 and 4

**Q1.** What does "unsupervised" mean for the reducers, and why fit them on training rows only?

> 

**Q2.** The autoencoder reconstructs 10x better than PCA but predicts power worse. Why?

> 

**Q3.** How did we justify d? Why is there no elbow in explained variance?

> 

**Q4.** Why do P4 lags have to be excluded?

> 

**Q5.** Explain self-training in 3 steps. Why didn't it help here?

> 

**Q6.** Why did pretraining hurt most with few labels? Connect it to P3.

> 

**Q7.** Why did the network need weight decay with 2% labels?

> 

**Q8.** "Labels are not the bottleneck": what number supports this?

> 

## Session 5: Problem 5 and the whole story

**Q1.** Why must settings be chosen on Huron, not Amherst? What would go wrong otherwise?

> 

**Q2.** Why did recalibration learn a ~ 1 and b ~ 0? What does that say about normalization?

> 

**Q3.** What transferred from Davis to Amherst, and what did not?

> 

**Q4.** For each headline finding in STATUS.md: one sentence of claim, one of evidence, one of why. This becomes the Discussion section and the video's core.

> 
