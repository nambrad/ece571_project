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

*Worked through in chat, Dec 3. Written from your answers plus my corrections. Edit freely.*

**Q1.** Explain the two-phase training recipe and why phase 2 retrains from scratch.

> One epoch = one pass over the training rows. Too few epochs: under-fitting; too many:
> the network memorizes the training rows (passes the practice exam, fails the real one).
> Phase 1: train on the TRAIN split, check validation loss after every epoch, stop when it
> has not improved for 15 epochs, keep the best epoch (Davis: 151). Phase 2: build a fresh
> network (same seed) and train on train + validation for exactly that many epochs. The
> phase-1 network never learned from the validation months (Mar-Oct 2015), the most recent
> data right before the test period (Oct 2015 on), so it would waste the most relevant
> data. Phase 1 had to hold them out to decide when to stop; once 151 is known they can be
> used. Same recipe as every scikit-learn model: fit on train_full, test once.

**Q2.** Why is linear-on-GHI the right baseline for nowcasting but persistence for forecasting?

> A baseline is the simplest rule that uses only what you have at prediction time.
> Nowcasting (power at 12:00, knowing 12:00 weather): "more sunlight, more power",
> power = a*GHI + b. Forecasting (power at 13:00 from 12:00): 13:00 GHI has not happened,
> so linear-on-GHI is impossible; the simplest rule left is "13:00 will be like now"
> (persistence). Allowed in a forecast: past weather and power, and "future-known" values
> that depend only on clock and calendar (time of day, day of year, sun angle, clear-sky
> values at 13:00). Not allowed: 13:00 weather.

**Q3.** Lags helped more than nonlinearity. What do past power readings know that the satellite weather does not?

> Davis, from ridge without lags (0.0642): nonlinear (LightGBM) 0.0574 = 11% better;
> lags (ridge + lags) 0.0519 = 19% better. Same in every city (11-44%). The satellite
> estimates sunlight for a pixel several km wide and cannot see THIS array: dust/soiling,
> snow on the panels, a broken panel or tripped inverter, a systematic satellite bias for
> this spot. These change slowly (days/weeks), so yesterday's and the last hour's power
> reveal them. That is why lags helped evenly on clear and cloudy rows (-22% / -15% /
> -16%). Example: dust cuts output 10%; satellite says clear sky; linear-on-GHI predicts
> too high, the lag model adjusts down. Amherst Oct 2020 snow: linear-on-GHI predicted
> 20-30 kW, true ~0, RF + lags ~0.

**Q4.** Why did the transferred MLP predict 2x capacity in Amherst, and why are trees immune? Why is clipping inputs to the training range legitimate?

> Snow: Amherst Surface Albedo reached 67.7 Davis standard deviations above the Davis
> mean; the 6% of rows beyond the Davis range caused 91% of the MLP's error (nRMSE 0.407,
> predictions up to 2x capacity). A tree outputs the average of a training leaf, so an
> albedo beyond the Davis max lands in the highest-albedo leaf: it can never output a
> value it did not see in training. A ReLU network is made of straight pieces and keeps
> its last slope beyond the training range. Example: Davis albedo 0.10-0.30, slope +0.15
> per 0.10, 0.60 at 0.30: at 0.80 the network says 0.60 + 5*0.15 = 1.35 (above capacity);
> the tree says ~0.60. Clipping each input to the Davis TRAINING min/max uses only source
> training information (no Amherst data, no test data), and it is the right range: it keeps
> inputs inside the region the model learned. Amherst MLP 0.407 -> 0.136; trees unchanged.
> The remaining snow error is fixed by lags, not clipping.

**Q5.** Why does Santa Barbara transfer worst? What evidence supports panel orientation?

> Transfer cost (Davis model / own model): Amherst 1.13, La Jolla 1.28, Huron 1.41, Santa
> Barbara 1.76. Distance does not predict it (Amherst is farthest, transfers best). GHI is
> sunlight on a FLAT surface; panels are tilted. Clear-sky power per unit GHI: Davis flat
> through the day (0.99 / 0.98 / 0.99); Santa Barbara falls 35% from 10:00 to 15:00;
> La Jolla rises 37%. Consistent with east-facing panels in Santa Barbara (catch the
> morning sun head-on) and west-facing in La Jolla, or with shading; no site metadata to
> confirm, so "consistent with". The Davis model learned "same sunlight, same power at any
> time", so it predicts Santa Barbara afternoons too high. A Santa Barbara model learns the
> pattern through the time-of-day features (tod_sin/tod_cos).

**Q6.** What exactly does a forecast window contain, and what is deliberately excluded?

> To predict power at t: the 12 previous steps t-12..t-1 (weather AND power), plus the
> future-known features at t (time of day, day of year, sun angle, clear-sky values).
> Excluded: measured weather at t (GHI, clouds, temperature): that would be nowcasting.
> Results (skill vs persistence): Davis LightGBM 0.0632 (24%), ridge 21%, LSTM 21%;
> Amherst LightGBM 0.1389 (18%). Not knowing the current weather costs ~26% (Davis best
> nowcast with lags 0.0468 vs best forecast 0.0632; Amherst the same).

**Q7.** The first LSTM over-fit. What fixed it, and why was the fix chosen on validation?

> First LSTM: all 39 inputs per step (28,737 weights). After epoch 14 training loss kept
> falling while validation rose: it was memorizing the practice exam; on test it was worse
> than persistence. Dropout and a smaller LSTM made it worse. Fix: 7 key inputs per step
> (power, GHI, DNI, DHI, clear-sky index, Clearsky GHI, temperature), future-known features
> joined after the LSTM: 6,465 weights, validation 0.0655. Fewer, better inputs beat a
> bigger or more regularized network. Chosen on VALIDATION because every test score is
> true error + luck: if 4 equally good versions score 0.064/0.066/0.067/0.068 on test,
> picking by test reports 0.064, but on a new year it would score ~0.066. Choosing on
> validation and testing once keeps that selection luck out of the reported number.

**Q8.** Why do trees beat neural networks on this data?

> Evidence: the MLP never beat the best tree in any of 5 cities, nor in forecasting (the
> LSTM tied ridge). Reasons: (1) small tabular data (~19k rows, 30 columns of different
> meaning): trees build sharp one-column rules ("GHI > 600 and Cloud Type = 3"), networks
> must assemble them from smooth pieces and need more data; (2) trees ignore useless
> columns; (3) networks need tuning we did not do (scope cut), visible in their larger
> seed std (up to 0.005 vs <= 0.001). Known result: Grinsztajn, Oyallon & Varoquaux,
> NeurIPS 2022, "Why do tree-based models still outperform deep learning on typical
> tabular data?" (see references.md)

## Session 4: Problems 3 and 4

*Worked through in chat, Dec 3. Written from your answers plus my corrections. Edit freely.*

**Q1.** What does "unsupervised" mean for the reducers, and why fit them on training rows only?

> Unsupervised = PCA, Kernel PCA and the autoencoder never see power or the sky labels;
> they only look at the inputs. They are still fit on the training period only, for the
> same reason as the scaler: statistics of future inputs must not shape how training rows
> are represented (that would put information about the future into the model).

**Q2.** The autoencoder reconstructs 10x better than PCA but predicts power worse. Why?

> Power, d = 10: AE rebuilds the inputs with error 0.06 vs PCA 0.52, but predicts power
> worse (0.0586 vs 0.0564), and PCA is better at every d (d = 2: 0.0719 vs 0.0883). Many
> inputs move together on a sunny day (GHI, DNI, clear-sky index, lags): one underlying
> "how sunny" pattern. PCA's first direction is that pattern, which is what predicts
> power. The AE is scored on rebuilding all 33 columns equally, so it spends some of its
> 10 slots on wind direction and cloud flags that barely matter for power. A reducer's
> goal (keep the inputs) is not the task's goal (predict power).

**Q3.** How did we justify d? Why is there no elbow in explained variance?

> The explained-variance curve rises smoothly with no elbow: d = 10 keeps 74%, and 90%
> needs 16 of 33 components, so the inputs are not very redundant. The hold-out
> reconstruction error does have a knee at d = 10-11, so d = 10 is the best of the spec's
> values (2, 5, 10) for every reducer. Compressing to 10 throws away 26% of the input
> variation, some of which carried power information, so losing accuracy is expected.
> Since nothing beats raw (0.0468), the recommendation is not to compress these features.

**Q4.** Why do P4 lags have to be excluded?

> Lags are past power readings, i.e. labels. The P4 scenario is that power sensors fail;
> when they do, the lags are missing too. Keeping them would give the "unlabeled" rows
> label information.

**Q5.** Explain self-training in 3 steps. Why didn't it help here?

> (1) Train a random forest on the labeled rows. (2) Predict the unlabeled rows and keep
> those its 300 trees agree on most (lowest spread) as pseudo-labels. (3) Retrain on real
> labels + pseudo-labels (2 rounds). It did not help (e.g. 2%: 0.0664 vs RF 0.0651)
> because there was little room: the whole gap from 2% to 100% labels is only
> 0.0651 - 0.0590 = 0.0061, the most any SSL method could recover. And pseudo-labels are
> the forest's own guesses: no new information, and their small errors make it slightly
> worse.

**Q6.** Why did pretraining hurt most with few labels? Connect it to P3.

> Pretraining starts the MLP from an autoencoder's encoder, trained to rebuild all inputs
> (P3: that is not what predicts power). Training on labeled rows must move the weights
> away from that start. With 19,272 rows there are enough examples to override it (50%:
> -0.0002); with 385 rows there are not, so the network stays close to a start that points
> the wrong way (2%: -0.0139). Like a map drawn for a different trip: with many directions
> you redraw it, with few you follow the wrong map.

**Q7.** Why did the network need weight decay with 2% labels?

> With only 385 rows the plain MLP fit noise with large weights and swung to extreme
> outputs: up to 16x capacity, nRMSE 0.41-0.52 (worse than predicting the mean). Weight
> decay (L2 penalty, 1e-3) pushes the weights to stay small, which keeps the fit smooth:
> nRMSE ~0.08. Outputs were also capped at 0-110% of capacity.

**Q8.** "Labels are not the bottleneck": what number supports this?

> RF with 2% of labels (385 rows) scores 0.0651; with 100% (19,272 rows) 0.0590: only ~10%
> worse with 50x fewer labels. Extra labels, real or pseudo, have little left to add.

## Session 5: Problem 5 and the whole story

*Worked through in chat, Dec 4-5. Written from your answers plus my corrections. Edit freely.*

**Q1.** Why must settings be chosen on Huron, not Amherst? What would go wrong otherwise?

> Fine-tuning needs settings (steps, learning rate, all layers or only the last). With
> k = 10 there is no Amherst validation data, and the Amherst test set is off-limits:
> picking the best of 5 settings by Amherst test score builds luck into the reported
> Amherst number (Session 3: version A scores 0.064 by luck, true 0.066). So Huron played
> the "new plant": k Huron rows, each setting scored on Huron's VALIDATION split, best one
> used unchanged on Amherst, whose test is used once. Limitation: the choice did not fully
> carry over. On Huron, fine-tuning with 10 rows beat no fine-tuning (0.053 vs 0.067); on
> Amherst it did not (0.148 vs 0.136). Fine-tuning nudges the network toward the 10 rows:
> Huron's are clean and Davis-like; Amherst's may include snow, outages, cloud bursts, so the
> nudge follows noise. A development target should resemble the real target (a snowy,
> cloudy site; none in the data).

**Q2.** Why did recalibration learn a ~ 1 and b ~ 0? What does that say about normalization?

> Recalibration fits Amherst power = a x (Davis prediction) + b on the k rows. From 50 rows
> on: a = 0.99 / 1.03 / 1.02, b ~ -0.01, i.e. "keep the Davis prediction as it is". Each
> city's power is divided by its own capacity (training-period max: Davis ~263 kW, Amherst
> ~132 kW), so both are on the same 0-to-1 "fraction of peak" scale and Davis predictions
> already land on Amherst's scale. So recalibration cannot beat zero-shot; at k = 10 its two
> numbers over-fit 10 noisy rows (a = 0.81) and make it worse. Same reason linear-on-GHI
> transferred to Amherst with no loss in P2 (ratio 0.99): "fraction of capacity follows
> sunlight" is shared physics.

**Q3.** What transferred from Davis to Amherst, and what did not?

> Transferred: how power follows sunlight, in capacity units. With 10 rows the fine-tuned
> Davis network (0.148) beats every model trained on those rows alone (best 0.178) by 17%
> and is ~5x more stable across seeds; at k = 100 it beats both baselines (0.133). Did not
> transfer: Amherst-specific effects. Every method has nearly the same error by sky type
> (overcast ~0.09, partly/clear ~0.15), and even all 8,524 Amherst rows only reach 0.120
> vs Davis 0.057 (same features). The remaining error comes from things no input records
> (snow on the panels, outages); Davis has no snow, so Davis knowledge cannot remove it.
> Only new inputs (snow depth, maintenance logs) could. With 1,000 local rows, local wins
> (ridge 0.127 vs fine-tune 0.129).

**Q4.** For each headline finding in STATUS.md: one sentence of claim, one of evidence, one of why.

> Draft material for the Discussion; rewrite in your own words. Grouped into 4 themes.
> One-sentence summary: what limits prediction here is the information in the data (its
> quality, relevance, similarity to the target), not the choice of model.
>
> **A. Check the data first**
> 1. Claim: Amherst power and weather were logged on different clocks. Evidence: best
>    alignment shift -60 min in exactly the DST months; fixing it improved weather models
>    22-23% while persistence did not move. Why: persistence uses no weather, so it is the
>    control; only re-pairing power with weather explains the gain.
> 4. Claim: neural networks extrapolate, trees do not. Evidence: Amherst snow albedo 68 sd
>    beyond Davis; MLP 0.407 (up to 2x capacity) -> 0.136 after clipping; trees unchanged.
>    Why: a tree outputs averages of training leaves; a ReLU network continues straight
>    lines beyond the training range.
>
> **B. Information beats complexity**
> 2. Claim: past power is worth more than model complexity. Evidence: Davis, from ridge
>    0.0642: nonlinear 0.0574 (11%), lags 0.0519 (19%); 11-44% in every city. Why: lags
>    carry array-specific facts (dust, snow, bias) the satellite cannot see.
> 7. Claim: trees beat networks throughout. Evidence: MLP never beat the best tree in 5
>    cities, P1, or forecasting. Why: small tabular data with sharp one-column rules;
>    networks need more data and tuning (Grinsztajn et al. 2022).
> 8. Claim: compression never helped, and reconstruction is not prediction. Evidence: best
>    compressed 0.0564 vs raw 0.0468; AE rebuilds inputs 9x better than PCA but predicts
>    power worse. Why: inputs are not redundant (90% variance needs 16 of 33); a reducer
>    keeps the inputs, not what predicts power.
> 9. Claim: unlabeled data did not help. Evidence: RF with 2% labels 0.0651 vs all 0.0590;
>    SSL gains <= 0. Why: labels are not the bottleneck (max possible gain 0.006); pseudo-
>    labels add no new information; pretraining starts from an input-rebuilding solution.
>
> **C. Similarity decides what transfers**
> 5. Claim: panel orientation limits transfer more than distance. Evidence: transfer cost
>    Santa Barbara 1.76 (nearby) vs Amherst 1.13 (farthest); SB output per unit sunlight
>    falls 35% through the day, Davis flat. Why: GHI is sunlight on a flat surface, panels
>    are tilted; a Davis model learned "same sunlight, same power at any hour".
> 10. Claim: transfer helps most when target data is scarcest, but a well-normalized source
>    model is a strong free baseline. Evidence: k = 10 fine-tune 0.148 vs few-shot 0.178,
>    but zero-shot 0.136; fine-tuning wins outright only at k = 100. Why: capacity
>    normalization already aligns cities; 10 noisy rows mislead more than they teach.
> 11. Claim: more history helps only if the past resembles the present. Evidence: same end
>    date and test rows: Davis -5%, La Jolla -4%, Huron 0%, Santa Barbara +12-13%; every
>    older SB year hurts. Why: SB's weather-to-power relationship drifted (correlation 0.82
>    in 2011 vs ~0.72 later) while its clear-sky behavior did not.
>    Common thread of C: the model learned from data unlike what it predicts, and no input
>    column records the difference (panel direction, drift, snow).
>
> **D. Hard cases are properties of the data**
> 3. Claim: partly cloudy is the hardest condition. Evidence: Davis 19% of rows, 47% of
>    squared error; lowest sky recall in P1 without Cloud Type (0.30-0.48). Why: broken
>    cloud changes output within minutes and satellite GHI (km-scale) cannot place the gaps.
>    Medium regime and partly cloudy are hardest for EVERY model: a data property.
> 6. Claim: not knowing the current weather costs ~26%. Evidence: Davis best nowcast 0.0468
>    vs best forecast 0.0632 (Amherst the same); trained forecasts still beat persistence by
>    21-24%. Why: current sunlight is the strongest single input; history only partly
>    replaces it.
