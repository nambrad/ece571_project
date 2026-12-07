# STATUS: start here

Deadline: **Wed Dec 9, 11:59 PM.** Last updated: Sat Dec 5 (all experiments done; study sessions 1-5 done; report next).

## Where we are

| Part | Status | Notes file |
|---|---|---|
| Pipeline (load, features, splits, metrics, logger) | Done | blocks_1-7.md |
| Reproducibility (run_all.sh, clean rebuild verified) | Done | README.md (decisions log) |
| Amherst daylight-saving timestamp fix | Done | amherst_timestamp_fix.md |
| **P1** classification: logreg, RF, LightGBM, confusion matrices | Done | p1_classification.md |
| **P1** deep method (MLP classifier) | Done | p1_classification.md |
| **P2** same-city, 5 cities, incl. MLP | Done | p2_regression.md |
| **P2** cross-city zero-shot from Davis | Done | p2_regression.md |
| **P2** forecasting variant (LSTM vs persistence) | Done | p2_regression.md |
| **P3** dimension reduction | Done | p3_dimension_reduction.md |
| **P4** semi-supervised | Done | p4_semi_supervised.md |
| **P5** transfer learning | Done | p5_transfer.md |
| Study sessions 1-5 | Done | LEARNING.md, learning_answers.md |
| Comparison with the source paper (Sauter et al. 2023) | Done (incl. GRU) | paper_comparison.md |
| Report skeleton (LaTeX, Overleaf) | Done; prose to write | report/main.tex |
| 3yr vs 6yr ablation (+ start-year sweep) | Done | p2_regression.md (last section) |
| Final full rerun (run_all.sh) | Done Dec 6-7: ~6 h, commit 89e08b1; all 1,541 values identical to before (max diff 1e-14); +2 rows (MLP on raw Amherst) | results/run_all_log.txt |
| Report (8-12 pages) | To do | drafted from these notes |
| Video (8-12 min) | To do | |

## Plan to the deadline

| When | What |
|---|---|
| Nov 16-23 | ~~P2 forecast, P1 MLP, P3~~ done (ahead of plan) |
| Nov 24-30 | ~~P4, P5~~ done |
| Dec 1-5 | Study sessions 1-5 (LEARNING.md); write each report section right after its session |
| Dec 6 | Final rerun (overnight), finish report |
| Dec 7-8 | Video |
| Dec 9 | Submit |

## The headline findings so far (for report and video)

**One-sentence story:** what limits prediction here is the information in the data (its
quality, relevance, similarity to the target), not the choice of model. Four themes:
A. check the data first (1, 4) - B. information beats complexity (2, 7, 8, 9) -
C. similarity decides what transfers (5, 10, 11) - D. hard cases are data properties (3, 6).
Claim / evidence / why for each: learning_answers.md, Session 5 Q4.

1. **Amherst clock defect:** power logged in daylight-saving time, weather in standard
   time. Fixing it improves weather-based models 22-23%; persistence (no weather) does
   not improve, which proves the cause. (amherst_timestamp_fix.md)
2. **Past power is worth more than model complexity:** adding lags beats switching from
   linear to trees in every city (11-44% gain). (p2_regression.md)
3. **Partly cloudy is the hardest condition** in both P1 and P2. (p1, p2 notes)
4. **Neural nets extrapolate, trees don't:** Amherst snow pushes Surface Albedo to 68
   standard deviations beyond Davis; the transferred MLP predicts 2x capacity until
   inputs are clipped to the training range. (p2_regression.md)
5. **Panel orientation limits transfer:** Santa Barbara's output per unit sunlight falls
   35% through the day, La Jolla's rises 37%, Davis is flat; Santa Barbara transfers
   worst. (p2_regression.md)
6. **Forecasting:** with no future weather, trained models beat persistence by 21-24%
   (Davis); LightGBM best, LSTM ties ridge. Knowing current weather is worth another
   ~26%. The first LSTM over-fit; fewer, better inputs fixed it. (p2_regression.md)
7. **Trees beat neural networks throughout P1 and P2** on this small tabular data; the
   MLP at best ties (Amherst sky 0.818). The hardest classes (medium regime, partly
   cloudy) are hardest for EVERY model: a property of the data. (p1, p2 notes)
8. **Better reconstruction does not mean better prediction (P3):** the autoencoder
   reconstructs inputs ~10x better than PCA, yet PCA predicts power better. Compression
   never beats raw features (16 of 25-33 components needed for 90% variance).
   (p3_dimension_reduction.md)
9. **Unlabeled data did not help (P4):** self-training and unsupervised pretraining are
   slightly worse than supervised at every label fraction. Labels are not the
   bottleneck: with 2% of labels (385 rows) the forest is only ~10% worse than with all
   of them. Few labels also made the MLP unstable until weight decay was added.
   (p4_semi_supervised.md)
10. **Transfer helps most when target data is scarcest, but the free baseline is strong
   (P5):** with 10 Amherst rows, fine-tuning the Davis network beats any model trained
   on those rows alone by 17% (0.148 vs 0.178) and is 5x more stable; yet the Davis
   model used unchanged (0.136) is better still, and fine-tuning only wins outright from
   100 rows. Capacity normalization already aligns the cities (recalibration learns
   a ~ 1, b ~ 0). Amherst-specific difficulty (snow, cloud) does not transfer: even all
   8,524 Amherst rows only reach 0.120. Settings were chosen on Huron, never Amherst.
   (p5_transfer.md)
11. **More history helps only if the past resembles the present (3yr vs 6yr):** same end
   date, same test rows, only the start differs. Trees gain 4-5% in Davis and La Jolla,
   nothing in Huron, and LOSE 12-13% in Santa Barbara, where every extra older year hurts.
   Santa Barbara's weather-to-power relationship drifted (GHI-power correlation 0.82 in 2011
   vs ~0.72 later) while its clear-sky behavior stayed the same: concept drift, consistent
   with the coastal marine layer. (p2_regression.md, last section)

## How each block works now

1. I put the script in your folder and tell you the command and how long it takes.
2. You run it and tell me when it finishes.
3. I read the results, explain them, and update the notes file AND this page.
4. You commit and push.
