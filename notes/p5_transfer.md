# Problem 5: Transfer learning (Nov 30)

Script: experiments/p5_transfer.py. Source: Davis 6yr. Target: Amherst (timestamp-aligned).
Development target for choosing settings: Huron 6yr.
Figure: figures/p5/transfer_curve.png.
Tables: results/p5_summary.csv (all methods), results/p5_gain_table.csv (gains),
results/p5_dev_selection.csv (every setting tried on Huron).
Laptop run Nov 30, commit 90ed82b, ~22 min.

## Question
Davis has 6 years of labeled data. Amherst is treated as a NEW site with only k labeled
rows. Does starting from what was learned at Davis beat learning from the k rows alone?

## Design
- Features "regression" (no lags: lags are past power readings, i.e. more target labels).
- Every method sees inputs scaled with the DAVIS scaler; power is divided by each city's
  own capacity (Amherst: max of its training period), so nRMSE is comparable.
- k labeled rows are drawn at random from Amherst's TRAINING period (new draw per seed);
  everything is scored on Amherst's full TEST period (2,091 rows).
  k = 10, 50, 100 (spec) and 1000 (to show the trend). 3 seeds.
- Baselines to beat:
  - zero-shot: the Davis LightGBM and Davis MLP used on Amherst unchanged
  - few-shot: linear-on-GHI, ridge, and a small MLP trained ONLY on the k Amherst rows
- Transfer methods (one classical, one deep):
  - recalibration: keep the Davis LightGBM; fit power = a * davis_prediction + b on the
    k rows (2 numbers, so it cannot over-fit much)
  - fine-tuning: copy the Davis MLP, keep training it on the k rows (Geron ch. 11,
    "Reusing Pretrained Layers")
- Ceiling: LightGBM on ALL 8,524 Amherst training rows ("plenty of local data").
- gain = nRMSE(baseline) - nRMSE(transfer); positive = transfer helped.

## Setup lesson: settings chosen on a development target, never on Amherst
With k = 10 there is no Amherst validation data, and Amherst's test period must never
drive choices. So settings were chosen on a different city: the same Davis models were
transferred to Huron (k rows from Huron's train split, scored on Huron's VALIDATION
split), and the best setting per k was then used unchanged on Amherst.
- Fine-tuning recipe, options: none (= zero-shot); all layers, Adam 1e-4, 30 or 100
  steps; output layer only ("head"), Adam 1e-3, 100 or 300 steps.
  Chosen: **all layers, 1e-4, 100 steps at every k** (Huron k=100: 0.0474 vs none 0.0666).
- Few-shot MLP length, options: 300 / 1k / 3k / 10k / 30k gradient steps.
  Chosen: 30k at every k, BUT 10k vs 30k differ by < 0.0011 at every k: training has
  converged, so the few-shot baseline is not handicapped by being under-trained.
- History: the first version gave the few-shot MLP only 300 steps (unfair baseline,
  inflated transfer gain). The grid kept choosing its longest option, so it was extended
  until the curve flattened. Also: with k = 10, Keras ran 10,000 one-batch "epochs"
  (18x slower); the script now streams the k rows as one long reshuffled epoch.

## Results (nRMSE on Amherst test, mean +/- std of 3 seeds)
Zero-shot: LightGBM 0.1365, MLP 0.1355. Ceiling (all 8,524 rows): 0.1199.

| k | linear GHI | ridge | few-shot MLP | recalibration | fine-tune |
|---|---|---|---|---|---|
| 10 | 0.1782 ± 0.039 | 0.2421 ± 0.050 | 0.2188 ± 0.050 | 0.1873 ± 0.045 | **0.1479 ± 0.009** |
| 50 | **0.1328 ± 0.000** | 0.1773 ± 0.027 | 0.1760 ± 0.026 | 0.1374 ± 0.001 | 0.1361 ± 0.007 |
| 100 | 0.1365 ± 0.003 | 0.1497 ± 0.005 | 0.1668 ± 0.015 | 0.1405 ± 0.006 | **0.1326 ± 0.004** |
| 1000 | 0.1337 ± 0.002 | **0.1267 ± 0.003** | 0.1282 ± 0.003 | 0.1379 ± 0.001 | 0.1292 ± 0.001 |

Gain of the best transfer method (always fine-tuning):
| k | vs best few-shot | vs best zero-shot (0.1355) |
|---|---|---|
| 10 | **+0.030** (vs linear GHI 0.1782) | -0.012 |
| 50 | -0.003 (vs linear GHI 0.1328) | -0.001 |
| 100 | **+0.004** (vs linear GHI 0.1365) | **+0.003** |
| 1000 | -0.003 (vs ridge 0.1267) | +0.006 |

Recalibration learned: a = 0.81 (k=10), 0.99 (50), 1.03 (100), 1.02 (1000); b ~ -0.01.

Error by sky condition (k = 100, seed 0):
| method | overcast | partly | clear |
|---|---|---|---|
| zero-shot LightGBM | 0.089 | 0.150 | 0.150 |
| recalibration | 0.090 | 0.152 | 0.153 |
| fine-tune | 0.087 | 0.148 | 0.149 |
| linear GHI (few-shot) | 0.090 | 0.142 | 0.150 |

## Findings
1. **Transfer matters most when target data is scarcest.** At k = 10, fine-tuning
   (0.148) beats every model trained on the 10 rows alone (best 0.178) by 17%, and is
   5x more stable across seeds (std 0.009 vs 0.039-0.050): the Davis network supplies
   the shape of the solution, the 10 rows only nudge it.
2. **But the free baseline is hard to beat.** The Davis models used unchanged (0.136)
   beat everything at k = 10: fine-tuning on 10 noisy rows makes the network slightly
   worse. At k = 50 only linear-on-GHI (0.133) edges past zero-shot. Fine-tuning first
   beats BOTH baselines at k = 100 (0.1326), and the gains are small (0.003-0.006).
3. **The development target was a good but imperfect guide.** On Huron, fine-tuning
   beat "none" at every k, including k = 10 (0.053 vs 0.067); on Amherst it did not at
   k = 10. Huron (California, like Davis) is a much easier target than Amherst
   (Massachusetts: snow, more cloud), so 10 Huron rows are more informative than 10
   Amherst rows. Honest limitation: a dev target should resemble the real target.
4. **Capacity normalization already did the "transfer" a recalibration would do.**
   With >= 50 rows the learned correction is a ~ 1, b ~ 0: Davis predictions, in
   fractions of capacity, are already on Amherst's scale. So recalibration cannot
   improve on zero-shot (0.137-0.141 vs 0.1365); at k = 10 its 2 numbers over-fit
   (a = 0.81, std 0.045).
5. **With 1,000 local rows, local wins.** Ridge on 1,000 Amherst rows (0.1267) beats
   fine-tuning (0.1292); both approach the 8,524-row ceiling (0.1199). Caveat: the
   fine-tuning recipe (100 steps = ~3 passes over 1,000 rows) was chosen for small k;
   longer fine-tuning was not in the grid.
6. **What transferred and what did not.** Transferred: how power follows sunlight
   (irradiance, sun angle) in capacity units. Did not: Amherst-specific effects. All
   methods have nearly the same error by sky condition (partly/clear ~0.15, overcast
   ~0.09) and the ceiling with ALL Amherst data is still 0.120, vs 0.057 for Davis on
   Davis (LightGBM, same features, P4 100% labels): Amherst itself is harder (snow cover, outages, more variable cloud), and no
   amount of Davis knowledge fixes that.

## For the report / video
- Figure: figures/p5/transfer_curve.png (k on log axis; grey lines = zero-shot; black =
  ceiling). One sentence: "transfer gives the best model when you have 10-100 target
  rows, but a well-normalized source model used as-is is almost as good."
- Methods paragraph must state: settings chosen on Huron validation, not Amherst;
  same k rows for every method within a seed; inputs clipped to Davis training range
  for the Davis network (as in P2).
