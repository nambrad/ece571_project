# Problem 3: Dimension reduction (Nov 16)

Script: experiments/p3_reduction.py. Sheet: Davis 6yr. Figures: figures/p3/.
Summary table: results/p3_davis_5hr_daily_11_16_summary.csv.

## Design
- Compress the SAME leak-free inputs used before, then feed the compressed version to a
  FIXED downstream model, so any change in score comes from the compression alone:
  | task | inputs | downstream model |
  |---|---|---|
  | sky (P1) | 25 "sky" features (no irradiance, no power) | random forest -> balanced accuracy |
  | power (P2) | 33 "regression_lags" features | LightGBM -> nRMSE |
- Reducers, all UNSUPERVISED (never see the labels), fit on the training period only:
  - PCA (classical, linear; Geron ch. 8)
  - Kernel PCA, RBF (classical, nonlinear; Geron ch. 8). Kernel methods scale with n^2,
    so it is fit on a random 2,000-row training sample (seed-dependent).
  - Autoencoder (deep): n -> 32 -> d -> 32 -> n, ReLU, linear bottleneck, MSE loss;
    two-phase training (early stopping on val, retrain on train + val).
- d = 2, 5, 10 (spec), plus "raw" = no compression. 3 seeds.

## Results (mean +/- std of 3 seeds)
| task | raw | PCA d2 / d5 / d10 | KPCA d2 / d5 / d10 | AE d2 / d5 / d10 |
|---|---|---|---|---|
| sky: balanced acc (higher better) | **0.764** | 0.622 / 0.671 / 0.734 | 0.591 / 0.667 / 0.718 | 0.667 / 0.703 / **0.741** |
| power: nRMSE (lower better) | **0.0468** | 0.0719 / 0.0606 / **0.0564** | 0.0912 / 0.0639 / 0.0583 | 0.0883 / 0.0630 / 0.0586 |

Hold-out reconstruction MSE of the test inputs (standardized units):
| task | PCA d2 / d5 / d10 | KPCA d2 / d5 / d10 | AE d2 / d5 / d10 |
|---|---|---|---|
| sky | 1.18 / 1.01 / 0.59 | 1.26 / 1.15 / 1.03 | 0.43 / 0.17 / 0.04 |
| power | 0.95 / 0.80 / 0.52 | 1.08 / 1.00 / 0.90 | 0.36 / 0.16 / 0.06 |

PCA explained variance kept by d = 2 / 5 / 10: sky 30% / 50% / 71%; power 41% / 58% / 74%.
90% of variance needs d = 16 for both tasks (of 25 and 33); 95% needs d = 18 / 20.

## Findings
1. **Compression never beats raw features.** Best compressed result loses 3% on sky
   (AE d10 0.741 vs 0.764) and costs 21% more error on power (PCA d10 0.0564 vs 0.0468).
   These inputs are not very redundant: PCA needs 16 components for 90% of the variance.
2. **Good reconstruction is not the same as good prediction.** The autoencoder
   reconstructs the inputs ~10x better than PCA at d = 10 (power 0.06 vs 0.52), yet PCA
   gives the BETTER power prediction at every d. A reducer keeps what varies most in the
   inputs, not what predicts the label. For power, the dominant shared direction ("how
   sunny is it": GHI, DNI, clear-sky index, lags all move together) is exactly what
   predicts output, and PCA's first component captures it; the AE spends its capacity
   reconstructing every input equally (wind, cloud one-hots, ...).
3. **Which reducer wins depends on the task.** Sky: AE best at every d (largest gap at
   d = 2: 0.667 vs PCA 0.622), because the sky inputs have nonlinear, clustered structure
   (Cloud Type one-hots). Power: PCA best at every d. Kernel PCA is worst or near-worst
   everywhere (fit on 2,000 rows only; approximate reconstruction).
4. **Choosing d.** The explained-variance curve rises smoothly with NO elbow. The
   hold-out reconstruction error does have a knee: PCA drops sharply between d = 10 and
   11 in both tasks (sky 0.59 -> 0.34, power 0.52 -> 0.33). So d ~ 11-13 is the natural
   choice if compression were needed; of the spec's values, d = 10 is clearly best for
   every reducer and task. Since nothing beats raw, the practical recommendation is not
   to compress these features.
5. **2-D maps of the sky inputs (3,000 test rows), trustworthiness** (do nearest
   neighbours in the map match neighbours in the original 25-D space; 1 = perfect):
   PCA 0.737, autoencoder 0.956, t-SNE 0.997. Clear-sky rows form their own separate
   regions; overcast and partly cloudy are intermixed in several shared islands. Same
   message as P1: "is there cloud?" is easy, "how thick?" is hard, even unsupervised.
6. AE seed std (0.011-0.017 on sky) is larger than PCA/KPCA (<= 0.006): random
   initialization of a nonlinear model.

## Limitations
- **Autoencoder hit the 200-epoch cap in all 18 runs** (validation loss still falling).
  Its reconstruction would improve with longer training. Finding 2 would only get
  stronger (AE already reconstructs far better than PCA yet predicts power worse).
- Kernel PCA fit on a 2,000-row sample (memory); results may understate KPCA.
- Davis only (the spec does not require more cities).
- Run time on the laptop: ~35 min; AE ~130-166 s per seed (about 2.5x the test machine).
