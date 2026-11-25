# Problem 4: Semi-supervised learning (Nov 23-25)

Script: experiments/p4_semi_supervised.py. Sheet: Davis 6yr.
Figure: figures/p4/label_efficiency_davis_5hr_daily_11_16.png.
Summary table: results/p4_davis_5hr_daily_11_16_summary.csv.

## Design
- Base task: P2 power regression, feature set "regression" (NO lags: lags are past power
  readings, i.e. labels, so they would be missing too when sensors fail).
- Per seed, a random p% of training-period rows keep their label (same p% of the train
  and validation splits); the rest are unlabeled. Scored on the FULL test period.
  p = 2, 5, 10, 30, 50, 100% (spec: 10/30/50; 2/5/100 added to show the curve's shape).
  The label mask depends on the seed, so seed std includes which rows were labeled.
- Two pairs, each SSL method vs a supervised twin trained on the same labels:
  - Classical: random forest vs SELF-TRAINING (pseudo-labelling). The forest labels the
    unlabeled rows its trees agree on most (lowest spread across trees), 1/3 per round,
    2 rounds (2/3 of unlabeled rows used), then retrains on labels + pseudo-labels.
  - Deep: MLP (64 -> 32 ReLU) vs the same MLP with UNSUPERVISED PRETRAINING: its two
    hidden layers start as the encoder of an autoencoder trained on ALL training-period
    inputs (no labels needed), then fine-tuned on the labeled rows (Geron ch. 11).
  - LightGBM (supervised) as a reference.
- Networks: two-phase training; early stopping uses only the LABELED validation rows.
- gain = nRMSE(supervised) - nRMSE(SSL); positive = the unlabeled data helped.

## Setup lesson: weight decay was essential with few labels
First version (no regularization): at 2% labels (385 rows) the MLPs predicted up to 16x
capacity, test nRMSE 0.41-0.52 (worse than predicting the mean, ~0.27). Only 12% of the
worst rows had inputs outside the labeled range, so it was an unstable fit, not just
extrapolation. Fix: L2 weight decay 1e-3 (standard default, not tuned) -> nRMSE 0.08,
max prediction 1.1x capacity. Outputs also limited to 0-110% of capacity (physical range;
trees never leave it). Both choices documented in the script.

## Results (nRMSE on the full test set, mean +/- std of 3 seeds; laptop run Nov 25)
| labels | n labeled | RF | RF + self-training | MLP | MLP + pretraining | LightGBM |
|---|---|---|---|---|---|---|
| 2% | 385 | **0.0651** | 0.0664 | 0.0713 | 0.0852 | 0.0669 |
| 5% | 963 | 0.0641 | 0.0655 | 0.0649 | 0.0740 | **0.0638** |
| 10% | 1,927 | 0.0627 | 0.0635 | **0.0619** | 0.0672 | 0.0621 |
| 30% | 5,782 | 0.0611 | 0.0619 | **0.0584** | 0.0600 | 0.0597 |
| 50% | 9,636 | 0.0601 | 0.0606 | **0.0580** | 0.0582 | 0.0590 |
| 100% | 19,272 | 0.0590 | 0.0590 | 0.0592 | 0.0592 | **0.0574** |

Gain from unlabeled data (positive = helped):
| labels | self-training vs RF | pretraining vs MLP |
|---|---|---|
| 2% | -0.0013 | -0.0139 |
| 5% | -0.0013 | -0.0091 |
| 10% | -0.0008 | -0.0053 |
| 30% | -0.0008 | -0.0016 |
| 50% | -0.0005 | -0.0002 |
| 100% | 0.0000 | 0.0000 |

Curve summary (spec "AUC"; mean nRMSE over 10-50% labels by trapezoid rule, lower = better):
RF 0.0613, RF + self-training 0.0620, **MLP 0.0592**, MLP + pretraining 0.0614,
LightGBM 0.0602.

## Findings
1. **The unlabeled data never helped.** Both SSL methods are slightly worse than their
   supervised twins at every fraction (gain <= 0). Spec question "at 10% labels, can
   SSL beat 10%-supervised?": no (self-training 0.0635 vs 0.0627; pretraining 0.0672
   vs 0.0619).
2. **Labels are not the bottleneck.** With 2% of the labels (385 rows) the random forest
   is only ~10% worse than with all 19,272 (0.0651 vs 0.0590). The sunlight -> power
   relationship is simple enough that a few hundred rows capture most of it, leaving
   little for unlabeled data to add. SSL pays off when labels are the limiting factor;
   here they are not.
3. **Why self-training hurts slightly:** the rows the forest is most confident about are
   the easy clear-sky rows it already predicts well, so the pseudo-labels add no new
   information; they repeat (and reinforce) its own errors.
4. **Why pretraining hurts, most of all with few labels:** the autoencoder learns to
   reconstruct ALL inputs, not what predicts power (same lesson as P3: good
   reconstruction != good prediction). With few labels, fine-tuning cannot move far
   from that starting point; with 50-100% labels it can, and the gap closes to 0.
5. With 10-50% labels the supervised MLP is the best model (curve summary 0.0592), ahead
   of LightGBM (0.0602); with all labels LightGBM wins again (0.0574), as in P2.
6. Pretraining is also the least stable (seed std up to 0.020 at 2%): its result depends
   on which rows happen to be labeled.

## Run time
Laptop: 36 min in total (5-8 min per label fraction).
