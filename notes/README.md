# Project notes: index

One file per topic, so each maps onto a section of the report.

**Start with STATUS.md**: one page with what's done, what's next, and where things are.
**LEARNING.md** is the study plan (Dec 1-5); your answers go in learning_answers.md.

| File | Covers | Report section |
|---|---|---|
| blocks_1-7.md | Original running notes: setup, data inspection, EDA, features, splits, metrics, labels, first P2 models | Data, Methods |
| amherst_timestamp_fix.md | Amherst daylight-saving defect: diagnosis, fix, verification | Data, Discussion |
| p2_regression.md | P2 same-city (5 cities), MLP, error analysis, cross-city zero-shot | Results: P2 |
| p1_classification.md | P1 baselines, Cloud Type ablation, confusion-matrix analysis | Results: P1 |
| p3_dimension_reduction.md | P3: PCA, Kernel PCA, autoencoder; downstream, reconstruction, t-SNE | Results: P3 |
| p4_semi_supervised.md | P4: self-training, unsupervised pretraining, label-efficiency curve | Results: P4 |
| p5_transfer.md | P5: Davis -> Amherst with k labels; recalibration, fine-tuning, Huron dev target | Results: P5 |
| paper_comparison.md | Sauter et al. 2023 (source paper): what they did, comparison table, points | Discussion |
| references.md | Every source to cite, with what it is used for | References |
| LEARNING.md | Five study sessions: what to read, book pages, questions, quizzes | (all) |
| learning_answers.md | Your answers to the study questions | Report and video drafts |

Still to add: reproducibility.md (with the final rerun).

## Decisions log

One line per decision: date, what, why. Details live in the topic files.

- Oct 26: Python venv on Windows/Git Bash; private GitHub repo; raw data not committed.
- Oct 26: Day = 11 slots, 10:00-15:00 (not 14:30 as the spec says); data complete, no gaps.
- Oct 26: Cloud Type one-hot with ONE fixed code list for all cities; 9/10/12 -> cloud_other.
- Oct 26: P1 sky task excludes GHI, DHI, DNI, Clearsky GHI, clear-sky index, power and
  its lags (DHI + DNI*cos(zenith) rebuilds GHI at R2 = 1.0000).
- Oct 27: Missing values interpolated, never dropped (keeps the lag grid intact);
  interpolated targets excluded from test scoring.
- Oct 27: Raw Year excluded as a feature; cyclic sin/cos for time of day, day of year, wind.
- Oct 27: Chronological split at day boundaries: train 70% | val 10% | test 20%.
  Indices saved in data/splits/ and committed. Tune on val only.
- Oct 27: Scaler fit on training period only. Target and lags divided by training-period
  max power ("capacity"), so nRMSE = RMSE / capacity.
- Oct 28: Results logged per run to results/runs.jsonl; results.csv rebuilt from it;
  latest run per experiment and seed wins.
- Oct 28: Nowcasting baseline = linear regression on GHI; forecasting baseline =
  persistence. regression_lags is nowcasting with history, not a forecast.
- Oct 28: Regime terciles fit on the training period only, per city.
- Oct 29: Deep learning framework = Keras/TensorFlow (matches Geron); set up in week 2.
- Oct 29: Amherst DST defect fixed as a separate sheet (amhst:18:aligned); raw kept;
  both reported, compared on identical test rows.
- Oct 29: Notes split into topic files in notes/.
- Nov 9: Clean rebuild verified (48 experiments identical); run_all.sh refuses to run
  outside the project .venv (a different project's venv had been active).
- Nov 9: Neural nets trained in two phases: early stopping on val picks epochs, then
  retrain on train + val. Keras 3.15 / TensorFlow 2.21, deterministic ops.
- Nov 12: Scope cut after illness: one classical + one deep method per problem; drop
  TCN/Transformer, SVM, extensive tuning. Report drafted from notes as we go.
- Nov 13: Cross-city inputs clipped to the source training range (headline); raw also
  logged. Fixes MLP extrapolation on Amherst snow; trees unchanged.
- Nov 30: P5 settings (fine-tuning recipe, few-shot network length) chosen on a
  development target (Huron validation split), never on Amherst.
- Nov 30: Priority shifts to learning: 5 study sessions Dec 1-5 (LEARNING.md) before
  the report is written.
