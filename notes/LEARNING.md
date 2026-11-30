# Learning plan: understand every line before Dec 9

The course rule: "You must UNDERSTAND and be able to EXPLAIN every line/method you submit."
Five sessions, about 1.5 hours each. They follow the order the code is built: everything
later depends on Session 1, so do them in order.

## How each session works
1. **Read** the files in the order listed. Every file starts with a docstring explaining
   its design; read that first, then the code.
2. **Run** the "try it" snippets in a Python prompt (`python` from the project root,
   with the venv active). Predict the output BEFORE you press Enter.
3. **Answer** the questions in your own words in `notes/learning_answers.md`. Short
   answers are fine. Writing them is the point: these become your report and video.
4. **Send** them to me. I check them, correct anything wrong, and fill gaps.
5. **Quiz** at the end: a few multiple-choice questions on the session.

Book references are Geron, Hands-On ML (2nd ed., 2019): chapter, section, printed page.
Your copy stops at ch. 14; for LSTMs (ch. 15) and autoencoders (ch. 17) use the free
notebooks at github.com/ageron/handson-ml2 (15_processing_sequences..., 17_autoencoders...).

| When | Session | Report section you can then write |
|---|---|---|
| Dec 1 | 1. Data and pipeline | Data, Experimental setup |
| Dec 2 | 2. Metrics, logging, P1 | Methods + Results: P1 |
| Dec 3 | 3. P2: models, networks, transfer across cities, forecasting | Results: P2 |
| Dec 4 | 4. P3 and P4 | Results: P3, P4 |
| Dec 5 | 5. P5 and the whole story | Results: P5, Discussion |

---

## Session 1: the data and the pipeline (most important)

**Goal:** explain how a raw Excel sheet becomes model-ready numbers, and every way the
pipeline prevents leakage.

**Read, in order:** `inspect_data.py`, `src/features.py`, `src/splits.py`,
`notes/blocks_1-7.md`, `notes/amherst_timestamp_fix.md`.

**Concepts and book sections**
- Why not a random split (ch. 2, "Create a Test Set", p. 54); ours is chronological.
- Train / validation / test, and why validation comes from the END of training.
- Standardization fit on training data only (ch. 2, "Feature Scaling", p. 72).
- One-hot encoding with a FIXED category list; cyclic sin/cos encoding.
- Lag features, and why they are built on a fixed 11-slot daily grid.
- Capacity normalization: why it makes cities comparable, and how nRMSE follows from it.
- Seeds and saved split indices: what reproducibility means here.

**Try it**
```python
from src.features import build_features, load_sheet
df = build_features(load_sheet("davis_5hr_daily_11_16"))
df[["timestamp", "Output Power", "power_lag1", "power_lag11"]].head(13)
# Predict first: which earlier row's power will appear as power_lag11 in row 11?

from src.splits import prepare_same_city
d = prepare_same_city("davis_5hr_daily_11_16", "regression")
print(d["X_train_full"].shape, d["X_test"].shape, d["capacity"])
print(d["X_train_full"].mean(axis=0)[:3].round(3), d["X_test"].mean(axis=0)[:3].round(3))
# Why is the first line of means ~0 and the second not? What does that prove?

import json; print(json.load(open("data/splits/davis_5hr_daily_11_16.json"))["dates"])
```

**Questions** (answer in `notes/learning_answers.md`)
1. Why would a random 80/20 split give a misleadingly good score on this data?
2. Why does the split happen at a day boundary? What would go wrong mid-day?
3. What is the validation split used for, and why must test never be used for it?
4. Why is the scaler fit on training rows only? Give the concrete leak if it were not.
5. Why are missing targets interpolated instead of dropped? (Think about `power_lag11`.)
6. Why must the Cloud Type one-hot columns come from a fixed list? Give the cross-city
   example that would break otherwise.
7. Why are sin AND cos both needed for time of day? Why is raw Year left out?
8. What does `target_valid` mean, and which sheet has rows where it is False? Why?
9. Explain the Amherst timestamp defect in 3 sentences, including how persistence proved
   the cause.
10. If someone says "your nRMSE of 0.047 means 4.7% error", what exactly is it 4.7% of?

---

## Session 2: metrics, logging, and Problem 1

**Read:** `src/metrics.py`, `src/labels.py`, `experiments/p1_classification.py`,
`notes/p1_classification.md`.

**Concepts:** RMSE vs MAE vs nRMSE; accuracy vs balanced accuracy vs macro-F1 (ch. 3,
"Confusion Matrix" p. 92, "Precision and Recall" p. 94, "Multiclass Classification"
p. 102); class weights; logistic/softmax regression (ch. 4); random forests and gradient
boosting (ch. 7, "Gradient Boosting" p. 205); the leak guard; why std over 3 seeds.

**Questions**
1. A model always predicts "clear". What are its accuracy and balanced accuracy on Davis?
2. Why can two models have the same balanced accuracy but different macro-F1? Use the
   Davis logistic regression vs random forest overcast numbers.
3. Which input columns are banned from the sky task, and the evidence for each ban?
4. Why are regime cut points (terciles) computed on the training period only?
5. Why is "medium" the hardest regime class? Why does that hold for EVERY model?
6. What does the Cloud Type ablation measure, and what did it show?
7. What does `class_weight="balanced"` do mathematically?
8. Why does `runs.jsonl` record the git commit, and what does "-dirty" mean?

---

## Session 3: Problem 2 (the core task)

**Read:** `experiments/p2_same_city.py`, `src/nn.py`, `experiments/p2_plots.py`,
`experiments/p2_cross_city.py`, `src/sequences.py`, `experiments/p2_forecast.py`,
`notes/p2_regression.md`.

**Concepts:** ridge regression (ch. 4, "Regularized Linear Models" p. 136); random forest
vs gradient boosting (ch. 7); MLP for regression (ch. 10, p. 303); early stopping (ch. 4,
p. 142) and the two-phase recipe; dropout (ch. 11, p. 357) and why validation loss sits
below training loss; He initialization (ch. 11); why ReLU networks extrapolate and trees
do not; nowcasting vs forecasting and persistence; LSTMs (ch. 15 notebook).

**Questions**
1. Explain the two-phase training recipe and why phase 2 retrains from scratch.
2. Why is linear-on-GHI the right baseline for nowcasting but persistence for forecasting?
3. Lags helped more than nonlinearity. What do past power readings know that the
   satellite weather does not?
4. Why did the transferred MLP predict 2x capacity in Amherst, and why are trees immune?
   Why is clipping inputs to the training range legitimate?
5. Why does Santa Barbara transfer worst? What evidence supports panel orientation?
6. What exactly does a forecast window contain, and what is deliberately excluded?
7. The first LSTM over-fit. What fixed it, and why was the fix chosen on validation?
8. Why do trees beat neural networks on this data?

---

## Session 4: Problems 3 and 4

**Read:** `experiments/p3_reduction.py`, `experiments/p4_semi_supervised.py`,
`notes/p3_dimension_reduction.md`, `notes/p4_semi_supervised.md`.

**Concepts:** PCA and explained variance (ch. 8, p. 225), Kernel PCA (ch. 8, p. 228),
autoencoders (ch. 17 notebook), t-SNE and trustworthiness; self-training / pseudo-labels;
unsupervised pretraining (ch. 11, "Unsupervised Pretraining" p. 343); L2 weight decay
(ch. 11, "l1 and l2 Regularization").

**Questions**
1. What does "unsupervised" mean for the reducers, and why fit them on training rows only?
2. The autoencoder reconstructs 10x better than PCA but predicts power worse. Why?
3. How did we justify d? Why is there no elbow in explained variance?
4. Why do P4 lags have to be excluded?
5. Explain self-training in 3 steps. Why didn't it help here?
6. Why did pretraining hurt most with few labels? Connect it to P3.
7. Why did the network need weight decay with 2% labels?
8. "Labels are not the bottleneck": what number supports this?

---

## Session 5: Problem 5 and the whole story

**Read:** `experiments/p5_transfer.py`, `notes/p5_transfer.md`, `notes/STATUS.md`.

**Concepts:** reusing pretrained layers and freezing (ch. 11, p. 339); recalibration;
choosing settings on a development target instead of the test set; transfer gain.

**Questions**
1. Why must settings be chosen on Huron, not Amherst? What would go wrong otherwise?
2. Why did recalibration learn a ~ 1 and b ~ 0? What does that say about normalization?
3. What transferred from Davis to Amherst, and what did not?
4. For each headline finding in STATUS.md: one sentence of claim, one of evidence, one of
   why. This becomes the Discussion section and the video's core.
