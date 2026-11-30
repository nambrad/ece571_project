# My answers to the learning questions

Write in your own words, short is fine. Then tell me the session is ready to check.

## Session 1: the data and the pipeline (most important)

**Q1.** Why would a random 80/20 split give a misleadingly good score on this data?

> 

**Q2.** Why does the split happen at a day boundary? What would go wrong mid-day?

> 

**Q3.** What is the validation split used for, and why must test never be used for it?

> 

**Q4.** Why is the scaler fit on training rows only? Give the concrete leak if it were not.

> 

**Q5.** Why are missing targets interpolated instead of dropped? (Think about `power_lag11`.)

> 

**Q6.** Why must the Cloud Type one-hot columns come from a fixed list? Give the cross-city example that would break otherwise.

> 

**Q7.** Why are sin AND cos both needed for time of day? Why is raw Year left out?

> 

**Q8.** What does `target_valid` mean, and which sheet has rows where it is False? Why?

> 

**Q9.** Explain the Amherst timestamp defect in 3 sentences, including how persistence proved the cause.

> 

**Q10.** If someone says "your nRMSE of 0.047 means 4.7% error", what exactly is it 4.7% of?

> 

## Session 2: metrics, logging, and Problem 1

**Q1.** A model always predicts "clear". What are its accuracy and balanced accuracy on Davis?

> 

**Q2.** Why can two models have the same balanced accuracy but different macro-F1? Use the Davis logistic regression vs random forest overcast numbers.

> 

**Q3.** Which input columns are banned from the sky task, and the evidence for each ban?

> 

**Q4.** Why are regime cut points (terciles) computed on the training period only?

> 

**Q5.** Why is "medium" the hardest regime class? Why does that hold for EVERY model?

> 

**Q6.** What does the Cloud Type ablation measure, and what did it show?

> 

**Q7.** What does `class_weight="balanced"` do mathematically?

> 

**Q8.** Why does `runs.jsonl` record the git commit, and what does "-dirty" mean?

> 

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
