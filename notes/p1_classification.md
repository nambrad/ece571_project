# Problem 1: Classification

## Block 9: first classifiers (Mon Nov 2)

Script: experiments/p1_classification.py. Methods: majority (floor, 0.333), logistic
regression, random forest, LightGBM; all with class_weight="balanced". Untuned. 3 seeds.

Sheets: sky task uses RAW Amherst (label and features are both weather, so the clock
defect is irrelevant; keeps all rows). Regime task uses ALIGNED Amherst (label comes
from power, which must line up with the weather).

### Balanced accuracy (mean of 3 seeds; recall per class in brackets)
Sky: [overcast / partly / clear]. Regime: [low / medium / high].

| task | features | sheet | logreg | random forest | lightgbm |
|---|---|---|---|---|---|
| sky | sky | Davis 6yr | 0.764 [.83/.56/.90] | 0.764 [.65/.74/.90] | 0.760 [.69/.67/.92] |
| sky | sky_no_cloud | Davis 6yr | 0.640 [.88/.35/.69] | 0.651 [.66/.48/.82] | **0.657** [.70/.46/.81] |
| sky | sky | Amherst raw | 0.812 [.64/.83/.96] | **0.818** [.63/.86/.96] | 0.791 [.63/.77/.97] |
| sky | sky_no_cloud | Amherst raw | 0.570 [.60/.33/.78] | 0.573 [.60/.30/.82] | **0.596** [.59/.40/.80] |
| regime | regression | Davis 6yr | 0.930 [.98/.87/.94] | **0.946** [.97/.90/.97] | **0.946** [.97/.89/.97] |
| regime | regression | Amherst aligned | 0.798 [.78/.72/.90] | **0.826** [.85/.73/.90] | 0.820 [.85/.71/.90] |

Seed std <= 0.004 everywhere; logreg std = 0 (deterministic).

### Findings
1. **Medium is the hardest regime class, as predicted in Block 6** (narrow band near the
   top of the range): lowest recall for every method in both cities.
2. **Cloud Type gives away a lot.** Best sky bal. acc drops 0.764 -> 0.657 (Davis) and
   0.818 -> 0.596 (Amherst) without it. Cloud Type comes from the same satellite
   retrieval as GHI, so it nearly describes the label. Report both; the no-Cloud-Type
   result is the honest "can weather predict the sky?" number.
3. **Partly cloudy is the hardest sky class** in 5 of 6 configurations (0.30-0.48 without
   Cloud Type), matching P2 where partly cloudy also caused most error. With Cloud Type,
   methods trade overcast vs partly differently (Davis logreg .83/.56, RF .65/.74) at
   the same balanced accuracy.
4. **Linear ~ trees on sky with Cloud Type** (Davis 0.764 both): with one-hot Cloud Type
   the task is close to a lookup. Trees gain 2-3 pts without Cloud Type and 1.6-2.8 pts
   on regime. LightGBM never beats RF here and is 5-10x slower (untuned).
5. **Balanced accuracy vs macro-F1:** Davis sky, logreg and RF tie on bal. acc (0.764) but
   logreg has lower macro-F1 (0.713 vs 0.733). Balanced weights make logreg over-predict
   the rare classes: recall stays high, precision drops. Report both metrics.
6. **Amherst vs Davis on sky only partly matches the Block 6 prediction:** with Cloud Type
   Amherst is higher (0.818 vs 0.764), without it lower (0.596 vs 0.657). The advantage
   comes from Cloud Type being more informative in a cloudier climate, not from class
   balance alone.
7. **Amherst regime is much worse than Davis** (0.826 vs 0.946).

### Confusion matrices (figures/p1/, seed 0)
- **Amherst regime RF: snow/outage hypothesis mostly REJECTED.** Only 13 true-low rows
  (2%) predicted high. The main error is the medium/high boundary: true medium ->
  high 155 (20%), true high -> medium 77 (10%), true medium -> low 58 (7%). The model
  leans toward "high". Hypothesis (unconfirmed): summer heat lowers panel efficiency,
  so a summer row with "high-looking" GHI produces medium power; matches the P2 clear
  June week where linear-on-GHI over-predicted ~10 kW. Test period is summer-heavy.
  The 13 two-class jumps are the snow/outage cases: real but small.
- **Davis regime RF: cut-point errors only, as predicted.** Low <-> high only 3 and 4
  rows of ~4,800. Medium errors split evenly (67 down, 76 up): no systematic bias.
- **Davis sky RF vs logreg: the sky task is two decisions.** "Is there cloud?" is easy:
  clear recall 0.90 for both, clear errors go to partly (321 vs 316 rows, at the
  k = 0.85 boundary), overcast <-> clear almost never (0 one way, 27-28 the other).
  "How thick?" is hard: at the k = 0.4 boundary, RF overcast->partly 192 /
  partly->overcast 231; logreg 89 / 394. Logreg pushes toward overcast (rarest class,
  largest balanced weight, linear boundary shifts toward it).
- **Macro-F1 gap confirmed numerically:** logreg predicts overcast for 868 rows vs 535
  true -> overcast precision 446/868 = 0.51; RF 343/601 = 0.57. Same balanced
  accuracy, more false alarms.

### Still to do for P1 (week 2+)
- SVM and an MLP (Keras) for breadth; tune RF/LightGBM on the validation split.
- Optional: regime task WITHOUT GHI, so the regime task is not just "bin GHI".

## MLP classifier: the deep method (Nov 16)

Same network as the P2 MLP (128 -> 64 ReLU, 10% dropout, He init, Adam) with a 3-class
softmax output and cross-entropy. Balanced class weights on BOTH training phases and on
the validation loss, so early stopping tracks the balanced objective. Two-phase training
(src/nn.py). Refactor check: logistic regression reproduced its logged results exactly
(Davis sky 0.764, Amherst regime 0.798), so the existing methods are unchanged.

### Balanced accuracy, all methods (mean of 3 seeds), best first
| task / features / sheet | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| sky / sky / Davis | logreg 0.764 | RF 0.764 | LightGBM 0.760 | MLP 0.750 |
| sky / sky / Amherst raw | **MLP 0.818** | RF 0.818 | logreg 0.812 | LightGBM 0.791 |
| sky / sky_no_cloud / Davis | LightGBM 0.657 | RF 0.651 | MLP 0.644 | logreg 0.640 |
| sky / sky_no_cloud / Amherst raw | LightGBM 0.596 | MLP 0.585 | RF 0.573 | logreg 0.570 |
| regime / regression / Davis | RF 0.946 | LightGBM 0.946 | MLP 0.934 | logreg 0.930 |
| regime / regression / Amherst aligned | RF 0.826 | MLP 0.823 | LightGBM 0.820 | logreg 0.798 |

MLP recall per class: Davis sky [overcast .80 / partly .55 / clear .90]; Amherst sky
[.70/.78/.97]; Davis regime [low .97 / medium .87 / high .96]; Amherst regime [.85/.73/.89].

### Findings
- The MLP ties for best on Amherst sky (0.818, with RF) and is 2nd on two other
  configurations; otherwise 3rd-4th. As in P2, the deep method never clearly beats the
  best tree model on this small tabular data.
- Seed std 0.003-0.006, a little above the trees (<= 0.004): random initialization.
- Same overcast/partly trade-off as logistic regression on Davis sky: overcast recall
  .80 but partly only .55, and the lowest macro-F1 of the four (0.700 vs RF 0.733). The
  balanced weights push smooth models toward the rare overcast class.
- Medium is again the hardest regime class (.87 Davis, .73 Amherst), and partly cloudy
  the hardest sky class without Cloud Type (.34 / .29): both earlier findings hold for
  every model type, so they are properties of the DATA, not of the method.
- Over-fitting speed depends on the task. Best epochs: Davis sky 5-10, Davis
  sky_no_cloud 7-9, every other configuration 21-35. On Davis sky, validation loss
  bottoms out at ~epoch 10 and then rises while training loss keeps falling (learning
  curve in figures/p1/). Weather carries limited information about cloud thickness, so
  the network starts memorizing quickly; early stopping catches it. Not tuned further
  (scope cut, Nov 12).
