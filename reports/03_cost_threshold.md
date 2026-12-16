# Part 3: Cost-sensitive threshold

A false positive costs 1000 and a false negative costs 5000.

## A. Bayes threshold
For a sample with probability p of being positive:
- predicting positive costs on average (1 - p) * 1000
- predicting negative costs on average p * 5000

Predict positive when (1 - p) * 1000 < p * 5000, which gives **p > 1000 / 6000 = 1/6**.

## B and C. Risk on the data from Part 2 (N = 5000, seed 0)
Risk is the average cost per sample.

| Threshold | False positives | False negatives | Risk |
|---|---|---|---|
| 1/6 (Bayes) | 1924 | 60 | 444.8 |
| 0.5 | 700 | 676 | 816.0 |

The Bayes threshold accepts more false alarms to avoid expensive misses, and cuts the risk by about 45%.

The lowest risk on a grid search is 442.2 at t = 0.192. It differs slightly from 1/6 because it is tuned
to this particular finite sample. The 1/6 rule is optimal in expectation when probabilities are calibrated.

![Risk curve](figures/03_risk_curve.png)

## D. Why does this depend on calibration?
The rule compares p with 1/6, so p must be a true probability. If the model distorts probabilities,
a predicted 1/6 no longer means a 1-in-6 chance, and the threshold lands in the wrong place.