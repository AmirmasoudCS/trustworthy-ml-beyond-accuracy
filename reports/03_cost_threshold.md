# Part 3: Cost-sensitive threshold

A false positive costs 1000 and a false negative costs 5000.

## A. Bayes threshold
Predicting positive costs (1 - p) * 1000 on average, predicting negative costs p * 5000.
So predict positive when p > 1000 / (1000 + 5000) = **1/6**.

## B. Risk for p = expit(z), 4000 samples
| Threshold | False positives | False negatives | Risk per sample |
|---|---|---|---|
| 0.5 | 563 | 530 | 803.25 |
| 1/6 | 1570 | 50 | 455.00 |

![Risk curve](figures/03_risk_curve.png)

## C. Does the formula work without calibration?
No. Suppose p1 = expit(5z) reports 0.05 for a patient. This is below 1/6, so we would predict negative.
But the underlying z is about -0.59, and the true probability expit(z) is about 0.36.
- Predict negative: expected cost 0.36 * 5000, about 1780
- Predict positive: expected cost 0.64 * 1000, about 640

The decision is wrong. Over all the data, p1 with threshold 1/6 has risk 632.25 instead of 455.