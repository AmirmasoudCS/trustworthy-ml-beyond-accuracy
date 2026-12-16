# Part 2: Ranking vs. calibration

Test data: 5000 samples, seed 0. T is fitted on a separate validation set of 5000 samples, seed 1.

| Model | AUC | ECE before | Brier before | T | ECE after | Brier after |
|---|---|---|---|---|---|---|
| p0 = expit(z) | 0.804 | 0.015 | 0.180 | 1.07 | 0.017 | 0.181 |
| p1 = expit(5z) | 0.804 | 0.194 | 0.225 | 5.33 | 0.017 | 0.181 |
| p2 = expit(0.2z) | 0.804 | 0.149 | 0.219 | 0.21 | 0.017 | 0.181 |

![Reliability diagrams](figures/02_reliability.png)

## Why is AUC the same?
5z and 0.2z are positive rescalings of z, and expit is increasing, so all three models rank the samples identically.

## Which model is worst calibrated?
p1, with the highest ECE and Brier score. It is overconfident: it pushes probabilities toward 0 and 1.
p2 is underconfident: it squeezes them toward 0.5.

## Effect of temperature scaling
T divides the logit, so it undoes the scaling: T is near 5 for p1 and near 0.2 for p2.
AUC cannot change because T > 0 preserves the order.

p0's ECE rose slightly (0.015 to 0.017). It was already calibrated by construction, so the fitted
T = 1.07 mostly reflects sampling noise in the validation set, which does not carry over to the test set.