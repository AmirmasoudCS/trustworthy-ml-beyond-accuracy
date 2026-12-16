# Part 2: Calibration

Data: 4000 samples generated as in the assignment (seed 0), 10 bins.

## A. Is p0 = expit(z) calibrated?
Yes. Labels are drawn as Bernoulli(expit(z)), so among cases with p0 = p a fraction p is positive
in expectation. Its ECE of 0.015 is only sampling noise.

## B and C. All 4000 samples
| Model | AUC | ECE | Brier |
|---|---|---|---|
| p0 = expit(z) | 0.807 | 0.015 | 0.179 |
| p1 = expit(5z) | 0.807 | 0.196 | 0.224 |
| p2 = expit(0.2z) | 0.807 | 0.171 | 0.219 |

AUC is identical because all three models rank the samples in the same order.
p1 (overconfident) is the worst calibrated. p2 is underconfident.

## D. Temperature scaling
T is fitted on the first 2000 samples and evaluated on the other 2000.
For p1, **T = 5.05** and test ECE drops from **0.196 to 0.023**. AUC does not change.

As an extra check, p2 gives T = 0.20. p0 gives T = 1.01, and its ECE stays about the same (0.023).

![Reliability diagrams (test half)](figures/02_reliability.png)