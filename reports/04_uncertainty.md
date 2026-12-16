# Part 4: Uncertainty from an ensemble

## A. Results (bits)
| Sample | Mean p | Total | Aleatoric | Epistemic |
|---|---|---|---|---|
| 1 (in distribution) | 0.80 | 0.722 | 0.721 | 0.001 |
| 2 (out of distribution) | 0.51 | 1.000 | 0.726 | 0.274 |

![Uncertainty](figures/04_uncertainty.png)

## B. Interpretation
Sample 2 has far more epistemic uncertainty: the models disagree widely (0.10 to 0.90).
Sample 1's uncertainty is almost entirely aleatoric: all models agree on about 0.8.
Sample 2 also has a large aleatoric term, so it is not purely epistemic.

## C. Why is the average entropy the aleatoric part?
Each member's entropy is the uncertainty that remains once one particular model is fixed, so it cannot
come from disagreement between models. Averaging it estimates the noise the models see in the outcome.
Whatever is left in the total is due to disagreement. This is an estimate: it relies on the members
being reasonable, calibrated models.