# Part 1: AUC and what it means

## A. Counts
There are 4 positives (A, C, D, F) and 6 negatives, so 4 × 6 = 24 pairs.

## B. AUC by pair counting
A beats 6 negatives, C beats 5, D beats 5 and F beats 4: 20 / 24 = **0.833**.
`roc_auc_score` gives the same value.

![Pair grid](figures/01_pair_grid.png)

**Takeaway:** all four errors come from negatives B (0.90) and E (0.60) outranking some positives.

## C. Applying g(s) = s³
AUC stays **0.833**. g is strictly increasing, so it preserves the order of every pair,
and AUC depends only on that order.

![Scores](figures/01_score_strip.png)

**Takeaway:** the spacing changes a lot, the ranking does not.

## D. What AUC does not measure
AUC does not measure calibration, that is, whether a score of 0.8 means an 80% chance of being positive.