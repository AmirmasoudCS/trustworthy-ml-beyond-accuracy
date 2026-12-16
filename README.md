# Trustworthy ML: Beyond Accuracy

A model can score well and still be unsafe to rely on. It may report probabilities that mean nothing,
apply the wrong decision threshold, hide how unsure it is, or succeed for the wrong reason.
This repository examines each of these problems with small, reproducible experiments in Python.

## Contents
- [Key findings](#key-findings)
- [Ranking quality](#1-ranking-quality-what-auc-sees)
- [Calibration](#2-calibration-can-the-probabilities-be-believed)
- [Cost-sensitive decisions](#3-decisions-when-mistakes-have-different-costs)
- [Uncertainty](#4-uncertainty-noise-or-lack-of-knowledge)
- [Shortcut learning](#5-shortcut-learning-right-for-the-wrong-reason)
- [Getting started](#getting-started)
- [Project structure](#project-structure)

## Key findings

| Question | Finding |
|---|---|
| Does a good ranking imply good probabilities? | No. Same AUC (0.814), but test ECE ranges from 0.023 to 0.196 |
| Is 0.5 the right threshold? | Not with unequal costs. Using 1/6 lowers risk from 803 to 455 |
| Are all uncertain predictions alike? | No. Epistemic uncertainty is 0.001 vs. 0.274 bits |
| Can high accuracy hide failures? | Yes. 95.4% overall, but 33.2% on the worst group |

## 1. Ranking quality: what AUC sees

AUC is the probability that a random positive sample scores higher than a random negative one.
On ten scored samples (4 positive, 6 negative), 20 of the 24 pairs are ordered correctly,
giving an **AUC of 0.833**.

![Grid of positive and negative pairs showing which are ranked correctly](reports/figures/01_pair_grid.png)

All four errors come from two negatives, B and E, scoring above some positives.
Looking at pairs shows *which* samples hurt the metric, not only how much.

AUC depends on order alone. Cubing every score changes the spacing considerably,
yet no sample overtakes another, so AUC is unchanged.

![Original and cubed scores on a number line](reports/figures/01_score_strip.png)

[Full analysis](reports/01_auc.md)

## 2. Calibration: can the probabilities be believed?

A model is calibrated if, among cases given a 70% probability, about 70% are positive.
Using 4,000 synthetic samples, three models are compared: a calibrated one (`p0`),
an overconfident one (`p1`) and an underconfident one (`p2`). All three rank samples identically.

Temperature scaling divides the model's logit by a single number `T`, fitted on one half of the data
and evaluated on the other.

![Reliability diagrams before and after temperature scaling](reports/figures/02_reliability.png)

Before scaling (orange), `p1` and `p2` stray far from the diagonal. After scaling (blue), both follow it,
with test ECE falling to 0.023. The histograms underneath show why: `p1` piles predictions near 0 and 1,
while `p2` crowds them around 0.5.

[Full analysis](reports/02_calibration.md)

## 3. Decisions when mistakes have different costs

In a screening setting, suppose a missed case costs 5,000 and a false alarm costs 1,000.
For calibrated probabilities, the expected-cost-minimising rule is to predict positive when `p > 1/6`.

![Average cost per sample across decision thresholds](reports/figures/03_risk_curve.png)

The default threshold of 0.5 costs **803 per sample**, compared with **455** at 1/6.
The lower threshold makes more errors overall, but far fewer expensive ones.

This rule relies on calibration. Applying 1/6 to the overconfident model raises the risk to 632.

[Full analysis](reports/03_cost_threshold.md)

## 4. Uncertainty: noise or lack of knowledge?

The predictions of a five-model ensemble split total uncertainty into two parts:
**aleatoric** (noise in the outcome) and **epistemic** (disagreement between models).
The example compares one familiar input with one out-of-distribution input, using given predictions.

![Ensemble predictions and uncertainty decomposition](reports/figures/04_uncertainty.png)

For the familiar input, the models agree and almost all uncertainty is aleatoric.
For the unfamiliar one, predictions range from 0.10 to 0.90, which raises the epistemic part.
Such cases are good candidates for human review.

[Full analysis](reports/04_uncertainty.md)

## 5. Shortcut learning: right for the wrong reason

Imagine classifying cows and camels when 95% of cows appear on grass and 95% of camels on sand.
A model can learn the background instead of the animal. This is simulated with two numeric features,
one for the animal and one for the background (no real images).

Three training strategies are compared on a test set where background and animal are unrelated:
ordinary training (ERM), group reweighting, and Just Train Twice (JTT).

![Training group counts and test accuracy per group](reports/figures/05_shortcuts.png)

| Method | Needs background labels | Overall | Worst group |
|---|---|---|---|
| ERM | No | 0.671 | 0.341 |
| Group reweighting | Yes | 0.843 | 0.834 |
| JTT | No | 0.812 | 0.687 |

ERM fails on the rare combinations. Reweighting works best but needs group labels.
JTT recovers much of the gap without them, using a fixed, untuned upweighting factor of 20.

[Full analysis](reports/05_shortcuts.md)

## Getting started

You need Python 3 and Git.

```bash
git clone https://github.com/<your-username>/trustworthy-ml-beyond-accuracy.git
cd trustworthy-ml-beyond-accuracy
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run every experiment:

```bash
python run_all.py
```

Or run a single one:

```bash
python scripts/02_calibration.py
```

Figures are saved to `reports/figures/` and numbers to `reports/results/`.

Run the tests:

```bash
python -m pytest
```

## Project structure

```
├── reports/          # written analysis, figures and numeric results
├── scripts/          # one script per experiment
├── src/tml/          # data, metrics, calibration and plot style
├── tests/            # checks for the metric functions
├── run_all.py        # runs all experiments
├── requirements.txt
└── LICENSE
```

## Limitations

All data here is synthetic or hand-specified, chosen to isolate one idea at a time.
The results illustrate these concepts and are not benchmarks of real-world systems.

## Reference

Zech et al. (2018), a real case of shortcut learning in chest X-ray models:
[PLOS Medicine 15(11): e1002683](https://doi.org/10.1371/journal.pmed.1002683)

## License

See [LICENSE](LICENSE).