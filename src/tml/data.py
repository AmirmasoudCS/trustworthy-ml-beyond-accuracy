"""Datasets used in the assignment."""
import numpy as np

# Part 1: ten scored samples
NAMES = np.array(list("ABCDEFGHIJ"))
SCORES = np.array([0.95, 0.90, 0.80, 0.70, 0.60, 0.45, 0.40, 0.30, 0.20, 0.10])
LABELS = np.array([1, 0, 1, 1, 0, 1, 0, 0, 0, 0])


def make_synthetic(n=5000, seed=0):
    """Return true logits z = x1 + x2 and labels y ~ Bernoulli(expit(z))."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.standard_normal((2, n))
    z = x1 + x2
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return z, y