"""Datasets used in the assignment."""
import numpy as np
from scipy.special import expit

# Part 1: ten scored samples
NAMES = np.array(list("ABCDEFGHIJ"))
SCORES = np.array([0.95, 0.90, 0.80, 0.70, 0.60, 0.45, 0.40, 0.30, 0.20, 0.10])
LABELS = np.array([1, 0, 1, 1, 0, 1, 0, 0, 0, 0])


def make_synthetic(n=4000, seed=0):
    """Raw scores z and labels y, generated exactly as in the assignment."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1, n) + rng.normal(0, 1, n)
    y = (rng.random(n) < expit(z)).astype(int)
    return z, y