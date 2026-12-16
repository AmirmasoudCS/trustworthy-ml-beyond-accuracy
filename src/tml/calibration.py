"""Temperature scaling."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit


def nll(logits, labels, T):
    """Mean negative log-likelihood of expit(logits / T), computed stably."""
    s = logits / T
    return float(np.mean(np.logaddexp(0, s) - labels * s))


def fit_temperature(logits, labels):
    """Find T > 0 minimising the NLL. Optimises log(T) so that T stays positive."""
    result = minimize_scalar(lambda t: nll(logits, labels, np.exp(t)),
                             bounds=(-5, 5), method="bounded")
    return float(np.exp(result.x))


def apply_temperature(logits, T):
    return expit(logits / T)