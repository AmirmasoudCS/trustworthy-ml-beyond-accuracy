"""Metrics written from their definitions."""
import numpy as np


def pair_matrix(scores, labels):
    """Rows are positives, columns negatives: 1 = ranked correctly, 0.5 = tie, 0 = wrong."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    diff = scores[labels == 1][:, None] - scores[labels == 0][None, :]
    return (diff > 0) + 0.5 * (diff == 0)


def auc(scores, labels):
    """Fraction of (positive, negative) pairs ranked correctly."""
    return float(pair_matrix(scores, labels).mean())


def reliability_bins(probs, labels, n_bins=10):
    """Equal-width bins: (mean predicted probability, positive rate, count) per non-empty bin."""
    probs, labels = np.asarray(probs), np.asarray(labels)
    ids = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    count = np.bincount(ids, minlength=n_bins)
    keep = count > 0
    conf = np.bincount(ids, weights=probs, minlength=n_bins)[keep] / count[keep]
    freq = np.bincount(ids, weights=labels, minlength=n_bins)[keep] / count[keep]
    return conf, freq, count[keep]


def ece(probs, labels, n_bins=10):
    """Expected calibration error of the positive-class probability."""
    conf, freq, count = reliability_bins(probs, labels, n_bins)
    return float(np.sum(count * np.abs(freq - conf)) / count.sum())


def brier(probs, labels):
    return float(np.mean((np.asarray(probs) - np.asarray(labels)) ** 2))


def error_counts(probs, labels, threshold):
    """Return (false positives, false negatives) when predicting positive if p > threshold."""
    pred, labels = np.asarray(probs) > threshold, np.asarray(labels) == 1
    return int(np.sum(pred & ~labels)), int(np.sum(~pred & labels))


def risk(probs, labels, threshold, c_fp, c_fn):
    """Average cost per sample."""
    fp, fn = error_counts(probs, labels, threshold)
    return (c_fp * fp + c_fn * fn) / len(labels)


def entropy(p):
    """Entropy in bits of a yes/no outcome with probability p."""
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def decompose_uncertainty(member_probs):
    """Split ensemble uncertainty into total = aleatoric + epistemic."""
    member_probs = np.asarray(member_probs)
    mean = float(member_probs.mean())
    total = float(entropy(mean))
    aleatoric = float(entropy(member_probs).mean())
    return {"mean": mean, "total": total, "aleatoric": aleatoric, "epistemic": total - aleatoric}