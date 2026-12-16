"""Part 5 (extra): simulate a shortcut and compare ERM, group reweighting and JTT.

y: 1 = cow, 0 = camel.  a: 1 = grass, 0 = sand.
Feature 1 is the animal itself (reliable but noisy).
Feature 2 is the background (clear, but only a shortcut).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

from tml.plotting import GREY, NEG, POS, apply_style, save

GROUPS = {"camel on sand": (0, 0), "camel on grass": (0, 1),
          "cow on sand": (1, 0), "cow on grass": (1, 1)}
JTT_UPWEIGHT = 20  # fixed by hand, not tuned


def make_data(n, p_match, rng):
    y = rng.integers(0, 2, n)
    a = np.where(rng.random(n) < p_match, y, 1 - y)
    X = np.column_stack([rng.normal(2 * y - 1, 1.0), rng.normal(2 * a - 1, 0.3)])
    return X, y, a


def fit(X, y, weights=None):
    return LogisticRegression().fit(X, y, sample_weight=weights)


def evaluate(model, X, y, a):
    correct = model.predict(X) == y
    groups = {name: float(correct[(y == yy) & (a == aa)].mean()) for name, (yy, aa) in GROUPS.items()}
    return {"overall": float(correct.mean()), "worst_group": min(groups.values()), "groups": groups}


def plot(y, a, results):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1, 2]})
    counts = np.array([[np.sum((y == yy) & (a == aa)) for aa in (0, 1)] for yy in (0, 1)])
    left.imshow(counts, cmap="Blues")
    left.set_xticks([0, 1], ["sand", "grass"])
    left.set_yticks([0, 1], ["camel", "cow"])
    for i in range(2):
        for j in range(2):
            left.text(j, i, counts[i, j], ha="center", va="center", fontsize=14,
                      color="white" if counts[i, j] > counts.max() / 2 else "black")
    left.set_title("Training data is lopsided")

    x = np.arange(len(GROUPS))
    for k, ((method, r), color) in enumerate(zip(results.items(), [GREY, NEG, POS])):
        right.bar(x + (k - 1) * 0.27, list(r["groups"].values()), 0.27, color=color, label=method)
    right.set_xticks(x, [g.replace(" on ", "\non ") for g in GROUPS])
    right.set_ylim(0, 1.2)
    right.set_ylabel("Test accuracy")
    right.set_title("Which groups does each method fail on?")
    right.legend(frameon=False, ncol=3)
    fig.tight_layout()
    save(fig, "05_shortcuts")


def main():
    apply_style()
    rng = np.random.default_rng(0)
    X, y, a = make_data(4000, 0.95, rng)
    X_test, y_test, a_test = make_data(20000, 0.50, rng)

    erm = fit(X, y)

    # Group reweighting: every (label, background) group gets the same total weight
    group = 2 * y + a
    reweighted = fit(X, y, len(y) / (4 * np.bincount(group)[group]))

    # JTT: upweight the samples that the first model got wrong, then retrain
    wrong = erm.predict(X) != y
    jtt = fit(X, y, np.where(wrong, JTT_UPWEIGHT, 1))

    results = {name: evaluate(m, X_test, y_test, a_test)
               for name, m in [("ERM", erm), ("Group reweighting", reweighted), ("JTT", jtt)]}
    # ERM on data with the same correlation as training (the background still "works")
    X_like, y_like, a_like = make_data(20000, 0.95, rng)
    same = evaluate(erm, X_like, y_like, a_like)
    print(f"ERM on 95% data    overall {same['overall']:.3f}  worst group {same['worst_group']:.3f}")

    out = ROOT / "reports" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "05_shortcuts.json").write_text(json.dumps(results, indent=2))
    plot(y, a, results)
    for name, r in results.items():
        print(f"{name:18s} overall {r['overall']:.3f}  worst group {r['worst_group']:.3f}")


if __name__ == "__main__":
    main()