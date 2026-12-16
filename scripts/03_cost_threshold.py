"""Part 3: choose a decision threshold when the two errors have different costs."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

from tml.data import make_synthetic
from tml.metrics import error_counts, risk
from tml.plotting import GREY, NEG, POS, apply_style, save

C_FP, C_FN = 1000, 5000


def plot(thresholds, risks, marks):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(thresholds, risks, color=GREY, lw=2)
    for (label, t, r), color in zip(marks, [NEG, POS]):
        ax.axvline(t, color=color, ls="--", lw=1)
        ax.scatter(t, r, s=90, color=color, zorder=3, label=f"{label}: t = {t:.3f}, risk = {r:.0f}")
    ax.set_xlabel("Decision threshold t (predict positive if p > t)")
    ax.set_ylabel("Average cost per sample")
    ax.set_title("A lower threshold pays off when misses are expensive")
    ax.legend(frameon=False)
    save(fig, "03_risk_curve")


def main():
    apply_style()
    z, y = make_synthetic(seed=0)
    p = expit(z)
    bayes_t = C_FP / (C_FP + C_FN)

    results = {}
    for name, t in [("bayes", bayes_t), ("default", 0.5)]:
        fp, fn = error_counts(p, y, t)
        results[name] = {"threshold": t, "false_positives": fp, "false_negatives": fn,
                         "risk": risk(p, y, t, C_FP, C_FN)}

    # Part 3c: the same threshold applied to the miscalibrated model p1
    results["p1_at_bayes"] = {"risk": risk(expit(5 * z), y, bayes_t, C_FP, C_FN)}

    thresholds = np.linspace(0, 1, 501)
    risks = [risk(p, y, t, C_FP, C_FN) for t in thresholds]
    results["best_on_grid"] = {"threshold": float(thresholds[np.argmin(risks)]),
                               "risk": float(min(risks))}

    out = ROOT / "reports" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "03_cost_threshold.json").write_text(json.dumps(results, indent=2))
    plot(thresholds, risks, [("Bayes", bayes_t, results["bayes"]["risk"]),
                             ("Default", 0.5, results["default"]["risk"])])
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()