"""Part 2: AUC, ECE and Brier for three models, then temperature scaling."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from tml.calibration import apply_temperature, fit_temperature
from tml.data import make_synthetic
from tml.metrics import brier, ece, reliability_bins
from tml.plotting import GREY, NEG, POS, apply_style, save

MODELS = {"p0 (original)": 1.0, "p1 (5z)": 5.0, "p2 (0.2z)": 0.2}


def evaluate(p, y):
    return {"auc": float(roc_auc_score(y, p)), "ece": ece(p, y), "brier": brier(p, y)}


def plot(before, after, y):
    """Reliability diagrams on top, histograms of predictions underneath."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    for col, name in enumerate(before):
        top, bottom = axes[0, col], axes[1, col]
        top.plot([0, 1], [0, 1], "--", color=GREY, label="perfect")
        for probs, color, label in [(before[name], POS, "before"), (after[name], NEG, "after T")]:
            conf, freq, _ = reliability_bins(probs, y)
            top.plot(conf, freq, "o-", color=color, label=label, alpha=0.85)
            bottom.hist(probs, bins=np.linspace(0, 1, 11), histtype="step", color=color, lw=1.6)
        top.set_title(f"{name}\nECE {ece(before[name], y):.3f} → {ece(after[name], y):.3f}")
        bottom.set_xlabel("Predicted probability")
    axes[0, 0].set_ylabel("Observed positive rate")
    axes[1, 0].set_ylabel("Count")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    save(fig, "02_reliability")


def main():
    apply_style()
    z_all, y_all = make_synthetic()
    half = len(z_all) // 2
    z_val, y_val = z_all[:half], y_all[:half]  # used only to fit T
    z, y = z_all[half:], y_all[half:]          # test half
    before, after, results = {}, {}, {}
    for name, scale in MODELS.items():
        T = fit_temperature(scale * z_val, y_val)
        before[name] = expit(scale * z)
        after[name] = apply_temperature(scale * z, T)
        results[name] = {"all_data": evaluate(expit(scale * z_all), y_all),
                         "T": T, "before": evaluate(before[name], y),
                         "after": evaluate(after[name], y)}
    out = ROOT / "reports" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "02_calibration.json").write_text(json.dumps(results, indent=2))
    plot(before, after, y)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()