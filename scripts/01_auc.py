"""Part 1: AUC by pair counting, and its behaviour under g(s) = s**3."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.metrics import roc_auc_score

from tml.data import LABELS, NAMES, SCORES
from tml.metrics import auc, pair_matrix
from tml.plotting import GREY, NEG, POS, apply_style, save


def plot_scores():
    """Where does each sample sit, before and after cubing the score?"""
    fig, axes = plt.subplots(2, 1, figsize=(9, 3.8), sharex=True)
    for ax, values, title in zip(axes, [SCORES, SCORES**3],
                                 ["Original score s", "Cubed score s³: same order, new spacing"]):
        ax.axhline(0, color=GREY, lw=1, zorder=0)
        for label, color, text in [(1, POS, "positive"), (0, NEG, "negative")]:
            m = LABELS == label
            ax.scatter(values[m], [0] * m.sum(), s=170, color=color, label=text, edgecolor="white")
        for i, (name, x) in enumerate(zip(NAMES, values)):
            ax.annotate(name, (x, 0), xytext=(0, 12 if i % 2 else -20),
                        textcoords="offset points", ha="center")
        ax.set_title(title)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_ylim(-1, 1)
    axes[0].legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    axes[1].set_xlim(-0.03, 1.0)
    fig.tight_layout()
    save(fig, "01_score_strip")


def plot_pairs():
    """Which positive-negative pairs are ranked wrongly?"""
    M = pair_matrix(SCORES, LABELS)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.imshow(M, cmap=ListedColormap(["#E7A27A", "#CFE3F1"]), vmin=0, vmax=1)
    pos, neg = LABELS == 1, LABELS == 0
    ax.set_xticks(range(neg.sum()), [f"{n}\n{s:.2f}" for n, s in zip(NAMES[neg], SCORES[neg])])
    ax.set_yticks(range(pos.sum()), [f"{n}  {s:.2f}" for n, s in zip(NAMES[pos], SCORES[pos])])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "✓" if M[i, j] == 1 else "✗", ha="center", va="center", fontsize=15)
    ax.set_xlabel("Negative samples")
    ax.set_ylabel("Positive samples")
    ax.set_title(f"{int(M.sum())} of {M.size} pairs ranked correctly (AUC = {M.mean():.3f})")
    save(fig, "01_pair_grid")


def main():
    apply_style()
    results = {
        "positives": int(LABELS.sum()),
        "negatives": int((LABELS == 0).sum()),
        "pairs": int(pair_matrix(SCORES, LABELS).size),
        "auc_pairs": auc(SCORES, LABELS),
        "auc_sklearn": float(roc_auc_score(LABELS, SCORES)),
        "auc_cubed": auc(SCORES**3, LABELS),
    }
    out = ROOT / "reports" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "01_auc.json").write_text(json.dumps(results, indent=2))
    plot_scores()
    plot_pairs()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()