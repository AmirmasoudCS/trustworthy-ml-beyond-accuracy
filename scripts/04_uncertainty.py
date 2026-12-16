"""Part 4: aleatoric and epistemic uncertainty from a 5-model ensemble."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt

from tml.metrics import decompose_uncertainty
from tml.plotting import GREY, NEG, POS, apply_style, save

SAMPLES = {
    "Sample 1\n(in distribution)": [0.80, 0.78, 0.82, 0.79, 0.81],
    "Sample 2\n(out of distribution)": [0.10, 0.90, 0.30, 0.75, 0.50],
}


def plot(results):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    names = list(SAMPLES)
    for i, name in enumerate(names):
        left.scatter(SAMPLES[name], [i] * 5, s=110, color=NEG, alpha=0.75)
        left.scatter(results[name]["mean"], i, marker="|", s=900, color=POS, lw=3)
    left.set_yticks(range(len(names)), names)
    left.set_ylim(1.5, -0.5)
    left.set_xlim(0, 1)
    left.set_xlabel("Predicted probability (bar = mean)")
    left.set_title("Do the five models agree?")

    aleatoric = [results[n]["aleatoric"] for n in names]
    epistemic = [results[n]["epistemic"] for n in names]
    right.bar(names, aleatoric, color=GREY, label="aleatoric")
    right.bar(names, epistemic, bottom=aleatoric, color=POS, label="epistemic")
    right.set_ylim(0, 1.3)
    right.set_ylabel("Uncertainty (bits)")
    right.set_title("Where does the uncertainty come from?")
    right.legend(frameon=False, ncol=2)
    fig.tight_layout()
    save(fig, "04_uncertainty")


def main():
    apply_style()
    results = {name: decompose_uncertainty(p) for name, p in SAMPLES.items()}
    out = ROOT / "reports" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "04_uncertainty.json").write_text(json.dumps(results, indent=2))
    plot(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()