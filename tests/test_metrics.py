import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.metrics import roc_auc_score
from tml.metrics import auc


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 10, 200) / 10
    y = rng.integers(0, 2, 200)
    assert np.isclose(auc(s, y), roc_auc_score(y, s))


def test_ece_and_brier_by_hand():
    from tml.metrics import brier, ece
    p, y = [0.25, 0.25, 0.25, 0.25], [1, 0, 0, 0]
    assert np.isclose(ece(p, y), 0.0)
    assert np.isclose(brier(p, y), 0.1875)


def test_risk_by_hand():
    from tml.metrics import risk
    # one false positive and one false negative among four samples
    assert np.isclose(risk([0.9, 0.9, 0.1, 0.1], [1, 0, 1, 0], 0.5, 1000, 5000), 1500)


def test_agreeing_models_have_no_epistemic_uncertainty():
    from tml.metrics import decompose_uncertainty
    r = decompose_uncertainty([0.5] * 5)
    assert np.isclose(r["aleatoric"], 1) and np.isclose(r["epistemic"], 0)