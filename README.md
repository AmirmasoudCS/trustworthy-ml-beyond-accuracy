# Trustworthy ML: Beyond Accuracy

Course assignment on ranking, calibration, cost-sensitive decisions, uncertainty and shortcut learning.

## Run
```bash
pip install -r requirements.txt
python run_all.py
python -m pytest
```

## Progress
| Part | Topic | Status | Key result |
|---|---|---|---|
| 1 | [AUC](reports/01_auc.md) | done | AUC = 0.833, unchanged by s³ |
| 2 | [Calibration](reports/02_calibration.md) | done | Same AUC (0.807), very different ECE |
| 3 | [Cost-sensitive threshold](reports/03_cost_threshold.md) | done | Risk 803 at t=0.5, 455 at t=1/6 |
| 4 | [Ensemble uncertainty](reports/04_uncertainty.md) | done | Epistemic 0.001 vs. 0.274 bits |
| 5 | [Shortcuts and rare groups](reports/05_shortcuts.md) | done | Worst group 0.34 (ERM) vs. 0.83 (reweighted) |