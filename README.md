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
| 2 | [Calibration](reports/02_calibration.md) | done | Same AUC (0.804), very different ECE |
| 3 | Cost-sensitive threshold | planned | |
| 4 | Ensemble uncertainty | planned | |
| 5 | Shortcuts and rare groups | planned | |