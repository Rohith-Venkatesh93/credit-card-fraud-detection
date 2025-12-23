# Credit Card Fraud Detection (Imbalanced Classification)

**Goal:** Detect fraudulent credit card transactions using supervised learning, with a focus on **precision/recall trade-offs** (fraud is rare).

This project is **portfolio-ready**: clean repo structure, reproducible training script, evaluation report, and saved figures.

## Dataset
This project uses the popular **Credit Card Fraud Detection** dataset (European card transactions, anonymized PCA features).

> ⚠️ The full dataset is **not committed** to GitHub in this repo to keep the repository lightweight.
>
> Place the downloaded file at: `data/raw/creditcard.csv`

A small sample is included for quick checks:
- `data/sample/creditcard_sample.csv` (5,000 rows)

## Quickstart
```bash
# 1) Create a virtual environment (optional)
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Train model (expects data/raw/creditcard.csv)
python src/train.py --data data/raw/creditcard.csv --model_out models/logreg_balanced.joblib

# 4) Evaluate and generate figures + metrics
python src/evaluate.py --data data/raw/creditcard.csv --model models/logreg_balanced.joblib --out reports
```

## What’s inside
- **`src/`**: training + evaluation scripts (reproducible)
- **`reports/`**: metrics + figures for GitHub
- **`models/`**: saved model artifact (small)
- **`notebooks/`**: an end-to-end walkthrough notebook

## Baseline results (example run)
From an example run using Logistic Regression with `class_weight="balanced"`:
- ROC-AUC: **0.9721**
- PR-AUC: **0.7190**

See: `reports/metrics.json` and figures in `reports/figures/`.

## Notes for recruiters
Fraud detection is an **extreme class imbalance** problem. This repo shows:
- clean preprocessing + reproducible pipeline
- evaluation using **PR-AUC** (more meaningful than accuracy here)
- confusion matrix and thresholding discussion

## Next improvements (optional)
- tune threshold using business costs (FP vs FN)
- try tree models (XGBoost/LightGBM) + calibration
- add time-based validation for leakage control
