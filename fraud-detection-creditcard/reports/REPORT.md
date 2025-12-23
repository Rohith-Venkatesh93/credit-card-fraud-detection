# Evaluation Summary

**Model:** Logistic Regression + StandardScaler (`class_weight="balanced"`)

**Test ROC-AUC:** 0.9721  
**Test PR-AUC:** 0.7190

## Why PR-AUC?
Accuracy is misleading when fraud is rare. PR-AUC focuses on the **positive class** and reflects how well the model finds fraud while controlling false alarms.

## Included figures
- `reports/figures/roc_curve.png`
- `reports/figures/pr_curve.png`
- `reports/figures/confusion_matrix.png`

## Next steps (story/insights)
Use your dashboard / model outputs to write recruiter-friendly insights, e.g.:
- suggested decision threshold based on cost
- top-risk transactions review flow
- monitoring metrics (PR-AUC drift, alert volume)
