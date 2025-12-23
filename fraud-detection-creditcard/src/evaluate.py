"""
Evaluate a trained model and export metrics + figures.

Usage:
  python src/evaluate.py --data data/raw/creditcard.csv --model models/logreg_balanced.joblib --out reports
"""
import argparse
import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    ConfusionMatrixDisplay,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to creditcard.csv")
    parser.add_argument("--model", required=True, help="Path to model .joblib")
    parser.add_argument("--out", default="reports", help="Output folder")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    fig_dir = os.path.join(args.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    df = pd.read_csv(args.data)
    X = df.drop(columns=["Class"])
    y = df["Class"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    model = joblib.load(args.model)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= args.threshold).astype(int)

    roc = roc_auc_score(y_test, proba)
    pr = average_precision_score(y_test, proba)
    cm = confusion_matrix(y_test, pred)

    metrics = {
        "model_path": args.model,
        "roc_auc": float(roc),
        "pr_auc": float(pr),
        "confusion_matrix": cm.tolist(),
        "positive_rate_test": float(y_test.mean()),
        "threshold": float(args.threshold),
        "test_size": float(args.test_size),
        "random_state": int(args.random_state),
    }

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # ROC
    plt.figure()
    RocCurveDisplay.from_predictions(y_test, proba)
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "roc_curve.png"), dpi=200)
    plt.close()

    # PR
    plt.figure()
    PrecisionRecallDisplay.from_predictions(y_test, proba)
    plt.title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "pr_curve.png"), dpi=200)
    plt.close()

    # Confusion matrix
    plt.figure()
    ConfusionMatrixDisplay(cm).plot(values_format="d")
    plt.title(f"Confusion Matrix (threshold={args.threshold:.2f})")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "confusion_matrix.png"), dpi=200)
    plt.close()

    print(f"Saved metrics + figures -> {args.out}")


if __name__ == "__main__":
    main()
