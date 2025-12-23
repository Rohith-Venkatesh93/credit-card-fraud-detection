"""
Train a baseline fraud detection model.

Usage:
  python src/train.py --data data/raw/creditcard.csv --model_out models/logreg_balanced.joblib
"""
import argparse
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to creditcard.csv")
    parser.add_argument("--model_out", default="models/logreg_balanced.joblib")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )

    model.fit(X_train, y_train)

    joblib.dump(model, args.model_out)
    print(f"Saved model -> {args.model_out}")


if __name__ == "__main__":
    main()
