"""
Phase 1: ML Model Training Script
Run ONCE before starting the API server.

Download datasets from Kaggle:
  obesity.csv   → https://www.kaggle.com/datasets/fatemehmehrparvar/obesity-levels
  nutrition.csv → https://www.kaggle.com/datasets/niharika41298/nutrition-details-for-most-common-foods

Place them in:  datasets/obesity.csv  and  datasets/nutrition.csv

Usage:
    python train_model.py
    python train_model.py --dataset datasets/obesity.csv
"""

import argparse
import os
import warnings

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

CATEGORICAL_COLS = [
    "Gender", "family_history_with_overweight", "FAVC", "CAEC",
    "SMOKE", "SCC", "CALC", "MTRANS",
]
TARGET_COL = "NObeyesdad"
MODEL_DIR = "ml_model"


def train(dataset_path: str) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────────
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}\n"
            "Download from: https://www.kaggle.com/datasets/fatemehmehrparvar/obesity-levels"
        )

    df = pd.read_csv(dataset_path)
    print(f"\n[INFO] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"[INFO] Target distribution:\n{df[TARGET_COL].value_counts()}\n")

    # ── Feature engineering ───────────────────────────────────────────────────
    df["BMI"] = df["Weight"] / (df["Height"] ** 2)

    # ── Encode categoricals ───────────────────────────────────────────────────
    encoders: dict = {}
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    # ── Encode target ─────────────────────────────────────────────────────────
    le_target = LabelEncoder()
    df[TARGET_COL] = le_target.fit_transform(df[TARGET_COL])
    encoders[TARGET_COL] = le_target

    feature_cols = [c for c in df.columns if c != TARGET_COL]
    X = df[feature_cols]
    y = df[TARGET_COL]

    # ── Train / test split ────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Train RandomForest ────────────────────────────────────────────────────
    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("=" * 60)
    print(f"  Accuracy : {acc * 100:.2f}%")
    print("=" * 60)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le_target.classes_))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # ── Feature importance ────────────────────────────────────────────────────
    importance_df = pd.DataFrame(
        {"feature": feature_cols, "importance": clf.feature_importances_}
    ).sort_values("importance", ascending=False)
    print("\nTop 10 Feature Importances:")
    print(importance_df.head(10).to_string(index=False))

    # ── Save artifacts ────────────────────────────────────────────────────────
    joblib.dump(clf, f"{MODEL_DIR}/obesity_model.pkl")
    joblib.dump(
        {"encoders": encoders, "feature_cols": list(feature_cols)},
        f"{MODEL_DIR}/encoders.pkl",
    )
    with open(f"{MODEL_DIR}/accuracy.txt", "w") as f:
        f.write(str(round(acc, 4)))

    print(f"\n[✔] Saved → {MODEL_DIR}/obesity_model.pkl")
    print(f"[✔] Saved → {MODEL_DIR}/encoders.pkl")
    print(f"[✔] Saved → {MODEL_DIR}/accuracy.txt")
    print("\n[INFO] Now start the server: uvicorn app.main:app --reload\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the obesity classification model")
    parser.add_argument(
        "--dataset",
        default="datasets/obesity.csv",
        help="Path to the obesity CSV dataset (default: datasets/obesity.csv)",
    )
    args = parser.parse_args()
    train(args.dataset)
