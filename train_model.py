"""Train the deployment model exactly as in the notebook: Random Forest
(n_estimators=200, min_samples_leaf=2, class_weight='balanced_subsample',
random_state=42) on the 60% training split, features V1-V28 + log_amount +
hour_sin + hour_cos. Decision threshold = 0.230.

The 99 MB creditcard.csv is NOT included in this folder (too big for GitHub).
Download it from Kaggle (arslanali4343/credit-card-cheating-detection-cccd),
rename it to creditcard.csv and keep it beside this file, then run:
    python train_model.py   ->  creates model.pkl
A ready-made model.pkl is already included, so the app runs without this step.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

FEATURES = [f"V{i}" for i in range(1, 29)] + ["log_amount", "hour_sin", "hour_cos"]
THRESHOLD = 0.230


def add_features(frame):
    out = frame.copy()
    out["log_amount"] = np.log1p(out["Amount"])
    hour = (out["Time"] // 3600) % 24
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out


def main():
    df = pd.read_csv("creditcard.csv").drop_duplicates().reset_index(drop=True)
    df = add_features(df)
    X, y = df[FEATURES], df["Class"]
    X_train_full, _, y_train_full, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)
    X_train, _, y_train, _ = train_test_split(
        X_train_full, y_train_full, test_size=0.25,
        stratify=y_train_full, random_state=42)  # 60/20/20 as in notebook

    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                   class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, "model.pkl", compress=3)
    print(f"Trained on {len(X_train)} rows. Saved model.pkl")
    print(f"Use threshold {THRESHOLD} on the fraud probability.")


if __name__ == "__main__":
    main()
