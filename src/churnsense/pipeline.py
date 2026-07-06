"""End-to-end churn prediction pipeline."""

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.churnsense.data import generate_customer_data
from src.churnsense.features import FEATURE_COLS, build_features
from src.churnsense.model import (
    evaluate_model,
    load_model,
    predict_proba,
    save_model,
    train_model,
    tune_threshold,
)


def run_pipeline(
    n_customers: int = 5000,
    test_size: float = 0.2,
    val_size: float = 0.2,
    save_path: str | None = "model.joblib",
    scaler_path: str | None = "scaler.joblib",
) -> dict:
    """Run the full churn prediction pipeline."""

    data = generate_customer_data(n_customers)
    data = build_features(data)
    print(f"Generated {len(data)} customer records. Churn rate: {data['churned'].mean():.3f}")
    print(f"Feature dimensions: {len(FEATURE_COLS)} features\n")

    X_raw = data[FEATURE_COLS].values
    y = data["churned"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=test_size, random_state=42, stratify=y
    )

    val_fraction = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_fraction, random_state=42, stratify=y_train
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    model = train_model(X_train_scaled, y_train)
    print("\nModel trained (Logistic Regression, balanced class weights).")

    threshold = tune_threshold(model, X_val_scaled, y_val)
    print(f"Tuned threshold: {threshold:.3f}")

    metrics = evaluate_model(model, X_test_scaled, y_test, threshold)
    print(f"\nTest set results (threshold={metrics['threshold']:.3f}):")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1_score']:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TN={metrics['confusion_matrix'][0][0]}  FP={metrics['confusion_matrix'][0][1]}")
    print(f"  FN={metrics['confusion_matrix'][1][0]}  TP={metrics['confusion_matrix'][1][1]}")

    print(f"\nFeature importance (coefficients):")
    for name, coef in sorted(zip(FEATURE_COLS, model.coef_[0]), key=lambda x: abs(x[1]), reverse=True):
        print(f"  {name:25s} {coef:+.4f}")

    if save_path:
        save_model(model, save_path)
        joblib.dump(scaler, scaler_path)
        print(f"\nModel saved to {save_path}")
        print(f"Scaler saved to {scaler_path}")

    return {
        "model": model,
        "scaler": scaler,
        "metrics": metrics,
        "data": data,
    }


RAW_INPUT_COLS = [
    "plan", "tenure_months", "users_per_account", "logins_per_user",
    "api_calls_per_user", "storage_gb", "support_tickets",
    "support_hours", "integration_count", "monthly_cost", "lifetime_value",
]


def predict_new(
    customer_data: pd.DataFrame, model_path: str = "model.joblib", scaler_path: str = "scaler.joblib"
) -> np.ndarray:
    """Load model and scaler, then predict churn for new customer data."""
    missing = [col for col in RAW_INPUT_COLS if col not in customer_data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Required: {RAW_INPUT_COLS}")
    model = load_model(model_path)
    scaler: StandardScaler = joblib.load(scaler_path)
    customer_data = build_features(customer_data)
    X = customer_data[FEATURE_COLS].values
    X_scaled = scaler.transform(X)
    return predict_proba(model, X_scaled)
