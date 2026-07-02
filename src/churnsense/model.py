"""Model training, prediction, and evaluation for churn prediction."""

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def train_model(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    """Train a logistic regression classifier with balanced class weights."""
    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def predict(model: LogisticRegression, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Predict binary churn labels at given probability threshold."""
    probs = model.predict_proba(X)[:, 1]
    return (probs >= threshold).astype(int)


def predict_proba(model: LogisticRegression, X: np.ndarray) -> np.ndarray:
    """Return churn probabilities."""
    return model.predict_proba(X)[:, 1]


def tune_threshold(model: LogisticRegression, X_val: np.ndarray, y_val: np.ndarray) -> float:
    """Find optimal threshold by maximizing F1 on validation set."""
    probs = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, probs)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / np.maximum(precisions[:-1] + recalls[:-1], 1e-10)
    best_idx = np.argmax(f1_scores)
    return thresholds[best_idx]


def evaluate_model(
    model: LogisticRegression, X_test: np.ndarray, y_test: np.ndarray, threshold: float = 0.5
) -> dict:
    """Compute evaluation metrics and return as dict."""
    y_pred = predict(model, X_test, threshold)
    y_prob = predict_proba(model, X_test)

    report = classification_report(y_test, y_pred, output_dict=True, target_names=["active", "churned"])
    cm = confusion_matrix(y_test, y_pred)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "auc_roc": roc_auc_score(y_test, y_prob),
        "precision": report["churned"]["precision"],
        "recall": report["churned"]["recall"],
        "f1_score": report["churned"]["f1-score"],
        "confusion_matrix": cm.tolist(),
        "threshold": threshold,
        "classification_report": report,
    }


def save_model(model: LogisticRegression, path: str) -> None:
    """Save trained model to disk."""
    joblib.dump(model, path)


def load_model(path: str) -> LogisticRegression:
    """Load trained model from disk."""
    return joblib.load(path)
