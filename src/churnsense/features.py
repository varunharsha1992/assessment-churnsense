"""Feature engineering for churn prediction."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PLANS_ORDERED = ["free", "starter", "pro", "enterprise"]


def _add_usage_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Create ratio and interaction features."""
    df = df.copy()
    df["tickets_per_user"] = df["support_tickets"] / np.maximum(df["users_per_account"], 1)
    df["api_per_login"] = df["api_calls_per_user"] / np.maximum(df["logins_per_user"], 1)
    df["storage_per_user"] = df["storage_gb"] / np.maximum(df["users_per_account"], 1)
    df["cost_per_user"] = df["monthly_cost"] / np.maximum(df["users_per_account"], 1)
    return df


def _encode_plan(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode plan and create a premium flag."""
    df = df.copy()
    for plan in PLANS_ORDERED[1:]:
        df[f"plan_{plan}"] = (df["plan"] == plan).astype(int)
    return df


def _tenure_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """Bucket tenure into lifecycle stages."""
    df = df.copy()
    df["is_new"] = (df["tenure_months"] < 3).astype(int)
    df["is_established"] = ((df["tenure_months"] >= 3) & (df["tenure_months"] < 12)).astype(int)
    df["is_loyal"] = (df["tenure_months"] >= 12).astype(int)
    return df


def _engagement_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Flag low-engagement and high-risk behaviors."""
    df = df.copy()
    df["low_login"] = (df["logins_per_user"] < 5).astype(int)
    df["low_api"] = (df["api_calls_per_user"] < 20).astype(int)
    df["high_support"] = (df["support_tickets"] > 5).astype(int)
    df["low_integrations"] = (df["integration_count"] < 2).astype(int)
    return df


def _add_support_severity(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["support_hours_per_ticket"] = df["support_hours"] / np.maximum(df["support_tickets"], 1)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature transformations."""
    df = _add_usage_ratios(df)
    df = _encode_plan(df)
    df = _tenure_buckets(df)
    df = _engagement_flags(df)
    df = _add_support_severity(df)
    return df


FEATURE_COLS = [
    "tenure_months", "users_per_account", "logins_per_user",
    "api_calls_per_user", "storage_gb", "support_tickets",
    "support_hours", "integration_count", "monthly_cost",
    "lifetime_value", "tickets_per_user", "api_per_login",
    "storage_per_user", "cost_per_user",
    "plan_starter", "plan_pro", "plan_enterprise",
    "is_new", "is_established", "is_loyal", "low_login", "low_api",
    "high_support", "low_integrations",
    "support_hours_per_ticket",
]


def prepare_ml_data(df: pd.DataFrame, scaler: StandardScaler | None = None) -> tuple[np.ndarray, StandardScaler]:
    """Scale features using provided or new scaler."""
    X = df[FEATURE_COLS].values
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    return X_scaled, scaler
