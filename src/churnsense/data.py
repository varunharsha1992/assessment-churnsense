"""Synthetic SaaS customer data generation for churn prediction."""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(seed=42)

PLANS = ["free", "starter", "pro", "enterprise"]
MONTHLY_COST = {"free": 0, "starter": 29, "pro": 99, "enterprise": 499}
BASE_CHURN_RATE = {"free": 0.25, "starter": 0.12, "pro": 0.06, "enterprise": 0.03}
N_CUSTOMERS = 5000


def _make_usage_profile(n: int) -> pd.DataFrame:
    """Generate usage and account data for n customers."""
    plan = RNG.choice(PLANS, size=n, p=[0.25, 0.35, 0.30, 0.10])
    tenure_months = np.maximum(1, RNG.exponential(scale=18, size=n)).astype(int)
    users_per_account = np.maximum(1, RNG.poisson(lam=5, size=n))
    logins_per_user = np.maximum(0, RNG.gamma(shape=2, scale=10, size=n))
    api_calls_per_user = np.maximum(0, RNG.gamma(shape=1.5, scale=200, size=n))
    storage_gb = np.maximum(0, RNG.gamma(shape=2, scale=25, size=n))
    support_tickets = np.maximum(0, RNG.poisson(lam=1.5, size=n)).astype(int)
    support_hours = support_tickets * np.maximum(0.1, RNG.exponential(scale=0.5, size=n))
    integration_count = np.maximum(0, RNG.poisson(lam=3, size=n)).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, n + 1)],
        "plan": plan,
        "tenure_months": tenure_months,
        "users_per_account": users_per_account,
        "logins_per_user": logins_per_user,
        "api_calls_per_user": api_calls_per_user,
        "storage_gb": storage_gb,
        "support_tickets": support_tickets,
        "support_hours": support_hours,
        "integration_count": integration_count,
    })

    df["monthly_cost"] = df["plan"].map(MONTHLY_COST)
    df["lifetime_value"] = df["monthly_cost"] * df["tenure_months"]
    return df


def _assign_churn(df: pd.DataFrame) -> pd.DataFrame:
    """Assign churn labels based on usage patterns and plan."""
    base_rates = df["plan"].map(BASE_CHURN_RATE).values
    low_usage_penalty = 0.15 * (df["logins_per_user"] < 5).astype(int).values
    high_tickets_penalty = 0.10 * (df["support_tickets"] > 5).astype(int).values
    short_tenure_penalty = 0.08 * (df["tenure_months"] < 3).astype(int).values
    retention_bonus = 0.05 * (df["integration_count"] >= 5).astype(int).values

    churn_prob = np.clip(base_rates + low_usage_penalty + high_tickets_penalty + short_tenure_penalty - retention_bonus, 0.01, 0.95)
    df["churn_probability"] = churn_prob
    df["churned"] = (RNG.uniform(size=len(df)) < churn_prob).astype(int)
    return df


def generate_customer_data(n: int = N_CUSTOMERS) -> pd.DataFrame:
    """Generate full synthetic customer dataset."""
    df = _make_usage_profile(n)
    df = _assign_churn(df)
    return df
