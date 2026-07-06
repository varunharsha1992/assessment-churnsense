"""Tests for ChurnSense pipeline modules."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.churnsense.data import generate_customer_data
from src.churnsense.features import FEATURE_COLS, build_features, prepare_ml_data
from src.churnsense.model import (
    evaluate_model,
    predict,
    predict_proba,
    save_model,
    load_model,
    train_model,
    tune_threshold,
)
from src.churnsense.pipeline import RAW_INPUT_COLS, predict_new, run_pipeline


class TestDataGeneration:
    def test_generates_correct_shape(self):
        df = generate_customer_data(100)
        assert len(df) == 100
        assert "churned" in df.columns
        assert "churn_probability" in df.columns

    def test_churn_rate_within_range(self):
        df = generate_customer_data(5000)
        rate = df["churned"].mean()
        assert 0.05 <= rate <= 0.30

    def test_plan_distribution(self):
        df = generate_customer_data(5000)
        counts = df["plan"].value_counts(normalize=True)
        assert "free" in counts.index
        assert "starter" in counts.index
        assert "pro" in counts.index
        assert "enterprise" in counts.index


class TestFeatureEngineering:
    def test_build_features_adds_columns(self):
        df = generate_customer_data(100)
        result = build_features(df)
        for col in FEATURE_COLS:
            assert col in result.columns, f"Missing feature: {col}"

    def test_feature_count(self):
        df = generate_customer_data(100)
        result = build_features(df)
        assert len(FEATURE_COLS) == 24

    def test_prepare_ml_data_returns_scaled(self):
        df = generate_customer_data(100)
        df = build_features(df)
        X_scaled, scaler = prepare_ml_data(df)
        assert isinstance(X_scaled, np.ndarray)
        assert isinstance(scaler, StandardScaler)
        assert X_scaled.shape[1] == len(FEATURE_COLS)
        assert abs(X_scaled.mean()) < 1e-10
        assert abs(X_scaled.std() - 1.0) < 0.1

    def test_prepare_ml_data_with_existing_scaler(self):
        df = generate_customer_data(100)
        df = build_features(df)
        _, scaler = prepare_ml_data(df)
        X_scaled2, scaler2 = prepare_ml_data(df, scaler)
        assert scaler2 is scaler
        assert np.allclose(X_scaled2, prepare_ml_data(df)[0])

    def test_one_hot_plan_encoding(self):
        df = generate_customer_data(100)
        df = build_features(df)
        for plan in ["starter", "pro", "enterprise"]:
            assert f"plan_{plan}" in df.columns
        assert "plan_encoded" not in df.columns
        assert "is_paid" not in df.columns
        assert (df["plan_starter"] + df["plan_pro"] + df["plan_enterprise"]).max() <= 1

    def test_raw_input_cols_are_subset_of_data_cols(self):
        df = generate_customer_data(100)
        assert all(col in df.columns for col in RAW_INPUT_COLS)


class TestModel:
    def test_train_model(self):
        df = generate_customer_data(500)
        df = build_features(df)
        X, _ = prepare_ml_data(df)
        y = df["churned"].values
        model = train_model(X, y)
        assert hasattr(model, "coef_")
        assert model.coef_.shape[1] == len(FEATURE_COLS)

    def test_predict_returns_binary(self):
        df = generate_customer_data(500)
        df = build_features(df)
        X, _ = prepare_ml_data(df)
        y = df["churned"].values
        model = train_model(X, y)
        preds = predict(model, X)
        assert set(np.unique(preds)).issubset({0, 1})
        assert len(preds) == len(y)

    def test_predict_proba_returns_probabilities(self):
        df = generate_customer_data(500)
        df = build_features(df)
        X, _ = prepare_ml_data(df)
        y = df["churned"].values
        model = train_model(X, y)
        probs = predict_proba(model, X)
        assert np.all((0 <= probs) & (probs <= 1))

    def test_tune_threshold_returns_valid(self):
        df = generate_customer_data(500)
        df = build_features(df)
        X, _ = prepare_ml_data(df)
        y = df["churned"].values
        model = train_model(X, y)
        threshold = tune_threshold(model, X, y)
        assert 0 < threshold < 1

    def test_evaluate_model_returns_keys(self):
        df = generate_customer_data(500)
        df = build_features(df)
        X, _ = prepare_ml_data(df)
        y = df["churned"].values
        model = train_model(X, y)
        metrics = evaluate_model(model, X, y)
        for key in ["accuracy", "auc_roc", "precision", "recall", "f1_score", "confusion_matrix", "threshold"]:
            assert key in metrics

    def test_save_and_load_model(self, tmp_path):
        df = generate_customer_data(500)
        df = build_features(df)
        X, _ = prepare_ml_data(df)
        y = df["churned"].values
        model = train_model(X, y)
        path = str(tmp_path / "test_model.joblib")
        save_model(model, path)
        loaded = load_model(path)
        assert np.allclose(loaded.coef_, model.coef_)


class TestPipeline:
    def test_run_pipeline_returns_dict(self):
        result = run_pipeline(
            n_customers=500,
            save_path=None,
            scaler_path=None,
        )
        assert "model" in result
        assert "scaler" in result
        assert "metrics" in result
        assert "data" in result
        assert result["metrics"]["accuracy"] > 0

    def test_save_and_load_artifacts(self, tmp_path):
        model_path = str(tmp_path / "model.joblib")
        scaler_path = str(tmp_path / "scaler.joblib")
        result = run_pipeline(
            n_customers=500,
            save_path=model_path,
            scaler_path=scaler_path,
        )
        import joblib
        loaded_scaler = joblib.load(scaler_path)
        assert isinstance(loaded_scaler, StandardScaler)

    def test_predict_new_with_valid_data(self, tmp_path):
        result = run_pipeline(n_customers=500, save_path=None, scaler_path=None)
        raw = result["data"].head(10).copy()
        raw = raw[RAW_INPUT_COLS]
        model_path = str(tmp_path / "model.joblib")
        scaler_path = str(tmp_path / "scaler.joblib")
        save_model(result["model"], model_path)
        import joblib
        joblib.dump(result["scaler"], scaler_path)
        probs = predict_new(raw, model_path, scaler_path)
        assert len(probs) == 10
        assert np.all((0 <= probs) & (probs <= 1))

    def test_predict_new_raises_on_missing_columns(self, tmp_path):
        result = run_pipeline(n_customers=500, save_path=None, scaler_path=None)
        bad_data = pd.DataFrame({"plan": ["free"], "tenure_months": [6]})
        model_path = str(tmp_path / "model.joblib")
        scaler_path = str(tmp_path / "scaler.joblib")
        save_model(result["model"], model_path)
        import joblib
        joblib.dump(result["scaler"], scaler_path)
        with pytest.raises(ValueError, match="Missing required columns"):
            predict_new(bad_data, model_path, scaler_path)