# ChurnSense — SaaS Churn Prediction

## Problem Summary

ChurnSense predicts customer churn for a fictional B2B analytics SaaS product. The business goal is to identify customers at risk of cancellation before they churn, enabling proactive retention campaigns. Key constraints: the solution must work with synthetic data (no real customer data), produce interpretable predictions, and run as a self-contained Python package.

## Technical Approach

### Architecture

A modular pipeline with four stages: data generation, feature engineering, model training, and prediction/evaluation.

### Pipeline Stages

1. **Synthetic Data Generation** (`src/churnsense/data.py`): Generates realistic SaaS customer data with usage patterns, plan tiers, support interactions, and billing history. Churn labels are derived from a latent behavioral model.

2. **Feature Engineering** (`src/churnsense/features.py`): Transforms raw data into ML-ready features — rolling averages (logins, API calls), ratios (support tickets per user), plan-tier encoding, and tenure bucket indicators.

3. **Model Training** (`src/churnsense/model.py`): Logistic Regression via scikit-learn. Chosen for interpretability (coefficients = feature importance) and low compute cost. Handles class imbalance via `class_weight='balanced'`. Includes threshold tuning via precision-recall analysis.

4. **Prediction & Evaluation** (`src/churnsense/pipeline.py`): Orchestrates the full pipeline. Outputs predictions, churn probabilities, and evaluation metrics (precision, recall, F1, AUC-ROC). Saves model and scaler via joblib for reuse.

### Usage

```bash
pip install -r requirements.txt
python -m src.solution
```

## AI Tool Usage

- **OpenCode (Cadra)**: Used to scaffold the package structure, generate synthetic data logic, implement feature engineering, and write the training pipeline. Iterative refinement via natural language prompts for each module.
- **GitHub**: Repository hosting and version control.

## Trade-offs & Limitations

- **Synthetic data**: No real customer data was used. Patterns may not reflect real-world churn dynamics.
- **Logistic Regression**: Simple and interpretable but may underfit complex non-linear relationships. Gradient boosting (XGBoost/LightGBM) would improve accuracy at the cost of interpretability.
- **No feature selection**: All engineered features are used. In production, recursive feature elimination or L1 regularization would reduce noise.
- **No hyperparameter tuning**: Grid search on regularization strength (C) and solver would improve performance.
- **No production serving**: No API layer, no monitoring, no drift detection. These are essential for production deployment.