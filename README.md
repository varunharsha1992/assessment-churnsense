# ChurnSense — SaaS Churn Prediction

A self-contained Python package that predicts customer churn for a fictional B2B analytics SaaS product. Generates synthetic data, engineers features, trains a logistic regression model, and evaluates performance.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the pipeline
python -m src.solution
```

Expected output includes churn rate, feature dimensions, train/val/test split sizes, tuned threshold, test metrics (accuracy, AUC-ROC, precision, recall, F1), confusion matrix, and feature importance coefficients.

## Pipeline Overview

| Stage | Module | Description |
|---|---|---|
| Data Generation | `src/churnsense/data.py` | Synthetic SaaS customer data (5,000 records, 4 plan tiers) |
| Feature Engineering | `src/churnsense/features.py` | 24 features — ratios, one-hot plan encoding, tenure buckets, engagement flags |
| Model Training | `src/churnsense/model.py` | Logistic Regression with balanced class weights + threshold tuning |
| Orchestration | `src/churnsense/pipeline.py` | End-to-end pipeline with train/val/test split, evaluation, model export |

## Project Structure

```
assessment-churnsense/
├── src/
│   ├── __init__.py
│   ├── solution.py              # CLI entry point
│   └── churnsense/
│       ├── __init__.py
│       ├── data.py               # Synthetic data generation
│       ├── features.py           # Feature engineering
│       ├── model.py              # Training, prediction, evaluation
│       └── pipeline.py           # Full pipeline orchestration
├── APPROACH.md                   # Executive framing + technical plan
├── README.md
└── requirements.txt
```

## Reproducing Results

Run `python -m src.solution` with the random seed fixed at 42. Results should be deterministic:

- Expected churn rate: ~12–18%
- Expected AUC-ROC: ~0.70–0.80
- Model and scaler are saved to `model.joblib` and `scaler.joblib`

## Requirements

- Python 3.11+
- Dependencies: numpy, pandas, scikit-learn, scipy, matplotlib, joblib