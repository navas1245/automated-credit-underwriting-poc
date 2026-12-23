# Automated Credit Underwriting POC

A small end-to-end POC exploring how to combine traditional bank policy rules with an explainable ML model for retail personal loan underwriting.

## Why I built this
In most retail banks, pure manual underwriting is slow, while pure "black box" ML models cannot be deployed easily because compliance teams need clear reasons for rejections and borderline cases. 

This POC tests a hybrid flow:
1. Run hard bank policy checks first (age, min salary, bounced checks, 50% DTI cap).
2. Score passing applications with a trained gradient boosting model (`HistGradientBoostingClassifier`, ROC-AUC: 0.8389 on synthetic test data).
3. Return the top 3 SHAP factors explaining what pushed the risk score up or down.
4. Route borderline applications (25%–60% predicted default probability) to a `MANUAL REVIEW` bucket with a structured summary and checklist for a human underwriter.
5. Append every decision to a local JSONL audit log (`audit_log.jsonl`).

## Project structure
- `generate_credit_data.py` – Creates a 10,000-row synthetic retail loan dataset with basic risk correlations (DTI, bureau score, missed payments, employer type).
- `train_model.py` – Trains the model, prints evaluation metrics, and saves the artifact (`credit_model_artifact.joblib`) with `joblib`.
- `app.py` – FastAPI service exposing `POST /api/v1/underwrite` and `GET /api/v1/audit-log`.
- `dashboard.py` – Simple Streamlit UI to adjust applicant values and test the API live.

## Running locally
Note: Built and tested on macOS (Intel) with Python 3.9. Using `HistGradientBoostingClassifier` instead of XGBoost here to avoid local OpenMP (`libomp`) dependency issues on Intel Macs.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt