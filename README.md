# Automated Credit Underwriting Engine (POC)

An enterprise-style Proof of Concept demonstrating a **hybrid, explainable AI credit decisioning architecture** for retail banking.

## Business Problem
Traditional retail loan underwriting suffers from slow manual reviews, while pure "black-box" ML models fail banking regulatory explainability requirements. This POC combines deterministic **hard policy rules**, **gradient-boosted risk scoring**, **SHAP explainability**, a **Human-in-the-Loop (Grey Zone) Copilot**, and **immutable audit logging**.

## Architecture
`Streamlit UI` → `FastAPI Decision Engine` → `Hard Policy Guardrails` → `HistGradientBoosting Model (ROC-AUC: 0.8389)` + `SHAP Explainer` → `Audit Log`

## Key Features
- **Hard Policy Guardrails:** Pre-ML knock-out rules (50% DTI regulatory cap, minimum salary, bounced checks, age eligibility).
- **Explainable ML Scoring:** Outputs Probability of Default (PD) and the **top 3 SHAP risk factors** for every ML-scored decision.
- **Grey-Zone Copilot (`MANUAL REVIEW`):** Generates a structured Underwriter Brief, mitigating factors, and verification checklist for borderline cases (25%–60% default probability).
- **Audit Trail:** Logs every decision with timestamp, model version, input snapshot, and reason codes.

## How to Run Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Terminal 1: Start API
uvicorn app:app --reload

# Terminal 2: Start UI
streamlit run dashboard.py