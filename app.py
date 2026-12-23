import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

import joblib
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel, Field

# 1. Initialize FastAPI app
app = FastAPI(
    title="Automated Credit Underwriting Engine (POC)",
    description="Hybrid rules + ML + SHAP explainable decisioning API with audit logging and Grey-Zone Copilot.",
    version="1.1.0",
)

MODEL_VERSION = "hgb-credit-v1.0"
AUDIT_LOG_PATH = Path("audit_log.jsonl")

# 2. Load trained model artifact & SHAP explainer once at startup
artifact = joblib.load("credit_model_artifact.joblib")
model = artifact["model"]
feature_columns = artifact["feature_columns"]
explainer = shap.TreeExplainer(model)

# 3. Request & Response Schemas


class LoanApplication(BaseModel):
    applicant_id: str = Field(default="APP-999001", examples=["APP-999001"])
    age: int = Field(..., ge=18, le=75, examples=[34])
    employer_category: Literal["Govt", "Semi-Govt",
                               "Private-Listed", "Private-SME"] = "Semi-Govt"
    employment_tenure_months: int = Field(..., ge=0, examples=[36])
    monthly_salary: float = Field(..., gt=0, examples=[16000])
    existing_emi_total: float = Field(..., ge=0, examples=[4000])
    requested_loan_amount: float = Field(..., gt=0, examples=[120000])
    loan_tenure_months: int = Field(..., ge=6, le=120, examples=[48])
    credit_bureau_score: int = Field(..., ge=300, le=850, examples=[620])
    missed_payments_12m: int = Field(..., ge=0, examples=[1])
    active_credit_cards: int = Field(..., ge=0, examples=[2])
    bounced_checks_12m: int = Field(..., ge=0, examples=[0])


class ReasonFactor(BaseModel):
    feature: str
    value: float
    direction: str
    shap_impact: float


class UnderwriterBrief(BaseModel):
    summary: str
    key_risk_drivers: List[str]
    mitigating_factors: List[str]
    verification_checklist: List[str]
    suggested_action: str


class UnderwritingResponse(BaseModel):
    applicant_id: str
    model_version: str
    decision: Literal["AUTO-APPROVE", "MANUAL REVIEW", "AUTO-DECLINE"]
    decision_source: Literal["HARD_POLICY_RULE", "ML_MODEL"]
    new_emi: float
    total_dti_ratio: float
    default_probability: Optional[float] = None
    policy_violations: List[str] = []
    top_3_reasons: List[ReasonFactor] = []
    underwriter_brief: Optional[UnderwriterBrief] = None

# 4. Helper: Calculate illustrative monthly EMI (~6% annual rate)


def calculate_emi(principal: float, tenure_months: int, annual_rate: float = 0.06) -> float:
    r = annual_rate / 12
    return round(principal * (r * (1 + r) ** tenure_months) / ((1 + r) ** tenure_months - 1), 2)

# 5. Helper: Append immutable audit record (JSON Lines format)


def write_audit_log(req: LoanApplication, resp: UnderwritingResponse) -> None:
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "applicant_id": req.applicant_id,
        "model_version": resp.model_version,
        "decision": resp.decision,
        "decision_source": resp.decision_source,
        "default_probability": resp.default_probability,
        "total_dti_ratio": resp.total_dti_ratio,
        "policy_violations": resp.policy_violations,
        "top_3_reasons": [r.dict() for r in resp.top_3_reasons],
        "input_snapshot": req.dict(),
    }
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

# 6. Helper: Grey-Zone AI Underwriter Copilot Brief


def generate_underwriter_brief(
    req: LoanApplication,
    prob: float,
    total_dti_ratio: float,
    top_reasons: List[ReasonFactor],
) -> UnderwriterBrief:
    risk_drivers = [
        f"{r.feature} = {r.value} (SHAP impact: {r.shap_impact:+.3f})"
        for r in top_reasons
        if r.direction == "INCREASES risk"
    ]
    mitigating = [
        f"{r.feature} = {r.value} (SHAP impact: {r.shap_impact:+.3f})"
        for r in top_reasons
        if r.direction == "DECREASES risk"
    ]

    if req.employer_category in ("Govt", "Semi-Govt"):
        mitigating.append(
            f"Stable employer category ({req.employer_category}) with {req.employment_tenure_months} months tenure.")
    if req.bounced_checks_12m == 0:
        mitigating.append("No bounced checks recorded in the last 12 months.")

    checklist = [
        "Verify last 6 months of salary-transfer bank statements for cash-flow consistency."
    ]
    if req.missed_payments_12m > 0:
        checklist.append(
            f"Request explanation/proof of settlement for {req.missed_payments_12m} missed payment(s) in the last 12 months."
        )
    if total_dti_ratio > 0.40:
        checklist.append(
            f"Confirm whether applicant is willing to extend tenure or reduce loan amount to bring DTI ({total_dti_ratio:.1%}) below 40%."
        )
    if req.employer_category == "Private-SME":
        checklist.append(
            "Verify company listing status and employer salary-certificate authenticity.")

    summary = (
        f"Applicant {req.applicant_id} sits in the Grey Zone with a {prob:.1%} predicted default probability "
        f"and {total_dti_ratio:.1%} total DTI. Hard policy rules passed, so human review is recommended "
        f"before issuing an offer."
    )

    suggested_action = (
        "Approve conditionally with reduced amount/longer tenure"
        if prob < 0.42
        else "Hold pending senior underwriter review and bank statement verification"
    )

    return UnderwriterBrief(
        summary=summary,
        key_risk_drivers=risk_drivers or [
            "Borderline overall risk profile across combined features."],
        mitigating_factors=mitigating or [
            "Passed all hard regulatory policy checks."],
        verification_checklist=checklist,
        suggested_action=suggested_action,
    )

# 7. Main Underwriting Endpoint


@app.post("/api/v1/underwrite", response_model=UnderwritingResponse)
def underwrite_loan(req: LoanApplication):
    new_emi = calculate_emi(req.requested_loan_amount, req.loan_tenure_months)
    total_dti_ratio = round(
        (req.existing_emi_total + new_emi) / req.monthly_salary, 4)

    # --- Layer 1: Hard Bank Policy Rules (Knock-out checks BEFORE ML) ---
    violations = []
    if req.monthly_salary < 5000:
        violations.append(
            "Minimum monthly salary requirement (5,000) not met.")
    if total_dti_ratio > 0.50:
        violations.append(
            f"Total Debt-to-Income ratio ({total_dti_ratio:.1%}) exceeds 50% regulatory cap.")
    if req.bounced_checks_12m >= 2:
        violations.append(
            f"Too many bounced checks in last 12 months ({req.bounced_checks_12m}).")
    if req.age < 21 or req.age > 60:
        violations.append(
            f"Applicant age ({req.age}) is outside eligible range (21–60).")

    if violations:
        resp = UnderwritingResponse(
            applicant_id=req.applicant_id,
            model_version=MODEL_VERSION,
            decision="AUTO-DECLINE",
            decision_source="HARD_POLICY_RULE",
            new_emi=new_emi,
            total_dti_ratio=total_dti_ratio,
            default_probability=None,
            policy_violations=violations,
            top_3_reasons=[],
            underwriter_brief=None,
        )
        write_audit_log(req, resp)
        return resp

    # --- Layer 2: ML Risk Scoring + SHAP Explainability ---
    raw_row = {
        "age": req.age,
        "employment_tenure_months": req.employment_tenure_months,
        "monthly_salary": req.monthly_salary,
        "existing_emi_total": req.existing_emi_total,
        "requested_loan_amount": req.requested_loan_amount,
        "loan_tenure_months": req.loan_tenure_months,
        "new_emi": new_emi,
        "total_dti_ratio": total_dti_ratio,
        "credit_bureau_score": req.credit_bureau_score,
        "missed_payments_12m": req.missed_payments_12m,
        "active_credit_cards": req.active_credit_cards,
        "bounced_checks_12m": req.bounced_checks_12m,
    }

    for col in feature_columns:
        if col.startswith("employer_category_"):
            category_name = col.replace("employer_category_", "")
            raw_row[col] = 1 if req.employer_category == category_name else 0

    X_input = pd.DataFrame([raw_row])[feature_columns]

    prob = float(model.predict_proba(X_input)[0, 1])
    shap_vals = explainer.shap_values(X_input)[0]

    contributions = sorted(
        zip(feature_columns, X_input.iloc[0].values, shap_vals),
        key=lambda x: abs(x[2]),
        reverse=True,
    )[:3]

    top_reasons = [
        ReasonFactor(
            feature=feat,
            value=round(float(val), 4),
            direction="INCREASES risk" if impact > 0 else "DECREASES risk",
            shap_impact=round(float(impact), 4),
        )
        for feat, val, impact in contributions
    ]

    # --- Layer 3: Decision Routing & Grey-Zone Copilot ---
    brief = None
    if prob < 0.25:
        decision = "AUTO-APPROVE"
    elif prob <= 0.60:
        decision = "MANUAL REVIEW"
        brief = generate_underwriter_brief(
            req, prob, total_dti_ratio, top_reasons)
    else:
        decision = "AUTO-DECLINE"

    resp = UnderwritingResponse(
        applicant_id=req.applicant_id,
        model_version=MODEL_VERSION,
        decision=decision,
        decision_source="ML_MODEL",
        new_emi=new_emi,
        total_dti_ratio=total_dti_ratio,
        default_probability=round(prob, 4),
        policy_violations=[],
        top_3_reasons=top_reasons,
        underwriter_brief=brief,
    )
    write_audit_log(req, resp)
    return resp

# 8. Audit Log Viewer Endpoint


@app.get("/api/v1/audit-log")
def get_audit_log(limit: int = 20):
    if not AUDIT_LOG_PATH.exists():
        return {"total_returned": 0, "records": []}
    lines = AUDIT_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    records = [json.loads(line) for line in lines[-limit:]][::-1]
    return {"total_returned": len(records), "records": records}
