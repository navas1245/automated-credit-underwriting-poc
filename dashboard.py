import pandas as pd
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Automated Credit Underwriting POC",
    page_icon="🏦",
    layout="wide",
)

st.title("🏦 Automated Credit Underwriting Engine")
st.caption(
    "Hybrid Hard Policy Rules + ML Risk Scoring + SHAP Explainability + Grey-Zone Copilot")

# --- Sidebar: Loan Application Inputs ---
st.sidebar.header("Applicant Profile")

applicant_id = st.sidebar.text_input("Applicant ID", value="APP-999001")
age = st.sidebar.slider("Age", min_value=18, max_value=70, value=34)
employer_category = st.sidebar.selectbox(
    "Employer Category",
    ["Govt", "Semi-Govt", "Private-Listed", "Private-SME"],
    index=1,
)
employment_tenure_months = st.sidebar.slider(
    "Employment Tenure (months)", 0, 240, 36)

st.sidebar.subheader("Financials & Loan Request")
monthly_salary = st.sidebar.number_input(
    "Monthly Salary", min_value=1000, max_value=200000, value=16000, step=500)
existing_emi_total = st.sidebar.number_input(
    "Existing Monthly EMI", min_value=0, max_value=100000, value=4000, step=250)
requested_loan_amount = st.sidebar.number_input(
    "Requested Loan Amount", min_value=10000, max_value=1000000, value=120000, step=5000)
loan_tenure_months = st.sidebar.selectbox(
    "Loan Tenure (months)", [12, 24, 36, 48, 60, 72], index=3)

st.sidebar.subheader("Credit Bureau History")
credit_bureau_score = st.sidebar.slider("Credit Bureau Score", 300, 850, 620)
missed_payments_12m = st.sidebar.slider("Missed Payments (Last 12m)", 0, 6, 1)
active_credit_cards = st.sidebar.slider("Active Credit Cards", 0, 10, 2)
bounced_checks_12m = st.sidebar.slider("Bounced Checks (Last 12m)", 0, 5, 0)

run_btn = st.sidebar.button(
    "Run Underwriting Decision", type="primary", use_container_width=True)

# --- Main Panel: Two Tabs (Decisioning + Audit Log) ---
tab_decision, tab_audit = st.tabs(["Live Decisioning", "Audit Log"])

with tab_decision:
    if run_btn:
        payload = {
            "applicant_id": applicant_id,
            "age": age,
            "employer_category": employer_category,
            "employment_tenure_months": employment_tenure_months,
            "monthly_salary": float(monthly_salary),
            "existing_emi_total": float(existing_emi_total),
            "requested_loan_amount": float(requested_loan_amount),
            "loan_tenure_months": loan_tenure_months,
            "credit_bureau_score": credit_bureau_score,
            "missed_payments_12m": missed_payments_12m,
            "active_credit_cards": active_credit_cards,
            "bounced_checks_12m": bounced_checks_12m,
        }

        try:
            r = requests.post(f"{API_BASE}/api/v1/underwrite",
                              json=payload, timeout=10)
            r.raise_for_status()
            res = r.json()
        except requests.exceptions.RequestException as e:
            st.error(
                f"Could not reach API at {API_BASE}. Make sure `uvicorn app:app --reload` is running.\n\nDetails: {e}")
            st.stop()

        decision = res["decision"]
        prob = res["default_probability"]
        dti = res["total_dti_ratio"]

        # Status Banner
        if decision == "AUTO-APPROVE":
            st.success(
                f"### ✅ Decision: {decision} (Source: {res['decision_source']})")
        elif decision == "MANUAL REVIEW":
            st.warning(
                f"### ⚠️ Decision: {decision} — Grey Zone (Source: {res['decision_source']})")
        else:
            st.error(
                f"### ❌ Decision: {decision} (Source: {res['decision_source']})")

        # Key Metrics Row
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("New Monthly EMI", f"{res['new_emi']:,.2f}")
        c2.metric("Total DTI Ratio", f"{dti:.1%}")
        c3.metric("Default Probability",
                  "N/A (Rule)" if prob is None else f"{prob:.1%}")
        c4.metric("Model Version", res["model_version"])

        st.divider()

        # Hard Policy Violations
        if res["policy_violations"]:
            st.subheader("Policy Rule Violations")
            for v in res["policy_violations"]:
                st.error(f"• {v}")

        # Top 3 SHAP Reasons
        if res["top_3_reasons"]:
            st.subheader("Top 3 Driving Factors (SHAP Explainability)")
            shap_df = pd.DataFrame(res["top_3_reasons"])
            st.dataframe(shap_df, use_container_width=True, hide_index=True)

            # Simple bar chart of SHAP impacts
            chart_df = shap_df.set_index("feature")[["shap_impact"]]
            st.bar_chart(chart_df)

        # Grey-Zone Underwriter Brief
        if res.get("underwriter_brief"):
            brief = res["underwriter_brief"]
            st.divider()
            st.subheader("📝 Grey-Zone AI Underwriter Brief")
            st.info(brief["summary"])

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Key Risk Drivers**")
                for item in brief["key_risk_drivers"]:
                    st.markdown(f"- {item}")
            with col_b:
                st.markdown("**Mitigating Factors**")
                for item in brief["mitigating_factors"]:
                    st.markdown(f"- {item}")

            st.markdown("**Verification Checklist**")
            for item in brief["verification_checklist"]:
                st.checkbox(item, key=item)

            st.markdown(f"**Suggested Action:** `{brief['suggested_action']}`")
    else:
        st.info(
            "Adjust the applicant profile in the sidebar and click **Run Underwriting Decision**.")

with tab_audit:
    st.subheader("Recent Underwriting Decisions (Audit Trail)")
    if st.button("Refresh Audit Log"):
        st.rerun()

    try:
        r = requests.get(f"{API_BASE}/api/v1/audit-log?limit=25", timeout=10)
        r.raise_for_status()
        data = r.json()
        records = data.get("records", [])
        if records:
            summary_rows = [
                {
                    "timestamp_utc": rec["timestamp_utc"],
                    "applicant_id": rec["applicant_id"],
                    "decision": rec["decision"],
                    "source": rec["decision_source"],
                    "default_prob": rec["default_probability"],
                    "dti_ratio": rec["total_dti_ratio"],
                    "model_version": rec["model_version"],
                }
                for rec in records
            ]
            st.dataframe(pd.DataFrame(summary_rows),
                         use_container_width=True, hide_index=True)
        else:
            st.caption(
                "No audit records yet. Run an underwriting decision first.")
    except requests.exceptions.RequestException as e:
        st.error(f"Could not fetch audit log from {API_BASE}: {e}")
