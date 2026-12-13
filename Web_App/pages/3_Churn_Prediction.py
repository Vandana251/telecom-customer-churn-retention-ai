"""Churn Prediction interactive scoring page."""

from __future__ import annotations

import streamlit as st

from utils import (
    CHANNEL_OPTIONS,
    CONTRACT_OPTIONS,
    PLAN_DEFAULTS,
    PLAN_OPTIONS,
    REGION_OPTIONS,
    load_churn_bundle,
    missing_artifact_message,
    render_kpi_card,
    render_page_header,
    transform_customer_features,
)

render_page_header(
    badge="Supervised Classification · HistGradientBoostingClassifier",
    title="Churn Prediction",
    subtitle="Estimate next-30-day churn probability from current snapshot attributes using the pre-trained model.",
)

bundle = load_churn_bundle()
if bundle is None:
    missing_artifact_message("churn_pipeline.joblib", "Section 4.5–4.10: Classification Preprocessing & Model")
    st.stop()

st.markdown(
    '<div class="warning-note">'
    "<strong>Important Estimate Notice:</strong> Predicted probabilities are statistical risk estimates "
    "derived from historical 2025 snapshots. They are <strong>not guaranteed churn outcomes</strong> and do "
    "not prove that outreach will prevent churn."
    "</div>",
    unsafe_allow_html=True,
)

with st.form("churn_prediction_form"):
    st.markdown('<div class="section-title">Subscriber Snapshot Inputs</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        region = st.selectbox("Region", REGION_OPTIONS, index=4)
        plan_type = st.selectbox("Plan Type", PLAN_OPTIONS, index=1)
        contract_type = st.selectbox("Contract Type", CONTRACT_OPTIONS, index=0)
        source_channel = st.selectbox("Source Channel", CHANNEL_OPTIONS, index=0)
        tenure_months = st.number_input("Tenure (Months)", min_value=1, max_value=240, value=18, step=1)

    with col2:
        default_fee = PLAN_DEFAULTS[plan_type]["fee"]
        default_allow = PLAN_DEFAULTS[plan_type]["allowance"]
        monthly_fee_inr = st.number_input("Monthly Fee (INR)", min_value=0.0, max_value=10000.0, value=default_fee, step=10.0)
        data_allowance_gb = st.number_input("Data Allowance (GB)", min_value=0, max_value=1000, value=default_allow, step=5)
        data_usage_gb = st.number_input("Current Month Data Usage (GB)", min_value=0.0, max_value=500.0, value=18.5, step=0.5)
        voice_minutes = st.number_input("Voice Minutes", min_value=0.0, max_value=5000.0, value=320.0, step=10.0)
        bill_late_days = st.number_input("Most Recent Bill Late Days", min_value=0, max_value=120, value=4, step=1)

    with col3:
        dropped_call_rate_pct = st.number_input("Dropped Call Rate (%)", min_value=0.0, max_value=100.0, value=4.5, step=0.1)
        avg_download_mbps = st.number_input("Average Download Speed (Mbps)", min_value=0.0, max_value=2500.0, value=45.0, step=1.0)
        network_outage_minutes_30d = st.number_input("Network Outage (Minutes, 30d)", min_value=0.0, max_value=43200.0, value=8.0, step=0.5)
        support_contacts_30d = st.number_input("Support Contacts (Last 30d)", min_value=0, max_value=50, value=2, step=1)
        satisfaction_score_1_to_5 = st.slider("Satisfaction Score (1–5)", min_value=1, max_value=5, value=3)

    submitted = st.form_submit_button("Estimate Churn Risk", type="primary", width="stretch")

if submitted:
    customer_input = {
        "tenure_months": float(tenure_months),
        "monthly_fee_inr": float(monthly_fee_inr),
        "data_allowance_gb": float(data_allowance_gb),
        "data_usage_gb": float(data_usage_gb),
        "voice_minutes": float(voice_minutes),
        "dropped_call_rate_pct": float(dropped_call_rate_pct),
        "avg_download_mbps": float(avg_download_mbps),
        "network_outage_minutes_30d": float(network_outage_minutes_30d),
        "support_contacts_30d": float(support_contacts_30d),
        "bill_late_days": float(bill_late_days),
        "satisfaction_score_1_to_5": float(satisfaction_score_1_to_5),
        "region": region,
        "plan_type": plan_type,
        "contract_type": contract_type,
        "source_channel": source_channel,
    }

    X_input = transform_customer_features(customer_input, bundle, include_scaler=True)
    hgb_prob = float(bundle["hgb_model"].predict_proba(X_input)[0, 1])
    lr_prob = float(bundle["lr_model"].predict_proba(X_input)[0, 1])

    if hgb_prob >= 0.30:
        risk_label = "High Risk"
        pill_class = "risk-high"
        note = "Exceeds the 0.30 tuned alert threshold used in validation analysis; candidate for top-8% queue review."
    elif hgb_prob >= 0.17:
        risk_label = "Elevated / Moderate Risk"
        pill_class = "risk-med"
        note = "At or above the 16.92% dataset baseline churn rate; monitor if team capacity allows."
    else:
        risk_label = "Low Risk"
        pill_class = "risk-low"
        note = "Below the 16.92% dataset baseline churn rate."

    st.markdown('<div class="section-title">Prediction Results</div>', unsafe_allow_html=True)
    r1, r2, r3 = st.columns(3)
    with r1:
        render_kpi_card("Predicted Churn Probability (HGB)", f"{hgb_prob * 100:.2f}%", "Primary validation-selected model")
    with r2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Risk Category</div>
                <div style="margin-top:0.35rem;"><span class="risk-pill {pill_class}">{risk_label}</span></div>
                <div class="kpi-sub">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r3:
        render_kpi_card("Baseline Logistic Regression", f"{lr_prob * 100:.2f}%", "Linear baseline reference estimate")

    # Contextual risk observations (strictly descriptive from inputs)
    signals = []
    if contract_type == "Month-to-month":
        signals.append("Month-to-month contract (highest observed churn segment at 20.61%)")
    if satisfaction_score_1_to_5 <= 2:
        signals.append(f"Low satisfaction score ({satisfaction_score_1_to_5}/5; scores 1–2 show >50% observed churn)")
    if dropped_call_rate_pct >= 4.0:
        signals.append(f"Elevated dropped call rate ({dropped_call_rate_pct:.1f}% vs. 2.90% non-churn average)")
    if support_contacts_30d >= 2:
        signals.append(f"Multiple recent support contacts ({support_contacts_30d} vs. 0.98 non-churn average)")
    if bill_late_days >= 5:
        signals.append(f"Late bill payment ({bill_late_days} days vs. 3.13 non-churn average)")

    if signals:
        st.markdown("**Observed Snapshot Risk Signals:**")
        for s in signals:
            st.markdown(f"- {s}")
    else:
        st.info("No elevated friction indicators detected in the entered snapshot inputs.")
