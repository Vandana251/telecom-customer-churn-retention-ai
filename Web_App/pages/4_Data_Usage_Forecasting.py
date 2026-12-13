"""Next-Month Data Usage Forecasting page."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from utils import (
    CHANNEL_OPTIONS,
    CONTRACT_OPTIONS,
    PLAN_DEFAULTS,
    PLAN_OPTIONS,
    REGION_OPTIONS,
    load_regression_bundle,
    missing_artifact_message,
    render_kpi_card,
    render_page_header,
    transform_customer_features,
)

render_page_header(
    badge="Supervised Regression · HistGradientBoostingRegressor",
    title="Next-Month Data Usage Forecasting",
    subtitle="Estimate next-month mobile data usage (GB) and compare predicted demand against the subscriber's current plan allowance.",
)

bundle = load_regression_bundle()
if bundle is None:
    missing_artifact_message("regression_pipeline.joblib", "Section 5: Data Usage Forecasting – Regression")
    st.stop()

with st.form("usage_forecast_form"):
    st.markdown('<div class="section-title">Subscriber Snapshot Inputs</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        region = st.selectbox("Region", REGION_OPTIONS, index=0)
        plan_type = st.selectbox("Plan Type", PLAN_OPTIONS, index=1)
        contract_type = st.selectbox("Contract Type", CONTRACT_OPTIONS, index=1)
        source_channel = st.selectbox("Source Channel", CHANNEL_OPTIONS, index=0)
        tenure_months = st.number_input("Tenure (Months)", min_value=1, max_value=240, value=36, step=1)

    with col2:
        default_fee = PLAN_DEFAULTS[plan_type]["fee"]
        default_allow = PLAN_DEFAULTS[plan_type]["allowance"]
        monthly_fee_inr = st.number_input("Monthly Fee (INR)", min_value=0.0, max_value=10000.0, value=default_fee, step=10.0)
        data_allowance_gb = st.number_input("Current Plan Data Allowance (GB)", min_value=1, max_value=1000, value=default_allow, step=5)
        data_usage_gb = st.number_input("Observed Month Data Usage (GB)", min_value=0.0, max_value=500.0, value=24.0, step=0.5)
        voice_minutes = st.number_input("Voice Minutes", min_value=0.0, max_value=5000.0, value=350.0, step=10.0)
        bill_late_days = st.number_input("Bill Late Days", min_value=0, max_value=120, value=0, step=1)

    with col3:
        dropped_call_rate_pct = st.number_input("Dropped Call Rate (%)", min_value=0.0, max_value=100.0, value=2.2, step=0.1)
        avg_download_mbps = st.number_input("Average Download Speed (Mbps)", min_value=0.0, max_value=2500.0, value=70.0, step=1.0)
        network_outage_minutes_30d = st.number_input("Network Outage (Minutes, 30d)", min_value=0.0, max_value=43200.0, value=4.0, step=0.5)
        support_contacts_30d = st.number_input("Support Contacts (Last 30d)", min_value=0, max_value=50, value=1, step=1)
        satisfaction_score_1_to_5 = st.slider("Satisfaction Score (1–5)", min_value=1, max_value=5, value=4)

    submitted = st.form_submit_button("Forecast Next-Month Data Usage", type="primary", width="stretch")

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

    X_input = transform_customer_features(customer_input, bundle, include_scaler=False)
    predicted_gb = max(0.0, float(bundle["reg_model"].predict(X_input)[0]))
    diff_gb = predicted_gb - float(data_allowance_gb)
    utilization_pct = (predicted_gb / float(data_allowance_gb)) * 100.0

    if predicted_gb > data_allowance_gb:
        fit_status = "Exceeds Allowance"
        fit_detail = f"+{diff_gb:.2f} GB projected overage — subscriber may face throttling or overage friction."
    elif utilization_pct >= 80.0:
        fit_status = "Near Plan Capacity"
        fit_detail = f"{utilization_pct:.1f}% of allowance — closely aligned with current plan."
    elif utilization_pct >= 30.0:
        fit_status = "Well Within Allowance"
        fit_detail = f"{abs(diff_gb):.2f} GB remaining headroom ({utilization_pct:.1f}% utilization)."
    else:
        fit_status = "Under-Utilized Plan"
        fit_detail = f"Only {utilization_pct:.1f}% of allowance projected — subscriber may be over-provisioned."

    st.markdown('<div class="section-title">Forecast & Plan-Fit Comparison</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Predicted Next-Month Usage", f"{predicted_gb:.2f} GB", "Test MAE: ±4.30 GB · R²: 0.9529")
    with c2:
        render_kpi_card("Plan Allowance", f"{data_allowance_gb} GB", f"{plan_type} Plan ({utilization_pct:.1f}% projected use)")
    with c3:
        render_kpi_card("Plan Fit Assessment", fit_status, fit_detail)

    # Interactive Comparison Chart
    fig = go.Figure(
        data=[
            go.Bar(
                name="Observed Month Usage",
                x=["Data Volume (GB)"],
                y=[data_usage_gb],
                marker_color="#64748B",
                text=[f"{data_usage_gb:.2f} GB"],
                textposition="outside",
            ),
            go.Bar(
                name="Predicted Next-Month Usage",
                x=["Data Volume (GB)"],
                y=[predicted_gb],
                marker_color="#2A8C82" if predicted_gb <= data_allowance_gb else "#E15759",
                text=[f"{predicted_gb:.2f} GB"],
                textposition="outside",
            ),
            go.Bar(
                name="Plan Data Allowance",
                x=["Data Volume (GB)"],
                y=[data_allowance_gb],
                marker_color="#1E3A5F",
                text=[f"{data_allowance_gb:.0f} GB"],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Observed Usage vs. Predicted Next-Month Usage vs. Plan Allowance",
        yaxis_title="Gigabytes (GB)",
        height=350,
        margin=dict(l=10, r=10, t=45, b=10),
        plot_bgcolor="white",
    )
    fig.update_yaxes(gridcolor="#E2E8F0")
    st.plotly_chart(fig, width="stretch")
