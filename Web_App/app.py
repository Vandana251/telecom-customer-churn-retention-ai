"""Main Streamlit entry point and Home Dashboard for NovaLink Mobile (UC05)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (
    apply_custom_styles,
    load_analytics_summary,
    missing_artifact_message,
    render_kpi_card,
    render_page_header,
)

st.set_page_config(
    page_title="NovaLink Mobile | Telecom AI Retention",
    page_icon=":material/cell_tower:",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_styles()


def render_home_dashboard() -> None:
    """Render the executive Home Dashboard page."""
    render_page_header(
        badge="Manthan Hackathon 2.0 · UC05",
        title="NovaLink Mobile — Telecom Customer Plan Fit & Retention",
        subtitle=(
            "Evidence-led analytics, churn risk prioritization (capped at 8% review capacity), "
            "customer segmentation, and next-month data usage forecasting."
        ),
    )

    summary = load_analytics_summary()
    if summary is None:
        missing_artifact_message("analytics_summary.json", "Data Cleaning & EDA / Model Evaluation")
        return

    ds = summary["dataset"]
    splits = summary["splits"]
    rq = summary["retention_queue"]
    reg_test = summary["model_metrics"]["regression"]["test"]

    # Top KPI cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Clean Subscribers",
            f"{ds['clean_rows']:,}",
            f"From {ds['raw_rows']:,} raw rows ({ds['duplicates_removed']:,} duplicates removed)",
        )
    with c2:
        render_kpi_card(
            "Observed Churn Rate",
            f"{ds['overall_churn_rate_pct']:.2f}%",
            f"{ds['churned_count']:,} churned / {ds['known_churn_rows']:,} known labels",
        )
    with c3:
        render_kpi_card(
            "8% Review Queue (Val)",
            f"{rq['val_queue_max_8pct']:,} / {rq['val_eligible']:,}",
            f"Precision: {rq['val_precision']:.0%} · Recall: {rq['val_recall']:.0%} (HGB)",
        )
    with c4:
        render_kpi_card(
            "Data Forecast R² (Test)",
            f"{reg_test['r2']:.4f}",
            f"MAE: {reg_test['mae']:.2f} GB · RMSE: {reg_test['rmse']:.2f} GB",
        )

    st.markdown(
        '<div class="scope-note">'
        "<strong>Decision-Support Scope:</strong> All metrics reflect verified outputs from "
        "<code>Hack.ipynb</code> on 2025 monthly snapshots. Retention queue rankings are a "
        "<strong>human review aid only</strong> and do not represent causal proof that outreach prevents churn."
        "</div>",
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.15, 1.0], gap="large")

    with col_left:
        st.markdown('<div class="section-title">Business Problem & Objectives</div>', unsafe_allow_html=True)
        st.markdown(
            """
            NovaLink Mobile operates across five regions (`South`, `North`, `West`, `Central`, `East`)
            with monthly service, billing, network quality, and support snapshots. Retention teams can
            review **at most 8% of eligible customers** per cycle and need trustworthy, leak-free
            analytics to prioritize outreach and evaluate mobile plan fit.

            **Core Objectives:**
            1. **Clean & Audit Data:** Validate `600,000` JSONL records, remove `7,200` exact duplicates, standardize labels, and preserve valid rows when individual measurements are invalid.
            2. **Diagnose Churn Drivers:** Quantify churn across plans, contracts, regions, channels, tenure, fees, and satisfaction.
            3. **Predict Next-30-Day Churn:** Compare Logistic Regression, `HistGradientBoostingClassifier`, and a Keras MLP on strict temporal splits.
            4. **Segment Customers:** Discover usage and service-friction clusters using K-Means (`k=4`).
            5. **Forecast Next-Month Data Usage:** Estimate `next_month_data_gb` with `HistGradientBoostingRegressor`.
            6. **Enforce 8% Review Capacity:** Rank eligible subscribers by predicted churn risk without exceeding the 8% operational ceiling.
            """
        )

    with col_right:
        st.markdown('<div class="section-title">Dataset & Temporal Split Overview</div>', unsafe_allow_html=True)
        split_df = pd.DataFrame(
            [
                {"Split": "Train (Jan–Aug)", "Task": "Classification", "Rows": splits["train_cls"]},
                {"Split": "Validation (Sep–Oct)", "Task": "Classification", "Rows": splits["val_cls"]},
                {"Split": "Test (Nov–Dec)", "Task": "Classification", "Rows": splits["test_cls"]},
                {"Split": "Train (Jan–Aug)", "Task": "Regression", "Rows": splits["train_reg"]},
                {"Split": "Validation (Sep–Oct)", "Task": "Regression", "Rows": splits["val_reg"]},
                {"Split": "Test (Nov–Dec)", "Task": "Regression", "Rows": splits["test_reg"]},
            ]
        )
        fig = px.bar(
            split_df,
            x="Split",
            y="Rows",
            color="Task",
            barmode="group",
            text_auto=",",
            color_discrete_sequence=["#1E3A5F", "#2A8C82"],
            title="Chronological Train / Validation / Test Sample Sizes",
        )
        fig.update_layout(
            margin=dict(l=10, r=10, t=42, b=10),
            height=320,
            legend_title_text="",
            plot_bgcolor="white",
        )
        fig.update_yaxes(gridcolor="#E2E8F0")
        st.plotly_chart(fig, width="stretch")

    st.markdown('<div class="section-title">Dataset Accounting Summary</div>', unsafe_allow_html=True)
    acct_df = pd.DataFrame(
        [
            {"Metric": "Raw JSONL Records", "Count": f"{ds['raw_rows']:,}", "Notes": "20 fields (Jan–Dec 2025)"},
            {"Metric": "Exact Duplicates Removed", "Count": f"{ds['duplicates_removed']:,}", "Notes": "Verified exact copies"},
            {"Metric": "Clean Unique Subscribers", "Count": f"{ds['clean_rows']:,}", "Notes": "100% unique customer_id"},
            {"Metric": "Known Churn Labels", "Count": f"{ds['known_churn_rows']:,}", "Notes": f"{ds['unknown_churn_rows']:,} unknown/invalid excluded from churn scoring"},
            {"Metric": "Valid Next-Month Usage Targets", "Count": f"{ds['valid_next_month_data_rows']:,}", "Notes": "Used for regression training and evaluation"},
        ]
    )
    st.dataframe(acct_df, width="stretch", hide_index=True)


pages = [
    st.Page(render_home_dashboard, title="Home Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/1_Customer_Churn_Analysis.py", title="Customer Churn Analysis", icon=":material/analytics:"),
    st.Page("pages/2_Customer_Segmentation.py", title="Customer Segmentation", icon=":material/hub:"),
    st.Page("pages/3_Churn_Prediction.py", title="Churn Prediction", icon=":material/online_prediction:"),
    st.Page("pages/4_Data_Usage_Forecasting.py", title="Data Usage Forecasting", icon=":material/data_usage:"),
    st.Page("pages/5_Retention_Prioritization.py", title="Retention Prioritization", icon=":material/checklist:"),
    st.Page("pages/6_Model_Performance.py", title="Model Performance", icon=":material/monitoring:"),
    st.Page("pages/7_Final_Deliverables.py", title="Final Deliverables", icon=":material/folder_open:"),
]

with st.sidebar:
    st.markdown("### NovaLink Mobile")
    st.caption("UC05 · Telecom Plan Fit & Retention")
    st.divider()

pg = st.navigation(pages)

with st.sidebar:
    st.divider()
    st.caption("Manthan Hackathon 2.0")
    st.caption("Review Capacity Limit: Max 8.0%")

pg.run()
