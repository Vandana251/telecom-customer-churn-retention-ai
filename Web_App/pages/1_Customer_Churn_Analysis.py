"""Customer Churn Analysis (EDA) page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (
    load_analytics_summary,
    missing_artifact_message,
    render_kpi_card,
    render_page_header,
)

render_page_header(
    badge="Exploratory Data Analysis",
    title="Customer Churn Analysis",
    subtitle="Observed 30-day churn patterns across 582,576 subscriber snapshots with verified churn outcomes (Jan–Dec 2025).",
)

summary = load_analytics_summary()
if summary is None:
    missing_artifact_message("analytics_summary.json", "Section 2: EDA")
    st.stop()

ds = summary["dataset"]
eda = summary["eda"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Overall Churn Rate", f"{ds['overall_churn_rate_pct']:.2f}%", "Known outcomes denominator")
with c2:
    render_kpi_card("Churned Customers", f"{ds['churned_count']:,}", f"Out of {ds['known_churn_rows']:,} labeled")
with c3:
    render_kpi_card("Highest-Churn Contract", "Month-to-month", "20.61% vs 12.09% Two-year")
with c4:
    render_kpi_card("Highest-Churn Region", "East (18.10%)", "Lowest: West (15.89%)")

st.write("")

# Row 1: Overall Distribution + Contract Type
col1, col2 = st.columns([1.0, 1.3], gap="large")

with col1:
    dist_df = pd.DataFrame(
        [
            {"Status": "No Churn (0)", "Count": ds["retained_count"]},
            {"Status": "Churn (1)", "Count": ds["churned_count"]},
        ]
    )
    fig_donut = px.pie(
        dist_df,
        names="Status",
        values="Count",
        hole=0.55,
        color="Status",
        color_discrete_map={"No Churn (0)": "#4C78A8", "Churn (1)": "#F58518"},
        title="Overall Churn Distribution (n = 582,576)",
    )
    fig_donut.update_traces(textinfo="percent+label")
    fig_donut.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=350, showlegend=False)
    st.plotly_chart(fig_donut, width="stretch")

with col2:
    contract_df = pd.DataFrame(eda["by_contract"]).sort_values("churn_rate_pct", ascending=False)
    fig_contract = px.bar(
        contract_df,
        x="category",
        y="churn_rate_pct",
        text="churn_rate_pct",
        color="churn_rate_pct",
        color_continuous_scale="Oranges",
        title="Churn Rate by Contract Type (%) — Chi-Square p = 0.0",
        labels={"category": "Contract Type", "churn_rate_pct": "Churn Rate (%)"},
    )
    fig_contract.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_contract.update_layout(
        margin=dict(l=10, r=10, t=42, b=10),
        height=350,
        coloraxis_showscale=False,
        plot_bgcolor="white",
    )
    fig_contract.update_yaxes(range=[0, 25], gridcolor="#E2E8F0")
    st.plotly_chart(fig_contract, width="stretch")

# Row 2: Plan Type + Region + Source Channel
col3, col4, col5 = st.columns(3, gap="medium")

with col3:
    plan_df = pd.DataFrame(eda["by_plan"]).sort_values("churn_rate_pct", ascending=False)
    fig_plan = px.bar(
        plan_df,
        x="category",
        y="churn_rate_pct",
        text="churn_rate_pct",
        color_discrete_sequence=["#4C78A8"],
        title="Churn Rate by Plan Type (%)",
        labels={"category": "Plan Type", "churn_rate_pct": "Churn Rate (%)"},
    )
    fig_plan.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_plan.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=330, plot_bgcolor="white")
    fig_plan.update_yaxes(range=[0, 21], gridcolor="#E2E8F0")
    st.plotly_chart(fig_plan, width="stretch")

with col4:
    region_df = pd.DataFrame(eda["by_region"]).sort_values("churn_rate_pct", ascending=False)
    fig_region = px.bar(
        region_df,
        x="category",
        y="churn_rate_pct",
        text="churn_rate_pct",
        color_discrete_sequence=["#2A8C82"],
        title="Churn Rate by Region (%)",
        labels={"category": "Region", "churn_rate_pct": "Churn Rate (%)"},
    )
    fig_region.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_region.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=330, plot_bgcolor="white")
    fig_region.update_yaxes(range=[0, 22], gridcolor="#E2E8F0")
    st.plotly_chart(fig_region, width="stretch")

with col5:
    channel_df = pd.DataFrame(eda["by_channel"]).sort_values("churn_rate_pct", ascending=False)
    fig_channel = px.bar(
        channel_df,
        x="category",
        y="churn_rate_pct",
        text="churn_rate_pct",
        color_discrete_sequence=["#6366F1"],
        title="Churn Rate by Source Channel (%)",
        labels={"category": "Source Channel", "churn_rate_pct": "Churn Rate (%)"},
    )
    fig_channel.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_channel.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=330, plot_bgcolor="white")
    fig_channel.update_yaxes(range=[0, 21], gridcolor="#E2E8F0")
    st.plotly_chart(fig_channel, width="stretch")

# Row 3: Monthly Churn Trend + Satisfaction vs Churn
col6, col7 = st.columns([1.2, 1.0], gap="large")

with col6:
    monthly_df = pd.DataFrame(eda["monthly_trend"])
    fig_month = px.line(
        monthly_df,
        x="month",
        y="churn_rate_pct",
        markers=True,
        text="churn_rate_pct",
        title="Monthly Churn Rate Trend (Jan–Dec 2025)",
        labels={"month": "Snapshot Month", "churn_rate_pct": "Churn Rate (%)"},
    )
    fig_month.update_traces(
        line=dict(color="#1E3A5F", width=3),
        marker=dict(size=8, color="#2A8C82"),
        texttemplate="%{text:.2f}%",
        textposition="top center",
    )
    fig_month.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=360, plot_bgcolor="white")
    fig_month.update_yaxes(range=[16.0, 17.8], gridcolor="#E2E8F0")
    st.plotly_chart(fig_month, width="stretch")

with col7:
    sat_df = pd.DataFrame(eda["by_satisfaction"])
    fig_sat = px.bar(
        sat_df,
        x="satisfaction_score",
        y="churn_rate_pct",
        text="churn_rate_pct",
        color="churn_rate_pct",
        color_continuous_scale="RdYlGn_r",
        title="Churn Rate by Satisfaction Score (1–5)",
        labels={"satisfaction_score": "Satisfaction Score", "churn_rate_pct": "Churn Rate (%)"},
    )
    fig_sat.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_sat.update_layout(
        margin=dict(l=10, r=10, t=42, b=10),
        height=360,
        coloraxis_showscale=False,
        plot_bgcolor="white",
    )
    fig_sat.update_yaxes(range=[0, 90], gridcolor="#E2E8F0")
    st.plotly_chart(fig_sat, width="stretch")

# Interactive Breakdown Table
st.markdown('<div class="section-title">Detailed Breakdown Explorer</div>', unsafe_allow_html=True)
dimension = st.selectbox(
    "Select dimension to inspect counts and churn rates:",
    options=[
        ("Contract Type", "by_contract"),
        ("Plan Type", "by_plan"),
        ("Region", "by_region"),
        ("Source Channel", "by_channel"),
        ("Satisfaction Score (1–5)", "by_satisfaction"),
        ("Monthly Fee Group (INR)", "by_fee_group"),
        ("Tenure Group (Months)", "by_tenure_group"),
    ],
    format_func=lambda x: x[0],
)
st.dataframe(pd.DataFrame(eda[dimension[1]]), width="stretch", hide_index=True)

st.markdown(
    '<div class="scope-note">'
    "<strong>Key Observations:</strong> Contract type (Month-to-month 20.61% vs. Two-year 12.09%) and "
    "customer satisfaction (77.84% churn at score 1 vs. 5.84% at score 5) show the sharpest churn "
    "gradients. Plan type and source channel vary by less than 0.25 percentage points. Monthly churn "
    "stays stable between 16.64% and 17.19% throughout 2025."
    "</div>",
    unsafe_allow_html=True,
)
