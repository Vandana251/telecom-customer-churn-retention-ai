"""Retention Prioritization (Maximum 8% Capacity Queue) page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (
    load_analytics_summary,
    load_retention_queue,
    missing_artifact_message,
    render_kpi_card,
    render_page_header,
)

render_page_header(
    badge="Capacity-Constrained Decision Support · Max 8.0%",
    title="Retention Prioritization Queue",
    subtitle="Rank eligible subscribers by HistGradientBoostingClassifier churn risk while strictly enforcing the maximum 8% review capacity.",
)

summary = load_analytics_summary()
if summary is None:
    missing_artifact_message("analytics_summary.json", "Section 4.15: Review Queue – Maximum 8%")
    st.stop()

rq_meta = summary["retention_queue"]

st.markdown(
    '<div class="scope-note">'
    "<strong>UC05 Operational Rule:</strong> At most <strong>8.0%</strong> of eligible customers may enter "
    "the retention review queue. This queue is a <strong>prioritization aid only</strong>—it does not "
    "automatically send offers or prove that outreach will prevent churn."
    "</div>",
    unsafe_allow_html=True,
)

# Cohort and capacity controls
ctrl1, ctrl2 = st.columns([1.2, 1.0], gap="large")
with ctrl1:
    cohort = st.radio(
        "Select Evaluation Cohort:",
        options=[
            ("Validation Set (Sep–Oct 2025 · Matches Hack.ipynb Cell 398)", "val"),
            ("Final Test Set (Nov–Dec 2025 · Scored via Exported HGB)", "test"),
        ],
        format_func=lambda x: x[0],
        horizontal=True,
    )
with ctrl2:
    capacity_pct = st.slider(
        "Review Capacity Limit (% of Eligible Customers — Strictly Capped at 8.0%):",
        min_value=1.0,
        max_value=8.0,
        value=8.0,
        step=0.5,
    )

split_key = cohort[1]
queue_df = load_retention_queue(split_key)
if queue_df is None:
    fname = "retention_queue_val.csv" if split_key == "val" else "retention_queue_test.csv"
    missing_artifact_message(fname, "Section 4.15: Review Queue – Maximum 8%")
    st.stop()

eligible_total = rq_meta["val_eligible"] if split_key == "val" else rq_meta["test_eligible"]
max_allowed = int(eligible_total * (capacity_pct / 100.0))
selected_df = queue_df.head(max_allowed).copy()
actual_pct = (len(selected_df) / eligible_total) * 100.0

# KPI Row
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Eligible Subscribers", f"{eligible_total:,}", "Deduplicated snapshot denominator")
with k2:
    render_kpi_card("Selected Queue Size", f"{len(selected_df):,}", f"Strictly capped at <= {capacity_pct:.1f}%")
with k3:
    render_kpi_card("Queue Share", f"{actual_pct:.2f}%", "Compliant with <= 8.0% rule")
with k4:
    if split_key == "val" and capacity_pct == 8.0:
        render_kpi_card("Verified Val Queue Performance", "52% Prec / 25% Rec", "Hack.ipynb Cell 398 (F1: 0.34)")
    else:
        render_kpi_card("Min Risk Score in Queue", f"{selected_df['predicted_churn_prob'].min() * 100:.2f}%", f"Max: {selected_df['predicted_churn_prob'].max() * 100:.2f}%")

st.write("")

# Filters for operational inspection
f1, f2, f3 = st.columns(3)
with f1:
    sel_regions = st.multiselect("Filter by Region", sorted(selected_df["region"].dropna().unique()))
with f2:
    sel_contracts = st.multiselect("Filter by Contract Type", sorted(selected_df["contract_type"].dropna().unique()))
with f3:
    sel_plans = st.multiselect("Filter by Plan Type", sorted(selected_df["plan_type"].dropna().unique()))

filtered = selected_df.copy()
if sel_regions:
    filtered = filtered[filtered["region"].isin(sel_regions)]
if sel_contracts:
    filtered = filtered[filtered["contract_type"].isin(sel_contracts)]
if sel_plans:
    filtered = filtered[filtered["plan_type"].isin(sel_plans)]

# Charts
c1, c2 = st.columns(2, gap="large")
with c1:
    fig_hist = px.histogram(
        filtered,
        x="predicted_churn_prob",
        nbins=30,
        color_discrete_sequence=["#1E3A5F"],
        title="Risk Score Distribution Within Selected Review Queue",
        labels={"predicted_churn_prob": "Predicted Churn Probability"},
    )
    fig_hist.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=320, plot_bgcolor="white")
    fig_hist.update_yaxes(gridcolor="#E2E8F0")
    st.plotly_chart(fig_hist, width="stretch")

with c2:
    contract_comp = (
        filtered["contract_type"].value_counts().reset_index()
    )
    contract_comp.columns = ["Contract Type", "Queued Customers"]
    fig_comp = px.bar(
        contract_comp,
        x="Contract Type",
        y="Queued Customers",
        text_auto=",",
        color_discrete_sequence=["#2A8C82"],
        title="Queue Composition by Contract Type",
    )
    fig_comp.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=320, plot_bgcolor="white")
    fig_comp.update_yaxes(gridcolor="#E2E8F0")
    st.plotly_chart(fig_comp, width="stretch")

st.markdown(
    f'<div class="section-title">Prioritized Customer Review List (Showing top 200 of {len(filtered):,} matching rows)</div>',
    unsafe_allow_html=True,
)
display_df = filtered.head(200).copy()
display_df["predicted_churn_prob"] = (display_df["predicted_churn_prob"] * 100).round(2)
display_df = display_df.rename(columns={"predicted_churn_prob": "Churn Risk (%)"})
st.dataframe(display_df, width="stretch", hide_index=True)

st.download_button(
    label=f"Download Prioritized Queue CSV ({len(filtered):,} rows)",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name=f"novalink_top_{capacity_pct:.1f}pct_queue_{split_key}.csv",
    mime="text/csv",
)
