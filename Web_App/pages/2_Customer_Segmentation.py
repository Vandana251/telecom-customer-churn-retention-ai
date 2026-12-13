"""Customer Segmentation (K-Means) page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (
    load_analytics_summary,
    load_kmeans_bundle,
    missing_artifact_message,
    render_kpi_card,
    render_page_header,
)

render_page_header(
    badge="Unsupervised Learning · K-Means (k = 4)",
    title="Customer Segmentation",
    subtitle="Behavioral and service-experience customer segments learned from 372,602 training records (Jan–Aug 2025).",
)

summary = load_analytics_summary()
kmeans_bundle = load_kmeans_bundle()

if summary is None and kmeans_bundle is None:
    missing_artifact_message("kmeans_pipeline.joblib", "Section 4.12: K-Means Clustering")
    st.stop()

clusters = kmeans_bundle["cluster_profiles"] if kmeans_bundle else summary["clusters"]
cdf = pd.DataFrame(clusters)
cdf["Cluster Label"] = [
    f"Cluster {c}" for c in cdf["cluster"]
]

SEGMENT_DESCRIPTIONS = {
    0: {
        "name": "High-Friction / Elevated Churn Risk",
        "summary": (
            "Moderate-to-low monthly spend (₹400.15) and modest data usage (11.49 GB), "
            "but suffers the worst network quality (5.26% dropped calls), highest support contacts (2.07), "
            "lowest satisfaction (3.00 / 5), and a 33.29% churn rate—more than triple Cluster 3."
        ),
    },
    1: {
        "name": "Mid-to-High Tier Stable Users",
        "summary": (
            "Above-average monthly fee (₹836.73) and steady data usage (37.60 GB) with low support friction "
            "(0.97 contacts) and strong satisfaction (3.98 / 5), resulting in a below-average 14.87% churn rate."
        ),
    },
    2: {
        "name": "Heavy Data / High-Spend Power Users",
        "summary": (
            "Highest monthly fee (₹1,204.11) and highest data consumption (90.19 GB/month) with solid "
            "satisfaction (3.88 / 5) and moderate churn (16.70%), close to the overall dataset average."
        ),
    },
    3: {
        "name": "Low-Usage / High-Satisfaction Loyal Base",
        "summary": (
            "Largest segment (160,611 records; 43.11%). Lowest monthly fee (₹356.81) and lowest data usage "
            "(9.34 GB), paired with the fewest dropped calls (2.28%), fewest support contacts (0.69), "
            "highest satisfaction (4.26 / 5), and the lowest churn rate (10.31%)."
        ),
    },
}

# Top KPI Cards
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Segments Identified", "4 Clusters", "KMeans(n_clusters=4, n_init=10)")
with c2:
    render_kpi_card("Highest-Risk Cluster", "Cluster 0 (33.29%)", "75,095 records · Avg sat 3.00")
with c3:
    render_kpi_card("Most Loyal Cluster", "Cluster 3 (10.31%)", "160,611 records · Avg sat 4.26")
with c4:
    render_kpi_card("Highest-ARPU Cluster", "Cluster 2 (₹1,204.11)", "90.19 GB avg monthly usage")

st.write("")

col1, col2 = st.columns(2, gap="large")

with col1:
    fig_churn = px.bar(
        cdf,
        x="Cluster Label",
        y="churn_rate_pct",
        text="churn_rate_pct",
        color="churn_rate_pct",
        color_continuous_scale="Reds",
        title="Observed Churn Rate by K-Means Cluster (%)",
        labels={"churn_rate_pct": "Churn Rate (%)"},
    )
    fig_churn.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_churn.update_layout(
        margin=dict(l=10, r=10, t=42, b=10),
        height=350,
        coloraxis_showscale=False,
        plot_bgcolor="white",
    )
    fig_churn.update_yaxes(range=[0, 40], gridcolor="#E2E8F0")
    st.plotly_chart(fig_churn, width="stretch")

with col2:
    fig_scatter = px.scatter(
        cdf,
        x="data_usage_gb",
        y="monthly_fee_inr",
        size="size",
        color="churn_rate_pct",
        color_continuous_scale="RdYlGn_r",
        text="Cluster Label",
        title="Cluster Spend vs. Data Usage (Bubble Size = Cluster Count)",
        labels={
            "data_usage_gb": "Avg Data Usage (GB)",
            "monthly_fee_inr": "Avg Monthly Fee (INR)",
            "churn_rate_pct": "Churn (%)",
        },
    )
    fig_scatter.update_traces(textposition="top center")
    fig_scatter.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=350, plot_bgcolor="white")
    fig_scatter.update_xaxes(gridcolor="#E2E8F0")
    fig_scatter.update_yaxes(gridcolor="#E2E8F0")
    st.plotly_chart(fig_scatter, width="stretch")

# Service Experience comparison chart
metric_view = st.selectbox(
    "Compare clusters across service & usage metrics:",
    options=[
        ("Dropped Call Rate (%)", "dropped_call_rate_pct"),
        ("Support Contacts (30d)", "support_contacts_30d"),
        ("Satisfaction Score (1–5)", "satisfaction_score_1_to_5"),
        ("Average Monthly Fee (INR)", "monthly_fee_inr"),
        ("Average Data Usage (GB)", "data_usage_gb"),
        ("Cluster Size (Records)", "size"),
    ],
    format_func=lambda x: x[0],
)

fig_metric = px.bar(
    cdf,
    x="Cluster Label",
    y=metric_view[1],
    text=metric_view[1],
    color_discrete_sequence=["#1E3A5F"],
    title=f"Cluster Comparison: {metric_view[0]}",
    labels={metric_view[1]: metric_view[0]},
)
fig_metric.update_traces(textposition="outside")
fig_metric.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=320, plot_bgcolor="white")
fig_metric.update_yaxes(gridcolor="#E2E8F0")
st.plotly_chart(fig_metric, width="stretch")

st.markdown('<div class="section-title">Cluster Profiles & Churn Table</div>', unsafe_allow_html=True)
display_cols = cdf[
    [
        "Cluster Label",
        "size",
        "share_pct",
        "tenure_months",
        "monthly_fee_inr",
        "data_usage_gb",
        "dropped_call_rate_pct",
        "support_contacts_30d",
        "satisfaction_score_1_to_5",
        "churn_rate_pct",
    ]
].rename(
    columns={
        "size": "Size",
        "share_pct": "Share (%)",
        "tenure_months": "Avg Tenure (mo)",
        "monthly_fee_inr": "Avg Fee (INR)",
        "data_usage_gb": "Avg Data (GB)",
        "dropped_call_rate_pct": "Dropped Calls (%)",
        "support_contacts_30d": "Support Contacts",
        "satisfaction_score_1_to_5": "Satisfaction (1-5)",
        "churn_rate_pct": "Churn Rate (%)",
    }
)
st.dataframe(display_cols, width="stretch", hide_index=True)

st.markdown('<div class="section-title">Business Characteristics by Segment</div>', unsafe_allow_html=True)
col_a, col_b = st.columns(2, gap="medium")
for idx, cid in enumerate([0, 1, 2, 3]):
    target_col = col_a if idx % 2 == 0 else col_b
    info = SEGMENT_DESCRIPTIONS[cid]
    row = cdf[cdf["cluster"] == cid].iloc[0]
    with target_col:
        st.markdown(
            f"""
            <div class="kpi-card" style="margin-bottom: 0.75rem;">
                <div class="kpi-label">Cluster {cid} · {int(row['size']):,} records ({row['churn_rate_pct']:.2f}% Churn)</div>
                <div style="font-weight:700; font-size:1.05rem; color:#0F172A; margin-bottom:0.35rem;">{info['name']}</div>
                <div style="font-size:0.88rem; color:#475569; line-height:1.45;">{info['summary']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
