"""Model Performance Comparison & Audit page."""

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
    badge="Temporal Validation & Test Audit",
    title="Model Performance",
    subtitle="Verified classification and regression results from Hack.ipynb with strict separation between validation (Sep–Oct) and final test (Nov–Dec).",
)

summary = load_analytics_summary()
if summary is None:
    missing_artifact_message("analytics_summary.json", "Section 4.14–4.16 & Section 5")
    st.stop()

metrics = summary["model_metrics"]
val_cls = metrics["classification_validation"]
test_cls = metrics["classification_test"]
reg = metrics["regression"]

# Section 1: Classification Validation vs Final Test
st.markdown('<div class="section-title">1. Classification Models — Validation Set (Sep–Oct 2025, n = 104,830)</div>', unsafe_allow_html=True)

val_table = pd.DataFrame(
    [
        {
            "Model": r["model"],
            "Threshold": r["threshold"],
            "Accuracy": r["accuracy"],
            "Churn Precision": r["churn_precision"],
            "Churn Recall": r["churn_recall"],
            "Churn F1-Score": r["churn_f1"],
            "ROC-AUC": "Not available in Hack.ipynb" if r["roc_auc"] is None else r["roc_auc"],
            "PR-AUC": "Not available in Hack.ipynb" if r["pr_auc"] is None else r["pr_auc"],
        }
        for r in val_cls
    ]
)
st.dataframe(val_table, width="stretch", hide_index=True)

# Visual Comparison of Precision / Recall / F1 across 0.50 models
default_models = [r for r in val_cls if r["threshold"] == 0.50]
chart_rows = []
for r in default_models:
    for metric_name, val in [
        ("Accuracy", r["accuracy"]),
        ("Churn Precision", r["churn_precision"]),
        ("Churn Recall", r["churn_recall"]),
        ("Churn F1-Score", r["churn_f1"]),
    ]:
        chart_rows.append({"Model": r["model"], "Metric": metric_name, "Score": val})

fig_cls = px.bar(
    pd.DataFrame(chart_rows),
    x="Metric",
    y="Score",
    color="Model",
    barmode="group",
    text_auto=".3f",
    color_discrete_sequence=["#4C78A8", "#2A8C82", "#F58518"],
    title="Validation Classification Metrics (Default 0.50 Threshold)",
)
fig_cls.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=340, plot_bgcolor="white")
fig_cls.update_yaxes(range=[0, 1.0], gridcolor="#E2E8F0")
st.plotly_chart(fig_cls, width="stretch")

# Final Test Evaluation
st.markdown('<div class="section-title">2. Classification — Final Test Set (Nov–Dec 2025, n = 105,144)</div>', unsafe_allow_html=True)
test_row = test_cls[0]
t1, t2, t3, t4 = st.columns(4)
with t1:
    render_kpi_card("Test Accuracy (HGB)", f"{test_row['accuracy']:.2f}", "n = 105,144 (18,002 churns)")
with t2:
    render_kpi_card("Test Churn Precision", f"{test_row['churn_precision']:.2f}", "Threshold 0.50")
with t3:
    render_kpi_card("Test Churn Recall", f"{test_row['churn_recall']:.2f}", "2,417 detected / 15,585 missed")
with t4:
    render_kpi_card("Test Churn F1-Score", f"{test_row['churn_f1']:.2f}", "ROC/PR-AUC not run in Hack.ipynb")

st.info(
    "Only **HistGradientBoostingClassifier** was evaluated on the final Nov–Dec test set in `Hack.ipynb` "
    "(Cell 401). Final test-set evaluation for Logistic Regression, Keras MLP, 8%-capacity test queue, "
    "ROC-AUC, and PR-AUC are **not available in `Hack.ipynb`** and require notebook execution."
)

# Confusion Matrices
st.markdown('<div class="section-title">3. Confusion Matrices</div>', unsafe_allow_html=True)
cm_options = {
    "Logistic Regression (Validation, n=104,830)": val_cls[0]["confusion_matrix"],
    "HistGradientBoostingClassifier (Validation, n=104,830)": val_cls[1]["confusion_matrix"],
    "Keras MLP — Hack.ipynb Cell 387 (Validation, n=104,830)": val_cls[3]["confusion_matrix"],
    "HistGradientBoostingClassifier (Final Test, n=105,144)": test_row["confusion_matrix"],
}

cm_cols = st.columns(2, gap="large")
for idx, (label, matrix) in enumerate(cm_options.items()):
    with cm_cols[idx % 2]:
        fig_cm = px.imshow(
            matrix,
            text_auto=",",
            x=["Pred: No Churn", "Pred: Churn"],
            y=["Actual: No Churn", "Actual: Churn"],
            color_continuous_scale="Blues",
            title=label,
        )
        fig_cm.update_layout(margin=dict(l=10, r=10, t=42, b=10), height=300, coloraxis_showscale=False)
        st.plotly_chart(fig_cm, width="stretch")

# Regression Results
st.markdown('<div class="section-title">4. Next-Month Data Usage Forecasting — HistGradientBoostingRegressor</div>', unsafe_allow_html=True)
reg_df = pd.DataFrame(
    [
        {
            "Split": "Validation (Sep–Oct 2025)",
            "Rows": f"{reg['validation']['rows']:,}",
            "MAE (GB)": reg["validation"]["mae"],
            "RMSE (GB)": reg["validation"]["rmse"],
            "R² Score": reg["validation"]["r2"],
            "Median Baseline": "Not available in Hack.ipynb",
        },
        {
            "Split": "Final Test (Nov–Dec 2025)",
            "Rows": f"{reg['test']['rows']:,}",
            "MAE (GB)": reg["test"]["mae"],
            "RMSE (GB)": reg["test"]["rmse"],
            "R² Score": reg["test"]["r2"],
            "Median Baseline": "Not available in Hack.ipynb",
        },
    ]
)
st.dataframe(reg_df, width="stretch", hide_index=True)
