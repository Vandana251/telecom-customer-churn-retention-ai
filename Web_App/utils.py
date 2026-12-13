"""Shared helpers, artifact loaders, styling, and input preparation for Web_App."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

WEB_APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_APP_DIR.parent
MODELS_DIR = WEB_APP_DIR / "models"
ASSETS_DIR = WEB_APP_DIR / "assets"
DELIVERABLES_DIR = PROJECT_ROOT / "Final_Deliverables"

REGION_OPTIONS = ["South", "North", "West", "Central", "East"]
PLAN_OPTIONS = ["Basic", "Standard", "Premium", "Unlimited"]
CONTRACT_OPTIONS = ["Month-to-month", "Annual", "Prepaid", "Two-year"]
CHANNEL_OPTIONS = ["Mobile App", "Web Portal", "Retail Store", "Call Center"]

PLAN_DEFAULTS = {
    "Basic": {"fee": 240.0, "allowance": 5},
    "Standard": {"fee": 440.0, "allowance": 20},
    "Premium": {"fee": 840.0, "allowance": 60},
    "Unlimited": {"fee": 1200.0, "allowance": 150},
}


def apply_custom_styles() -> None:
    """Inject CSS styles from assets/styles.css."""
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def render_page_header(badge: str, title: str, subtitle: str) -> None:
    """Render a consistent SaaS header banner."""
    st.markdown(
        f"""
        <div class="saas-header">
            <div class="badge">{badge}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a clean KPI metric card."""
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def missing_artifact_message(filename: str, notebook_section: str) -> None:
    """Show a clear, actionable message when a pre-trained artifact is missing."""
    st.error(
        f"Required pre-exported artifact `{filename}` was not found in `Web_App/models/`. "
        f"This application never trains models on startup or fabricates predictions."
    )
    st.info(
        f"**How to fix:** Export the trained model and preprocessors from `Hack.ipynb` "
        f"({notebook_section}), or run the offline export utility once from the `Web_App/` directory:\n\n"
        f"```bash\npython export_models.py\n```"
    )


@st.cache_data(show_spinner=False)
def load_analytics_summary() -> dict[str, Any] | None:
    """Load pre-aggregated verified summary JSON."""
    path = MODELS_DIR / "analytics_summary.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        st.error(f"Failed to read `analytics_summary.json`: {exc}")
        return None


@st.cache_resource(show_spinner=False)
def load_churn_bundle() -> dict[str, Any] | None:
    """Load serialized churn classification models and preprocessors."""
    path = MODELS_DIR / "churn_pipeline.joblib"
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception as exc:
        st.error(f"Failed to load `churn_pipeline.joblib`: {exc}")
        return None


@st.cache_resource(show_spinner=False)
def load_regression_bundle() -> dict[str, Any] | None:
    """Load serialized regression model and preprocessors."""
    path = MODELS_DIR / "regression_pipeline.joblib"
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception as exc:
        st.error(f"Failed to load `regression_pipeline.joblib`: {exc}")
        return None


@st.cache_resource(show_spinner=False)
def load_kmeans_bundle() -> dict[str, Any] | None:
    """Load serialized K-Means clustering model and profiles."""
    path = MODELS_DIR / "kmeans_pipeline.joblib"
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception as exc:
        st.error(f"Failed to load `kmeans_pipeline.joblib`: {exc}")
        return None


@st.cache_data(show_spinner=False)
def load_retention_queue(split_name: str) -> pd.DataFrame | None:
    """Load pre-scored top-8% retention queue CSV ('val' or 'test')."""
    filename = "retention_queue_val.csv" if split_name == "val" else "retention_queue_test.csv"
    path = MODELS_DIR / filename
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.error(f"Failed to load `{filename}`: {exc}")
        return None


def transform_customer_features(
    customer_dict: dict[str, Any],
    bundle: dict[str, Any],
    include_scaler: bool = True,
) -> np.ndarray:
    """Transform single-customer snapshot inputs using exact training-fitted preprocessors."""
    df_row = pd.DataFrame([customer_dict])
    num_cols = bundle["numerical_features"]
    cat_cols = bundle["categorical_features"]

    X_num = bundle["num_imputer"].transform(df_row[num_cols])
    if include_scaler and "scaler" in bundle:
        X_num = bundle["scaler"].transform(X_num)

    X_cat = bundle["encoder"].transform(bundle["cat_imputer"].transform(df_row[cat_cols]))
    return np.hstack([X_num, X_cat])
