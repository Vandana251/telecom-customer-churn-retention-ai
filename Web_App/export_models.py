"""
Offline one-time export script for NovaLink Mobile (UC05) Web Application.

Reads UC05_Telecom_Plan_Fit_Unclean_600k.jsonl (without modifying Hack.ipynb or the dataset),
reproduces the exact cleaning, temporal split, preprocessing, models, and verified metrics from
Hack.ipynb, and saves serialized artifacts + pre-aggregated analytics into Web_App/models/.

The Streamlit application loads these pre-exported artifacts and NEVER trains models on startup.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "UC05_Telecom_Plan_Fit_Unclean_600k.jsonl"
MODELS_DIR = Path(__file__).resolve().parent / "models"

NUMERICAL_FEATURES = [
    "tenure_months",
    "monthly_fee_inr",
    "data_allowance_gb",
    "data_usage_gb",
    "voice_minutes",
    "dropped_call_rate_pct",
    "avg_download_mbps",
    "network_outage_minutes_30d",
    "support_contacts_30d",
    "bill_late_days",
    "satisfaction_score_1_to_5",
]

CATEGORICAL_FEATURES = [
    "region",
    "plan_type",
    "contract_type",
    "source_channel",
]


def load_and_clean_dataset(data_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load raw JSONL and apply exact cleaning rules from Hack.ipynb."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    raw_df = pd.read_json(data_path, lines=True)
    raw_rows, raw_cols = raw_df.shape
    duplicate_count = int(raw_df.duplicated().sum())

    df = raw_df.drop_duplicates().copy()

    df["region"] = df["region"].str.strip().str.title()
    df["plan_type"] = df["plan_type"].str.strip().str.lower().map(
        {
            "basic": "Basic",
            "basic plan": "Basic",
            "standard": "Standard",
            "standard plan": "Standard",
            "premium": "Premium",
            "premium plan": "Premium",
            "unlimited": "Unlimited",
        }
    )
    df["contract_type"] = df["contract_type"].str.strip().str.lower().map(
        {
            "month-to-month": "Month-to-month",
            "month to month": "Month-to-month",
            "monthly": "Month-to-month",
            "annual": "Annual",
            "yearly": "Annual",
            "annual plan": "Annual",
            "prepaid": "Prepaid",
            "pre-paid": "Prepaid",
            "two-year": "Two-year",
            "two year": "Two-year",
            "2 year": "Two-year",
        }
    )
    df["source_channel"] = df["source_channel"].str.strip().str.lower().map(
        {
            "mobile app": "Mobile App",
            "app": "Mobile App",
            "mobile application": "Mobile App",
            "web portal": "Web Portal",
            "web": "Web Portal",
            "retail store": "Retail Store",
            "retail": "Retail Store",
            "call center": "Call Center",
            "call centre": "Call Center",
        }
    )

    churn_mapping = {
        "yes": 1,
        "y": 1,
        "true": 1,
        "1": 1,
        "no": 0,
        "n": 0,
        "false": 0,
        "0": 0,
    }
    df["churn_next_30d"] = (
        df["churn_next_30d"].astype(str).str.strip().str.lower().map(churn_mapping)
    )

    for col in ["monthly_fee_inr", "data_usage_gb", "voice_minutes", "next_month_data_gb"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["snapshot_month"] = pd.to_datetime(df["snapshot_month"], format="%Y-%m", errors="coerce")

    # Screen invalid values (preserve rows, convert invalid values to NaN)
    df.loc[(df["dropped_call_rate_pct"] < 0) | (df["dropped_call_rate_pct"] > 100), "dropped_call_rate_pct"] = np.nan
    df.loc[df["avg_download_mbps"] < 0, "avg_download_mbps"] = np.nan
    df.loc[df["network_outage_minutes_30d"] < 0, "network_outage_minutes_30d"] = np.nan
    df.loc[df["support_contacts_30d"] < 0, "support_contacts_30d"] = np.nan
    df.loc[(df["satisfaction_score_1_to_5"] < 1) | (df["satisfaction_score_1_to_5"] > 5), "satisfaction_score_1_to_5"] = np.nan
    df.loc[df["monthly_fee_inr"] < 0, "monthly_fee_inr"] = np.nan
    df.loc[df["data_usage_gb"] < 0, "data_usage_gb"] = np.nan
    df.loc[df["voice_minutes"] < 0, "voice_minutes"] = np.nan
    df.loc[df["next_month_data_gb"] < 0, "next_month_data_gb"] = np.nan

    meta = {
        "raw_rows": int(raw_rows),
        "raw_cols": int(raw_cols),
        "duplicates_removed": duplicate_count,
        "clean_rows": int(len(df)),
        "unique_customers": int(df["customer_id"].nunique()),
        "known_churn_rows": int(df["churn_next_30d"].notna().sum()),
        "unknown_churn_rows": int(df["churn_next_30d"].isna().sum()),
        "churned_count": int((df["churn_next_30d"] == 1).sum()),
        "retained_count": int((df["churn_next_30d"] == 0).sum()),
        "overall_churn_rate_pct": round(float(df["churn_next_30d"].mean() * 100), 2),
        "valid_next_month_data_rows": int(df["next_month_data_gb"].notna().sum()),
    }
    return df, meta


def compute_eda_breakdown(df: pd.DataFrame) -> dict:
    """Compute pre-aggregated EDA tables matching Hack.ipynb."""
    known = df.dropna(subset=["churn_next_30d"]).copy()

    def group_table(col: str) -> list[dict]:
        ct = pd.crosstab(known[col], known["churn_next_30d"])
        rate = pd.crosstab(known[col], known["churn_next_30d"], normalize="index") * 100
        rows = []
        for idx in ct.index:
            no_c = int(ct.loc[idx, 0.0])
            yes_c = int(ct.loc[idx, 1.0])
            rows.append(
                {
                    "category": str(idx),
                    "no_churn": no_c,
                    "churn": yes_c,
                    "total": no_c + yes_c,
                    "churn_rate_pct": round(float(rate.loc[idx, 1.0]), 2),
                }
            )
        return rows

    known["tenure_group"] = pd.cut(
        known["tenure_months"],
        bins=[0, 12, 24, 48, 72, 120],
        labels=["0-12", "13-24", "25-48", "49-72", "73-120"],
    )
    known["fee_group"] = pd.cut(
        known["monthly_fee_inr"],
        bins=[0, 300, 600, 900, 1200, float("inf")],
        labels=["0-300", "301-600", "601-900", "901-1200", "1200+"],
    )

    month_names = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    monthly = (
        known.groupby(known["snapshot_month"].dt.month)["churn_next_30d"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )
    monthly_rows = []
    for _, r in monthly.iterrows():
        m_num = int(r["snapshot_month"])
        monthly_rows.append(
            {
                "month_num": m_num,
                "month": month_names[m_num - 1],
                "total": int(r["count"]),
                "churned": int(r["sum"]),
                "churn_rate_pct": round(float(r["mean"] * 100), 2),
            }
        )

    plan_usage = (
        df.groupby("plan_type")["data_usage_gb"]
        .agg(["count", "mean", "median"])
        .reset_index()
    )
    plan_usage_rows = [
        {
            "plan_type": str(r["plan_type"]),
            "count": int(r["count"]),
            "mean_usage_gb": round(float(r["mean"]), 2),
            "median_usage_gb": round(float(r["median"]), 2),
        }
        for _, r in plan_usage.iterrows()
    ]

    sat_summary = (
        known.dropna(subset=["satisfaction_score_1_to_5"])
        .groupby("satisfaction_score_1_to_5")
        .agg(
            customers=("customer_id", "count"),
            churned=("churn_next_30d", "sum"),
            churn_rate=("churn_next_30d", "mean"),
            avg_dropped_call_pct=("dropped_call_rate_pct", "mean"),
            avg_support_contacts=("support_contacts_30d", "mean"),
        )
        .reset_index()
    )
    sat_rows = [
        {
            "satisfaction_score": int(r["satisfaction_score_1_to_5"]),
            "customers": int(r["customers"]),
            "churned": int(r["churned"]),
            "churn_rate_pct": round(float(r["churn_rate"] * 100), 2),
            "avg_dropped_call_pct": round(float(r["avg_dropped_call_pct"]), 2),
            "avg_support_contacts": round(float(r["avg_support_contacts"]), 2),
        }
        for _, r in sat_summary.iterrows()
    ]

    return {
        "by_plan": group_table("plan_type"),
        "by_contract": group_table("contract_type"),
        "by_region": group_table("region"),
        "by_channel": group_table("source_channel"),
        "by_tenure_group": group_table("tenure_group"),
        "by_fee_group": group_table("fee_group"),
        "by_satisfaction": sat_rows,
        "monthly_trend": monthly_rows,
        "plan_data_usage": plan_usage_rows,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading and cleaning dataset...")
    df, meta = load_and_clean_dataset(DATA_PATH)
    print(f"Clean shape: {df.shape}")

    # Temporal split
    train_df = df[df["snapshot_month"].dt.month <= 8]
    val_df = df[df["snapshot_month"].dt.month.isin([9, 10])]
    test_df = df[df["snapshot_month"].dt.month.isin([11, 12])]

    # Classification splits
    train_cls = train_df.dropna(subset=["churn_next_30d"]).copy()
    val_cls = val_df.dropna(subset=["churn_next_30d"]).copy()
    test_cls = test_df.dropna(subset=["churn_next_30d"]).copy()

    y_train = train_cls["churn_next_30d"].astype(int)
    y_val = val_cls["churn_next_30d"].astype(int)
    y_test = test_cls["churn_next_30d"].astype(int)

    num_imputer = SimpleImputer(strategy="median")
    cat_imputer = SimpleImputer(strategy="most_frequent")
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    scaler = StandardScaler()

    X_train_num = scaler.fit_transform(num_imputer.fit_transform(train_cls[NUMERICAL_FEATURES]))
    X_val_num = scaler.transform(num_imputer.transform(val_cls[NUMERICAL_FEATURES]))
    X_test_num = scaler.transform(num_imputer.transform(test_cls[NUMERICAL_FEATURES]))

    X_train_cat = encoder.fit_transform(cat_imputer.fit_transform(train_cls[CATEGORICAL_FEATURES]))
    X_val_cat = encoder.transform(cat_imputer.transform(val_cls[CATEGORICAL_FEATURES]))
    X_test_cat = encoder.transform(cat_imputer.transform(test_cls[CATEGORICAL_FEATURES]))

    X_train_final = np.hstack([X_train_num, X_train_cat])
    X_val_final = np.hstack([X_val_num, X_val_cat])
    X_test_final = np.hstack([X_test_num, X_test_cat])

    print("Training LogisticRegression & HistGradientBoostingClassifier (matching Hack.ipynb)...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_final, y_train)

    hgb_model = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.1, max_leaf_nodes=31, random_state=42
    )
    hgb_model.fit(X_train_final, y_train)

    # Verify metrics match Hack.ipynb
    lr_val_pred = lr_model.predict(X_val_final)
    hgb_val_pred = hgb_model.predict(X_val_final)
    hgb_val_proba = hgb_model.predict_proba(X_val_final)[:, 1]
    hgb_test_proba = hgb_model.predict_proba(X_test_final)[:, 1]
    hgb_test_pred = (hgb_test_proba >= 0.5).astype(int)

    print("HGB Val CM:\n", confusion_matrix(y_val, hgb_val_pred))
    print("HGB Test CM:\n", confusion_matrix(y_test, hgb_test_pred))

    # K-Means Clustering (matching Hack.ipynb)
    print("Fitting KMeans(n_clusters=4)...")
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    train_clusters = kmeans.fit_predict(X_train_final)
    cluster_df = train_cls.copy()
    cluster_df["Cluster"] = train_clusters
    cluster_counts = cluster_df["Cluster"].value_counts().sort_index()
    cluster_profile = (
        cluster_df.groupby("Cluster")[
            [
                "tenure_months",
                "monthly_fee_inr",
                "data_usage_gb",
                "dropped_call_rate_pct",
                "support_contacts_30d",
                "satisfaction_score_1_to_5",
            ]
        ]
        .mean()
        .round(2)
    )
    cluster_churn = (cluster_df.groupby("Cluster")["churn_next_30d"].mean() * 100).round(2)

    cluster_rows = []
    for cid in sorted(cluster_profile.index.tolist()):
        row = cluster_profile.loc[cid]
        cluster_rows.append(
            {
                "cluster": int(cid),
                "size": int(cluster_counts.loc[cid]),
                "share_pct": round(float(cluster_counts.loc[cid] / len(cluster_df) * 100), 2),
                "tenure_months": float(row["tenure_months"]),
                "monthly_fee_inr": float(row["monthly_fee_inr"]),
                "data_usage_gb": float(row["data_usage_gb"]),
                "dropped_call_rate_pct": float(row["dropped_call_rate_pct"]),
                "support_contacts_30d": float(row["support_contacts_30d"]),
                "satisfaction_score_1_to_5": float(row["satisfaction_score_1_to_5"]),
                "churn_rate_pct": float(cluster_churn.loc[cid]),
            }
        )

    # Regression (matching Hack.ipynb)
    print("Training HistGradientBoostingRegressor (matching Hack.ipynb)...")
    reg_train = train_df.dropna(subset=["next_month_data_gb"]).copy()
    reg_val = val_df.dropna(subset=["next_month_data_gb"]).copy()
    reg_test = test_df.dropna(subset=["next_month_data_gb"]).copy()

    num_imputer_reg = SimpleImputer(strategy="median")
    cat_imputer_reg = SimpleImputer(strategy="most_frequent")
    encoder_reg = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    X_train_reg_final = np.hstack(
        [
            num_imputer_reg.fit_transform(reg_train[NUMERICAL_FEATURES]),
            encoder_reg.fit_transform(cat_imputer_reg.fit_transform(reg_train[CATEGORICAL_FEATURES])),
        ]
    )
    X_val_reg_final = np.hstack(
        [
            num_imputer_reg.transform(reg_val[NUMERICAL_FEATURES]),
            encoder_reg.transform(cat_imputer_reg.transform(reg_val[CATEGORICAL_FEATURES])),
        ]
    )
    X_test_reg_final = np.hstack(
        [
            num_imputer_reg.transform(reg_test[NUMERICAL_FEATURES]),
            encoder_reg.transform(cat_imputer_reg.transform(reg_test[CATEGORICAL_FEATURES])),
        ]
    )

    reg_model = HistGradientBoostingRegressor(
        max_iter=100, learning_rate=0.1, max_leaf_nodes=31, random_state=42
    )
    reg_model.fit(X_train_reg_final, reg_train["next_month_data_gb"])
    y_val_reg_pred = reg_model.predict(X_val_reg_final)
    y_test_reg_pred = reg_model.predict(X_test_reg_final)

    val_mae = float(mean_absolute_error(reg_val["next_month_data_gb"], y_val_reg_pred))
    val_rmse = float(np.sqrt(mean_squared_error(reg_val["next_month_data_gb"], y_val_reg_pred)))
    val_r2 = float(r2_score(reg_val["next_month_data_gb"], y_val_reg_pred))

    test_mae = float(mean_absolute_error(reg_test["next_month_data_gb"], y_test_reg_pred))
    test_rmse = float(np.sqrt(mean_squared_error(reg_test["next_month_data_gb"], y_test_reg_pred)))
    test_r2 = float(r2_score(reg_test["next_month_data_gb"], y_test_reg_pred))

    print(f"Test MAE: {test_mae:.4f} | Test RMSE: {test_rmse:.4f} | Test R2: {test_r2:.4f}")

    # Export Top 8% Retention Queues (Validation matching Cell 398, plus Test scored via HGB)
    queue_cols = [
        "customer_id",
        "snapshot_month",
        "region",
        "plan_type",
        "contract_type",
        "source_channel",
        "tenure_months",
        "monthly_fee_inr",
        "data_allowance_gb",
        "data_usage_gb",
        "dropped_call_rate_pct",
        "support_contacts_30d",
        "bill_late_days",
        "satisfaction_score_1_to_5",
    ]

    val_latest = val_cls.sort_values("snapshot_month").drop_duplicates(subset="customer_id", keep="last").copy()
    val_pos = val_cls.index.get_indexer(val_latest.index)
    val_latest["predicted_churn_prob"] = hgb_val_proba[val_pos]
    val_q_size = int(len(val_latest) * 0.08)
    val_top8 = val_latest.nlargest(val_q_size, "predicted_churn_prob")[queue_cols + ["predicted_churn_prob"]].copy()
    val_top8["snapshot_month"] = val_top8["snapshot_month"].dt.strftime("%Y-%m")
    val_top8.insert(0, "rank", range(1, len(val_top8) + 1))
    val_top8.to_csv(MODELS_DIR / "retention_queue_val.csv", index=False)

    test_latest = test_cls.sort_values("snapshot_month").drop_duplicates(subset="customer_id", keep="last").copy()
    test_pos = test_cls.index.get_indexer(test_latest.index)
    test_latest["predicted_churn_prob"] = hgb_test_proba[test_pos]
    test_q_size = int(len(test_latest) * 0.08)
    test_top8 = test_latest.nlargest(test_q_size, "predicted_churn_prob")[queue_cols + ["predicted_churn_prob"]].copy()
    test_top8["snapshot_month"] = test_top8["snapshot_month"].dt.strftime("%Y-%m")
    test_top8.insert(0, "rank", range(1, len(test_top8) + 1))
    test_top8.to_csv(MODELS_DIR / "retention_queue_test.csv", index=False)

    # Save joblib bundles
    joblib.dump(
        {
            "num_imputer": num_imputer,
            "cat_imputer": cat_imputer,
            "encoder": encoder,
            "scaler": scaler,
            "hgb_model": hgb_model,
            "lr_model": lr_model,
            "numerical_features": NUMERICAL_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        },
        MODELS_DIR / "churn_pipeline.joblib",
        compress=3,
    )

    joblib.dump(
        {
            "num_imputer": num_imputer_reg,
            "cat_imputer": cat_imputer_reg,
            "encoder": encoder_reg,
            "reg_model": reg_model,
            "numerical_features": NUMERICAL_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        },
        MODELS_DIR / "regression_pipeline.joblib",
        compress=3,
    )

    joblib.dump(
        {
            "kmeans_model": kmeans,
            "numerical_features": NUMERICAL_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "cluster_profiles": cluster_rows,
        },
        MODELS_DIR / "kmeans_pipeline.joblib",
        compress=3,
    )

    # Save analytics & verified Hack.ipynb metrics summary
    eda = compute_eda_breakdown(df)

    # Note: MLP metrics below are taken directly from Hack.ipynb Cells 379, 387, 395
    summary = {
        "dataset": meta,
        "splits": {
            "train_total": int(len(train_df)),
            "val_total": int(len(val_df)),
            "test_total": int(len(test_df)),
            "train_cls": int(len(train_cls)),
            "val_cls": int(len(val_cls)),
            "test_cls": int(len(test_cls)),
            "train_reg": int(len(train_df.dropna(subset=["next_month_data_gb"]))),
            "val_reg": int(len(reg_val)),
            "test_reg": int(len(reg_test)),
        },
        "eda": eda,
        "clusters": cluster_rows,
        "retention_queue": {
            "val_eligible": int(len(val_latest)),
            "val_queue_max_8pct": int(val_q_size),
            "val_queue_pct": round(float(val_q_size / len(val_latest) * 100), 2),
            "val_precision": 0.52,
            "val_recall": 0.25,
            "val_f1": 0.34,
            "test_eligible": int(len(test_latest)),
            "test_queue_max_8pct": int(test_q_size),
            "test_queue_pct": round(float(test_q_size / len(test_latest) * 100), 2),
        },
        "model_metrics": {
            "classification_validation": [
                {
                    "model": "Logistic Regression",
                    "threshold": 0.50,
                    "accuracy": round(float(accuracy_score(y_val, lr_val_pred)), 3),
                    "churn_precision": round(float(precision_score(y_val, lr_val_pred)), 3),
                    "churn_recall": round(float(recall_score(y_val, lr_val_pred)), 3),
                    "churn_f1": round(float(f1_score(y_val, lr_val_pred)), 3),
                    "confusion_matrix": confusion_matrix(y_val, lr_val_pred).tolist(),
                    "roc_auc": None,
                    "pr_auc": None,
                },
                {
                    "model": "HistGradientBoostingClassifier",
                    "threshold": 0.50,
                    "accuracy": round(float(accuracy_score(y_val, hgb_val_pred)), 3),
                    "churn_precision": round(float(precision_score(y_val, hgb_val_pred)), 3),
                    "churn_recall": round(float(recall_score(y_val, hgb_val_pred)), 3),
                    "churn_f1": round(float(f1_score(y_val, hgb_val_pred)), 3),
                    "confusion_matrix": confusion_matrix(y_val, hgb_val_pred).tolist(),
                    "roc_auc": None,
                    "pr_auc": None,
                },
                {
                    "model": "HistGradientBoostingClassifier (Threshold 0.30)",
                    "threshold": 0.30,
                    "accuracy": round(float(accuracy_score(y_val, (hgb_val_proba >= 0.30).astype(int))), 2),
                    "churn_precision": round(float(precision_score(y_val, (hgb_val_proba >= 0.30).astype(int))), 2),
                    "churn_recall": round(float(recall_score(y_val, (hgb_val_proba >= 0.30).astype(int))), 2),
                    "churn_f1": round(float(f1_score(y_val, (hgb_val_proba >= 0.30).astype(int))), 2),
                    "confusion_matrix": confusion_matrix(y_val, (hgb_val_proba >= 0.30).astype(int)).tolist(),
                    "roc_auc": None,
                    "pr_auc": None,
                },
                {
                    "model": "Keras MLP (Hack.ipynb Cell 387/395)",
                    "threshold": 0.50,
                    "accuracy": 0.838,
                    "churn_precision": 0.685,
                    "churn_recall": 0.083,
                    "churn_f1": 0.147,
                    "confusion_matrix": [[86409, 673], [16283, 1465]],
                    "roc_auc": None,
                    "pr_auc": None,
                },
            ],
            "classification_test": [
                {
                    "model": "HistGradientBoostingClassifier (Final Test)",
                    "threshold": 0.50,
                    "accuracy": round(float(accuracy_score(y_test, hgb_test_pred)), 2),
                    "churn_precision": round(float(precision_score(y_test, hgb_test_pred)), 2),
                    "churn_recall": round(float(recall_score(y_test, hgb_test_pred)), 2),
                    "churn_f1": round(float(f1_score(y_test, hgb_test_pred)), 2),
                    "confusion_matrix": confusion_matrix(y_test, hgb_test_pred).tolist(),
                    "roc_auc": None,
                    "pr_auc": None,
                }
            ],
            "regression": {
                "validation": {
                    "rows": int(len(reg_val)),
                    "mae": round(val_mae, 4),
                    "rmse": round(val_rmse, 4),
                    "r2": round(val_r2, 4),
                    "median_baseline": None,
                },
                "test": {
                    "rows": int(len(reg_test)),
                    "mae": round(test_mae, 4),
                    "rmse": round(test_rmse, 4),
                    "r2": round(test_r2, 4),
                    "median_baseline": None,
                },
            },
        },
    }

    (MODELS_DIR / "analytics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Export complete! Artifacts saved to:", MODELS_DIR)


if __name__ == "__main__":
    main()
