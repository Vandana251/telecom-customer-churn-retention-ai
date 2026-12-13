# NovaLink Mobile — Telecom AI Retention Web Application

Interactive Streamlit SaaS dashboard for **Manthan Hackathon 2.0 – UC05: Telecom Customer Plan Fit and Retention**.

## Directory Structure

```text
Web_App/
├── app.py                              # Main Streamlit entry point & Home Dashboard
├── export_models.py                    # One-time offline script to export trained models & summaries
├── utils.py                            # Shared artifact loaders, feature transforms & styling
├── requirements.txt                    # Web app dependencies
├── README.md                           # Run instructions (this file)
├── assets/
│   └── styles.css                      # SaaS dashboard CSS styling
├── models/                             # Pre-exported models, summaries & scored 8% queues
│   ├── analytics_summary.json
│   ├── churn_pipeline.joblib
│   ├── kmeans_pipeline.joblib
│   ├── regression_pipeline.joblib
│   ├── retention_queue_test.csv
│   └── retention_queue_val.csv
└── pages/
    ├── 1_Customer_Churn_Analysis.py
    ├── 2_Customer_Segmentation.py
    ├── 3_Churn_Prediction.py
    ├── 4_Data_Usage_Forecasting.py
    ├── 5_Retention_Prioritization.py
    ├── 6_Model_Performance.py
    └── 7_Final_Deliverables.py
```

## Setup & Installation

```bash
cd Web_App
pip install -r requirements.txt
```

## Running the Web Application

The application loads pre-exported models and summaries from `Web_App/models/` and **never retrains models on startup**.

```bash
cd Web_App
streamlit run app.py
```

### Re-exporting Models (Optional)
If `Web_App/models/` is empty or you want to regenerate artifacts directly from `UC05_Telecom_Plan_Fit_Unclean_600k.jsonl` (without modifying `Hack.ipynb`):

```bash
cd Web_App
python export_models.py
```

## Design & Integrity Guarantees

- **No Automatic Training on Startup:** Models are loaded once from `Web_App/models/` via `@st.cache_resource`.
- **Leak-Free Scoring:** Input forms accept only snapshot-time subscriber features; `customer_id`, `snapshot_month`, `ingest_batch_id`, `churn_next_30d`, and `next_month_data_gb` are excluded.
- **8% Capacity Enforcement:** Retention prioritization strictly limits selection to `<= 8.0%` of eligible subscribers.
- **No Fabricated Metrics:** All displayed metrics match executed code outputs in `Hack.ipynb`, and unexecuted metrics (e.g., ROC-AUC, PR-AUC, median regression baseline) are explicitly marked unavailable.
