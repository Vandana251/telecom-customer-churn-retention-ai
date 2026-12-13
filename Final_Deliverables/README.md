# Telecom Customer Plan Fit and Retention (UC05 – NovaLink Mobile)

**Manthan Hackathon 2.0 – Problem Statement UC05**

An evidence-led data analytics, machine learning, clustering, and deep learning prototype built to help NovaLink Mobile identify subscribers at risk of churning within 30 days, segment customer usage and service profiles, forecast next-month mobile data usage, and prioritize customers within an 8% retention review capacity.

> **Important Scope Note:** All metrics and counts in this repository reflect the verified code outputs recorded in `Hack.ipynb`. Items required by the UC05 specification that were not yet executed in `Hack.ipynb` are explicitly marked as **Not available – requires notebook execution**.

---

## 1. Problem Statement

NovaLink Mobile serves subscribers across five regions (`South`, `North`, `West`, `Central`, `East`) and receives monthly operational snapshots containing billing, plan, usage, network quality, and support records. Customer teams need a trustworthy, leak-free decision-support workflow to:

1. Clean and validate a deliberately unclean 600,000-record JSONL dataset.
2. Quantify churn drivers and answer key business questions using reproducible EDA and statistical tests.
3. Predict next-30-day churn (`churn_next_30d`) and rank high-risk subscribers under a strict **8% review capacity limit**.
4. Forecast next-month mobile data usage (`next_month_data_gb`) to support plan-fit analysis.

This prototype is a **review-prioritization aid only**. It does not send offers or provide causal proof that outreach reduces churn.

---

## 2. Business Objectives

1. Identify subscribers likely to churn within the next 30 days (`churn_next_30d`).
2. Estimate next-month mobile data consumption (`next_month_data_gb`).
3. Analyze customer churn behavior across contract types, plans, regions, tenure, fees, and satisfaction scores.
4. Segment customers using K-Means clustering to uncover distinct usage and service-friction profiles.
5. Prioritize at most 8% of eligible customers for retention review without exceeding team capacity.

---

## 3. Dataset Description

- **Source file:** `UC05_Telecom_Plan_Fit_Unclean_600k.jsonl`
- **Raw shape:** `600,000` rows × `20` columns (January–December 2025 monthly snapshots)
- **Deduplicated shape:** `592,800` unique rows × `20` columns (`7,200` exact duplicate rows removed; `592,800` unique `customer_id` values)
- **Targets:**
  - `churn_next_30d` (binary classification): `582,576` valid known labels (`484,015` No Churn / `0`, `98,561` Churn / `1`), plus `10,224` unknown/invalid labels converted to `NaN` and excluded from churn rates and supervised modeling.
  - `next_month_data_gb` (regression): `581,330` valid non-negative values (`11,470` missing/invalid values excluded from regression modeling).
- **Features excluded from modeling:** `customer_id`, `snapshot_month`, `ingest_batch_id`, `churn_next_30d`, `next_month_data_gb`, and EDA-binned helper columns (`tenure_group`, `fee_group`). Remaining `15` raw features (`11` numerical, `4` categorical) expand to `28` encoded features after one-hot encoding.

---

## 4. Data Cleaning and Preprocessing

Performed in `Hack.ipynb`:

1. **Exact Duplicate Removal:** Removed `7,200` exact duplicate records (`600,000` → `592,800` rows).
2. **Categorical Standardization:**
   - `region`: standardized to `5` title-cased regions (`South`, `North`, `West`, `Central`, `East`).
   - `plan_type`: standardized from `13` raw variants to `4` categories (`Standard`, `Basic`, `Premium`, `Unlimited`).
   - `contract_type`: standardized from `16` raw variants to `4` categories (`Month-to-month`, `Annual`, `Prepaid`, `Two-year`).
   - `source_channel`: standardized from `13` raw variants to `4` categories (`Mobile App`, `Web Portal`, `Retail Store`, `Call Center`).
3. **Target & Type Conversion:**
   - `churn_next_30d` mapped to `0` / `1`; `10,224` unknown values set to `NaN`.
   - `monthly_fee_inr`, `data_usage_gb`, `voice_minutes`, and `next_month_data_gb` converted from `object` to `float64`.
   - `snapshot_month` parsed to `datetime64[ns]` (`0` missing).
4. **Invalid-Value Screening (Record-Preserving):** Out-of-range values replaced with `NaN` rather than dropping rows:
   - `dropped_call_rate_pct` outside `[0, 100]`: `1,085`
   - `avg_download_mbps < 0`: `463` (note: upper values up to `2500` Mbps retained)
   - `network_outage_minutes_30d < 0`: `462`
   - `support_contacts_30d < 0`: `609`
   - `satisfaction_score_1_to_5` outside `[1, 5]`: `2,367`
   - `monthly_fee_inr < 0`: `439`
   - `data_usage_gb < 0`: `411`
   - `voice_minutes < 0`: `400`
   - `next_month_data_gb < 0`: `278`
   - `bill_late_days` (`0–120`) and `tenure_months` (`1–120`) had `0` negative values.
5. **Leak-Free ML Preprocessing:** Imputation (`median` for numerical, `most_frequent` for categorical), `OneHotEncoder(handle_unknown="ignore")`, and `StandardScaler` (for classification/clustering) were fit strictly on the Jan–Aug training set and applied via `.transform()` to validation and test sets.

---

## 5. Exploratory Data Analysis & Statistical Checks

Key verified findings from `Hack.ipynb`:

- **Overall Churn Rate:** `16.92%` (`98,561` churned out of `582,576` records with known labels).
- **By Contract Type:** `Month-to-month` has the highest churn (`20.61%`), followed by `Prepaid` (`17.41%`), `Annual` (`13.06%`), and `Two-year` (`12.09%`). Chi-Square test confirms statistical association (`chi2 = 4851.59`, `dof = 3`, `p = 0.0`).
- **By Plan Type:** `Premium` (`17.03%`), `Unlimited` (`16.93%`), `Standard` (`16.90%`), and `Basic` (`16.83%`) show minimal difference across plans.
- **By Region & Fee:** `East` has the highest regional churn (`18.10%`) vs. `West` (`15.89%`). Subscribers paying `1200+` INR have `19.47%` churn vs. `16.26%` in `601–900` INR; one-way ANOVA confirms fee differences between churn and non-churn (`F = 76.80`, `p = 1.90e-18`).
- **By Satisfaction Score:** Churn drops sharply from `77.84%` (score `1`) to `5.84%` (score `5`).
- **Monthly Trend:** Stable across 2025 (`16.64%` in May/July to `17.19%` in December).
- **Correlations:** `data_usage_gb` and `next_month_data_gb` (`r = 0.98`); `monthly_fee_inr` and `data_allowance_gb` (`r = 0.95`); `satisfaction_score_1_to_5` correlates negatively with `support_contacts_30d` (`r = -0.40`), `dropped_call_rate_pct` (`r = -0.39`), and `churn_next_30d` (`r = -0.29`).
- **Plan-wise data usage table/chart & dedicated network-vs-satisfaction chart:** *Not available – requires notebook execution.*

---

## 6. Churn Prediction Models & MLP Implementation

Using a strict temporal split (`Jan–Aug 2025` Train = `372,602`; `Sep–Oct 2025` Validation = `104,830`; `Nov–Dec 2025` Test = `105,144`):

| Model | Split | Accuracy | Churn Precision | Churn Recall | Churn F1-Score | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (`max_iter=1000`) | Validation | 0.839 | 0.612 | 0.134 | 0.220 | Not available – requires notebook execution | Not available – requires notebook execution |
| HistGradientBoostingClassifier | Validation | 0.840 | 0.621 | 0.140 | 0.229 | Not available – requires notebook execution | Not available – requires notebook execution |
| HistGradientBoostingClassifier (`thresh=0.30`) | Validation | 0.82 | 0.45 | 0.37 | 0.41 | Not available – requires notebook execution | Not available – requires notebook execution |
| Keras MLP (`64 -> Dropout(0.3) -> 32 -> Dropout(0.2) -> 1`) | Validation | 0.838 | 0.685 | 0.083 | 0.147 | Not available – requires notebook execution | Not available – requires notebook execution |
| HistGradientBoostingClassifier (Final Test) | Test | 0.84 | 0.61 | 0.13 | 0.22 | Not available – requires notebook execution | Not available – requires notebook execution |

*Note: MLP architecture contains `3,969` trainable parameters, compiled with `adam` and `binary_crossentropy`, trained for `10` epochs (`batch_size=256`). Final test evaluation for Logistic Regression and MLP is Not available – requires notebook execution.*

---

## 7. Retention Prioritization (8% Review Capacity)

- **Validation Set (`val_latest`, `104,830` eligible records):** Ranking by `HistGradientBoostingClassifier` predicted churn probability and selecting the top `8.0%` (`8,386` records via `int(len * 0.08)`):
  - **Churn Precision:** `0.52`
  - **Churn Recall:** `0.25`
  - **Churn F1-Score:** `0.34`
  - **Overall Accuracy:** `0.83`
- **Final Test Set (`test_cls`) 8% Queue & Classroom Cost Simulation:** *Not available – requires notebook execution.*

---

## 8. K-Means Customer Segmentation

K-Means (`n_clusters=4`, `random_state=42`, `n_init=10`) trained on `X_train_final` (`372,602` rows × `28` preprocessed features):

| Cluster | Records | Avg Tenure (mo) | Avg Fee (INR) | Avg Data Usage (GB) | Dropped Call Rate (%) | Support Contacts | Avg Satisfaction | Observed Churn Rate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 75,095 | 60.28 | 400.15 | 11.49 | 5.26 | 2.07 | 3.00 | **33.29%** |
| **1** | 87,790 | 60.68 | 836.73 | 37.60 | 2.86 | 0.97 | 3.98 | 14.87% |
| **2** | 49,106 | 60.37 | 1,204.11 | 90.19 | 3.13 | 1.10 | 3.88 | 16.70% |
| **3** | 160,611 | 60.42 | 356.81 | 9.34 | 2.28 | 0.69 | 4.26 | **10.31%** |

---

## 9. Next-Month Data Usage Prediction (Regression)

`HistGradientBoostingRegressor` (`max_iter=100`, `learning_rate=0.1`, `max_leaf_nodes=31`, `random_state=42`) trained on `371,727` rows, validated on `104,706` rows, and tested on `104,897` rows:

| Split | MAE (GB) | RMSE (GB) | R² Score | Median Baseline Comparison |
| :--- | :---: | :---: | :---: | :---: |
| Validation (`Sep–Oct`) | 4.2909 | 8.0427 | 0.9517 | Not available – requires notebook execution |
| Final Test (`Nov–Dec`) | 4.2966 | 8.0134 | 0.9529 | Not available – requires notebook execution |

---

## 10. Project Folder Structure

```text
Hack.2.0/
├── 21734681-UC05_Telecom_Plan_Fit_Use_Case.pdf
├── 21734705-UC05_Telecom_Plan_Fit_Step_by_Step_Guide.pdf
├── Hack.html
├── Hack.ipynb
├── UC05_Telecom_Plan_Fit_Unclean_600k.jsonl
└── Final_Deliverables/
    ├── requirements.txt
    ├── README.md
    ├── Sponsor_Summary.md
    ├── Decision_Note.md
    └── Model_Evidence.md
```

---

## 11. Installation & Execution Instructions

### Installation
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r Final_Deliverables/requirements.txt
```

### Running the Notebook
1. Ensure `UC05_Telecom_Plan_Fit_Unclean_600k.jsonl` is in the same working directory as `Hack.ipynb`.
2. Launch Jupyter Notebook:
   ```bash
   jupyter notebook Hack.ipynb
   ```
3. Run **Kernel → Restart & Run All** to execute all cells sequentially from data loading through final test evaluation. *(Allow sufficient RAM/CPU time for the 600k JSONL load and TensorFlow MLP training.)*

---

## 12. Technologies Used

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Statistics:** SciPy (`chi2_contingency`, `f_oneway`)
- **Machine Learning & Clustering:** Scikit-learn (`SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `LogisticRegression`, `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`, `KMeans`)
- **Deep Learning:** TensorFlow / Keras (`Sequential`, `Dense`, `Dropout`)
- **Environment:** Jupyter Notebook

---

## 13. Limitations and Future Improvements

- **Low Default-Threshold Churn Recall:** Without class weighting or threshold tuning, `0.50`-threshold churn recall is `0.13` (test) / `0.14` (val). Top-K probability ranking (`8%` capacity) raises validation recall to `0.25` (`0.52` precision).
- **Missing UC05 Submission Verification Checks in Current Notebook:** ROC-AUC, PR-AUC, test-set 8% queue evaluation, classroom cost simulation, median regression baseline, SQLite query practice, 95% confidence interval, two-proportion z-test, plan-wise data usage chart, network-vs-satisfaction chart, and error analysis by subgroup are not yet executed in `Hack.ipynb`.
- **Reproducibility & Stale Text:** TensorFlow random seeds are not set in `Hack.ipynb`, and some MLP markdown cells reflect an earlier run's numbers rather than the final executed cell outputs.
- **No Causal Experiment:** Historical snapshots cannot prove that outreach or plan changes will reduce churn; a randomized pilot/A-B test is required before claiming retention savings.
