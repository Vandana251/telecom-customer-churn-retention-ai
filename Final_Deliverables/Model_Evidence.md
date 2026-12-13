# Model Evidence – UC05: Telecom Customer Plan Fit and Retention

**Project:** Manthan Hackathon 2.0 – UC05 (NovaLink Mobile)  
**Source of Truth:** Executed code outputs in [Hack.ipynb](file:///c:/Users/vanda/Downloads/Hack.2.0/Hack.ipynb)  

> **Audit Policy:** Every number below is taken directly from executed code cell outputs in `Hack.ipynb`. Where a metric or comparison required by the hackathon guidelines was not executed in the notebook, it is explicitly marked **Not available – requires notebook execution**.

---

## 1. Dataset Shape and Preprocessing Evidence

### 1.1 Raw vs. Cleaned Dataset Accounting
- **Raw dataset (`UC05_Telecom_Plan_Fit_Unclean_600k.jsonl`):** `600,000` rows × `20` columns (Cells `5`, `7`, `13`).
- **Exact duplicate records removed:** `7,200` (Cells `22`, `33`–`37`).
- **Deduplicated clean dataset:** `592,800` rows × `20` columns; `592,800` unique `customer_id` values; `0` remaining exact duplicates (Cells `23`, `35`, `37`, `186`, `189`).
- **Categorical standardization (post-deduplication counts):**
  - `region` (`5` categories): `South` (`148,475`), `North` (`142,949`), `West` (`112,604`), `Central` (`94,509`), `East` (`94,263`) (Cell `89`).
  - `plan_type` (`4` categories): `Standard` (`200,706`), `Basic` (`165,950`), `Premium` (`148,691`), `Unlimited` (`77,453`) (Cell `52`).
  - `contract_type` (`4` categories): `Month-to-month` (`230,785`), `Annual` (`178,482`), `Prepaid` (`136,183`), `Two-year` (`47,350`) (Cell `60`).
  - `source_channel` (`4` categories): `Mobile App` (`248,657`), `Web Portal` (`141,954`), `Retail Store` (`113,013`), `Call Center` (`89,176`) (Cell `84`).
- **Target & Type Conversions:**
  - `churn_next_30d`: `0.0` = `484,015`, `1.0` = `98,561`, `NaN` = `10,224` (`582,576` valid known labels; `16.92%` overall churn) (Cells `96`–`97`, `187`, `194`–`195`).
  - `next_month_data_gb`: `581,330` valid non-null values (`11,470` `NaN` after negative screening) (Cells `183`, `187`).
  - `snapshot_month`: converted to `datetime64[ns]` with `0` nulls (Cells `105`–`107`).
- **Invalid-value replacements (`NaN` without row deletion, Cells `111`–`188`):**
  - `dropped_call_rate_pct` `< 0` or `> 100`: `1,085` replaced (`4,713` total `NaN`).
  - `avg_download_mbps < 0`: `463` replaced (`5,775` total `NaN`; max `2500.0` retained).
  - `network_outage_minutes_30d < 0`: `462` replaced (`4,534` total `NaN`; max `1500.0`).
  - `support_contacts_30d < 0`: `609` replaced (`4,165` total `NaN`; max `9.0`).
  - `satisfaction_score_1_to_5` `< 1` or `> 5`: `2,367` replaced (`67,176` total `NaN`; valid range `1.0–5.0`).
  - `monthly_fee_inr < 0`: `439` replaced (`2,769` total `NaN`; valid range `100.0–1410.0`).
  - `data_usage_gb < 0`: `411` replaced (`8,409` total `NaN`; valid range `0.26–220.0`).
  - `voice_minutes < 0`: `400` replaced (`5,725` total `NaN`; valid range `0.0–1645.6`).
  - `next_month_data_gb < 0`: `278` replaced (`11,470` total `NaN`; valid range `0.0–349.23`).
  - `bill_late_days` (`0.0–120.0`, `2,989` `NaN`) and `tenure_months` (`1–120`, `0` `NaN`): `0` negative values.

### 1.2 Temporal Split & Feature Matrix Evidence
- **Raw temporal split (Cells `261`–`264`):**
  - Train (`snapshot_month <= Aug`): `(379105, 22)`
  - Validation (`Sep–Oct`): `(106721, 22)`
  - Test (`Nov–Dec`): `(106974, 22)`
- **Classification feature matrices (Cells `267`–`313`):**
  - Dropped columns (`7`): `customer_id`, `snapshot_month`, `churn_next_30d`, `next_month_data_gb`, `ingest_batch_id`, `tenure_group`, `fee_group`.
  - Raw input features (`15`): `11` numerical + `4` categorical (`region`, `plan_type`, `contract_type`, `source_channel`).
  - Preprocessed shapes (`SimpleImputer` + `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`, fit on train only):
    - `X_train_final`: `(372602, 28)`
    - `X_val_final`: `(104830, 28)`
    - `X_test_final`: `(105144, 28)`
- **Regression feature matrices (Cells `411`–`446`):**
  - Preprocessed shapes (`SimpleImputer` + `OneHotEncoder`, fit on train only):
    - `X_train_reg_final`: `(371727, 28)`
    - `X_val_reg_final`: `(104706, 28)`
    - `X_test_reg_final`: `(104897, 28)`

---

## 2. Exploratory & Statistical Evidence Tables

### 2.1 Observed Churn Rates by Key Segments (Cells `194`–`237`)
- **Contract Type (`pd.crosstab` + Chi-Square, Cells `200`–`201`, `248`–`250`):**
  - `Month-to-month`: `46,747 / 226,857` (`20.61%`)
  - `Prepaid`: `23,301 / 133,871` (`17.41%`)
  - `Annual`: `22,897 / 175,380` (`13.06%`)
  - `Two-year`: `5,616 / 46,468` (`12.09%`)
  - **Chi-Square Test:** `chi2 = 4851.5883`, `dof = 3`, `p-value = 0.0`
- **Plan Type (Cells `205`–`206`):**
  - `Premium`: `24,889 / 146,183` (`17.03%`)
  - `Unlimited`: `12,889 / 76,114` (`16.93%`)
  - `Standard`: `33,343 / 197,239` (`16.90%`)
  - `Basic`: `27,440 / 163,040` (`16.83%`)
- **Region (Cells `210`–`211`):**
  - `East`: `18.10%`, `South`: `17.53%`, `Central`: `16.86%`, `North`: `16.35%`, `West`: `15.89%`
- **Monthly Churn Trend (Cell `237`):**
  - Jan `16.78%`, Feb `16.85%`, Mar `17.14%`, Apr `16.92%`, May `16.64%`, Jun `17.08%`, Jul `16.64%`, Aug `16.81%`, Sep `16.83%`, Oct `17.03%`, Nov `17.05%`, Dec `17.19%`
- **One-Way ANOVA (`monthly_fee_inr` vs. `churn_next_30d`, Cell `254`):**
  - `F-Statistic = 76.7963`, `p-value = 1.9003e-18`
- **Churn vs. Non-Churn Feature Means (Cell `257`):**
  - `dropped_call_rate_pct`: Churn `4.27%` vs. No Churn `2.90%`
  - `support_contacts_30d`: Churn `1.59` vs. No Churn `0.98`
  - `bill_late_days`: Churn `6.30` vs. No Churn `3.13`
  - `satisfaction_score_1_to_5`: Churn `3.33` vs. No Churn `3.99`
  - `network_outage_minutes_30d`: Churn `7.85` vs. No Churn `6.82`
- **Missing UC05 Statistical/EDA Checks:**
  - `95% Confidence Interval` for overall churn rate: **Not available – requires notebook execution**
  - `Two-proportion z-test`: **Not available – requires notebook execution**
  - `SQLite aggregation check`: **Not available – requires notebook execution**
  - `Data usage by plan_type` table/chart: **Not available – requires notebook execution**
  - `Network experience vs. satisfaction` chart: **Not available – requires notebook execution** *(Correlation matrix in Cell `241` shows `dropped_call_rate_pct` vs. `satisfaction_score_1_to_5` = `-0.3941`, `support_contacts_30d` = `-0.4040`, `network_outage_minutes_30d` = `-0.0410`, `avg_download_mbps` = `0.0010`.)*

---

## 3. Classification Model Comparison (Validation Set: `Sep–Oct 2025`, `n = 104,830`)

Support: `No Churn = 87,082`, `Churn = 17,748`.

### 3.1 Summary Comparison Table (Cells `325`, `337`, `345`, `387`, `395`)

| Model | Threshold | Accuracy | Churn Precision | Churn Recall | Churn F1-Score | No-Churn Precision | No-Churn Recall | No-Churn F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (`max_iter=1000`) | 0.50 | 0.839 | 0.612 | 0.134 | 0.220 | 0.85 | 0.98 | 0.91 | Not available – requires notebook execution | Not available – requires notebook execution |
| **HistGradientBoostingClassifier** | 0.50 | **0.840** | 0.621 | **0.140** | **0.229** | 0.85 | 0.98 | 0.91 | Not available – requires notebook execution | Not available – requires notebook execution |
| **HistGradientBoostingClassifier** | 0.30 | 0.82 | 0.45 | 0.37 | 0.41 | 0.88 | 0.91 | 0.89 | Not available – requires notebook execution | Not available – requires notebook execution |
| **Keras MLP** (`64-32-1`, 10 epochs) | 0.50 | 0.838 | **0.685** | 0.083 | 0.147 | 0.84 | 0.99 | 0.91 | Not available – requires notebook execution | Not available – requires notebook execution |

*MLP Training Log Evidence (Cell `379`):* `3,969` trainable parameters; Epoch 1 `acc=0.8355, loss=0.4107, val_acc=0.8388, val_loss=0.3972` → Epoch 10 `acc=0.8397, loss=0.3968, val_acc=0.8383, val_loss=0.3975`.

### 3.2 Confusion Matrices (Actual Executed Counts)

- **Logistic Regression – Validation (`n = 104,830`, Cells `329`–`330`):**
  - True Negative (`No Churn` predicted `No Churn`): `85,570`
  - False Positive (`No Churn` predicted `Churn`): `1,512`
  - False Negative (`Churn` predicted `No Churn`): `15,365`
  - True Positive (`Churn` predicted `Churn`): `2,383`
- **HistGradientBoostingClassifier – Validation (`n = 104,830`, Cell `340`):**
  - `[[85561, 1521], [15261, 2487]]` (`TN=85,561`, `FP=1,521`, `FN=15,261`, `TP=2,487`)
- **Keras MLP – Validation (`n = 104,830`, Cell `387`):**
  - `[[86409, 673], [16283, 1465]]` (`TN=86,409`, `FP=673`, `FN=16,283`, `TP=1,465`)
  - *(Audit note: Cell `391` markdown in `Hack.ipynb` contained stale counts from an earlier unseeded run; the code output above from Cell `387` is the verified ground truth.)*

---

## 4. Performance at the 8% Review Capacity

- **Validation Set (`val_latest`, `104,830` eligible records, Cell `398`):**
  - **Selected Model:** `HistGradientBoostingClassifier`
  - **Queue Size (`int(len * 0.08)`):** `8,386` (`8.0%`)
  - **Classification Report at 8% Queue Cutoff:**
    - `No Churn`: Precision `0.86`, Recall `0.95`, F1-Score `0.91` (`support = 87,082`)
    - `Churn`: **Precision `0.52`**, **Recall `0.25`**, **F1-Score `0.34`** (`support = 17,748`)
    - Overall Accuracy: `0.83` (`macro avg F1 = 0.62`, `weighted avg F1 = 0.81`)
  - *(Note: An earlier duplicate cell `352` used `np.ceil`, giving `8,387` rows = `8.00057%`, with identical rounded report metrics.)*
- **Logistic Regression & MLP @ 8% Capacity (Validation):** **Not available – requires notebook execution**
- **Final Test Set (`Nov–Dec`) @ 8% Capacity & Classroom Cost Simulation:** **Not available – requires notebook execution**

---

## 5. Final Test-Set Classification Evaluation (`Nov–Dec 2025`, `n = 105,144`)

Support: `No Churn = 87,142`, `Churn = 18,002`.

- **HistGradientBoostingClassifier (Threshold `0.50`, Cell `401`):**
  - **Accuracy:** `0.84`
  - **No Churn:** Precision `0.85`, Recall `0.98`, F1-Score `0.91`
  - **Churn:** Precision `0.61`, Recall `0.13`, F1-Score `0.22`
  - **Macro Avg F1:** `0.56` | **Weighted Avg F1:** `0.79`
  - **Confusion Matrix:** `[[85594, 1548], [15585, 2417]]` (`TN=85,594`, `FP=1,548`, `FN=15,585`, `TP=2,417`)
  - **Test ROC-AUC / PR-AUC:** **Not available – requires notebook execution**
- **Logistic Regression & MLP Final Test Evaluation:** **Not available – requires notebook execution**
- **Failure Review / Error Analysis by Plan, Region, Contract & Satisfaction Band:** **Not available – requires notebook execution**

---

## 6. K-Means Customer Segmentation Evidence (Cells `359`–`370`)

Model: `KMeans(n_clusters=4, random_state=42, n_init=10)` fit on `X_train_final` (`372,602` rows × `28` standardized/encoded features; `churn_next_30d` excluded from clustering inputs and evaluated post-hoc).

| Cluster | Record Count | Share of Train | Avg Tenure (mo) | Avg Monthly Fee (INR) | Avg Data Usage (GB) | Avg Dropped Call Rate (%) | Avg Support Contacts (30d) | Avg Satisfaction (1–5) | Churn Rate (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 75,095 | 20.15% | 60.28 | 400.15 | 11.49 | 5.26 | 2.07 | 3.00 | **33.29%** |
| **1** | 87,790 | 23.56% | 60.68 | 836.73 | 37.60 | 2.86 | 0.97 | 3.98 | 14.87% |
| **2** | 49,106 | 13.18% | 60.37 | 1204.11 | 90.19 | 3.13 | 1.10 | 3.88 | 16.70% |
| **3** | 160,611 | 43.11% | 60.42 | 356.81 | 9.34 | 2.28 | 0.69 | 4.26 | **10.31%** |

---

## 7. Next-Month Data Usage Regression Evidence (Cells `450`–`476`)

Model: `HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=31, random_state=42)` predicting `next_month_data_gb`.

| Split | Row Count | MAE (GB) | RMSE (GB) | R² Score | Median Baseline MAE / RMSE |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Validation (`Sep–Oct`)** | 104,706 | 4.2909 | 8.0427 | 0.9517 | Not available – requires notebook execution |
| **Final Test (`Nov–Dec`)** | 104,897 | 4.2966 | 8.0134 | 0.9529 | Not available – requires notebook execution |

---

## 8. Inventory of Verified Plots in `Hack.ipynb`

All `20` matplotlib/seaborn figures rendered inside `Hack.ipynb`:

| Cell Index | Plot Description | Figure Size |
| :---: | :--- | :---: |
| `195` | Customer Churn Distribution (Donut Chart) | `800x700` |
| `198` | Churn Rate by Contract Type (Stacked Percentage Bar Chart) | `900x600` |
| `202` | Churn Rate by Contract Type (Bar Chart — duplicate of 198) | `900x500` |
| `207` | Churn Rate by Plan Type (Bar Chart) | `900x500` |
| `212` | Churn Rate by Region (Bar Chart) | `900x500` |
| `217` | Churn Rate by Source Channel (Bar Chart) | `900x500` |
| `223` | Churn Rate by Customer Tenure Group (Bar Chart) | `900x500` |
| `229` | Churn Rate by Monthly Fee Group (Bar Chart) | `900x500` |
| `233` | Churn Rate by Satisfaction Score (Bar Chart) | `900x500` |
| `238` | Monthly Churn Rate Trend (Line Plot, Jan–Dec 2025) | `1100x500` |
| `242` | Correlation Heatmap of Numerical Features | `1200x800` |
| `329` | Logistic Regression – Validation Confusion Matrix | `600x500` |
| `340` | HistGradientBoosting – Validation Confusion Matrix | `600x500` |
| `383` | MLP Model – Training vs. Validation Accuracy (10 Epochs) | `1200x600` |
| `384` | MLP Model – Training vs. Validation Loss (10 Epochs) | `1200x600` |
| `389` | MLP Model – Validation Confusion Matrix | `700x500` |
| `390` | Churn Distribution by Contract Type (Countplot — misplaced in MLP section) | `640x480` |
| `405` | HistGradientBoosting – Final Test Confusion Matrix | `700x500` |
| `466` | Validation – Actual vs. Predicted Next-Month Data Usage (Scatter) | `800x600` |
| `476` | Final Test – Actual vs. Predicted Next-Month Data Usage (Scatter) | `800x600` |
