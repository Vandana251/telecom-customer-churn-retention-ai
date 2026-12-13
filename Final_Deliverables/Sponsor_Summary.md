# Sponsor Summary – NovaLink Mobile Customer Plan Fit & Retention (UC05)

**Prepared for:** NovaLink Mobile Leadership & Hackathon Sponsors  
**Project:** Manthan Hackathon 2.0 – UC05: Telecom Customer Plan Fit and Retention  

---

## 1. Business Problem

NovaLink Mobile serves subscribers across five regions (`South`, `North`, `West`, `Central`, `East`) using monthly service, billing, network, and support snapshots. Customer teams face two operational challenges:

1. **Disagreement on Churn Drivers & Priorities:** Raw monthly data feeds contain duplicate deliveries, inconsistent category labels, and missing or invalid entries, making churn reporting unreliable.
2. **Limited Retention Bandwidth:** Customer support teams can review at most **8% of eligible subscribers** each cycle. Without reliable risk ranking, outreach effort is poorly targeted.

---

## 2. Proposed AI/ML Solution

We built an end-to-end, leak-free analytics and modeling workflow in [Hack.ipynb](file:///c:/Users/vanda/Downloads/Hack.2.0/Hack.ipynb) starting from `600,000` raw 2025 JSONL records (`592,800` unique subscribers after deduplication):

- **Data Quality & Standardization:** Removed `7,200` exact duplicate records, standardized plan, contract, region, and channel names, excluded `10,224` unknown churn labels from supervised scoring, and masked negative/out-of-range measurements without discarding valid customer rows.
- **Temporal Validation Design:** Trained models on **January–August 2025**, selected models on **September–October 2025**, and evaluated final out-of-time performance on **November–December 2025**.
- **Predictive & Segmentation Suite:** Compared Logistic Regression, `HistGradientBoostingClassifier`, and a Keras Multilayer Perceptron (MLP) for 30-day churn prediction; segmented subscribers into four behavioral profiles via K-Means; and forecasted next-month mobile data usage (`next_month_data_gb`) using `HistGradientBoostingRegressor`.

---

## 3. Important Customer Churn Findings

Across `582,576` subscribers with verified churn outcomes, the overall observed 30-day churn rate is **16.92%** (`98,561` churned). Key verified patterns:

1. **Contract Type Shows the Largest Churn Gap:** **Month-to-month** contracts experience the highest churn (**20.61%**), followed by **Prepaid** (**17.41%**), **Annual** (**13.06%**), and **Two-year** (**12.09%**). A Chi-Square test confirms a strong statistical association (`p = 0.0`).
2. **Plan Type Shows Minimal Churn Spread:** Churn rates are nearly flat across mobile plans—**Premium** (`17.03%`), **Unlimited** (`16.93%`), **Standard** (`16.90%`), and **Basic** (`16.83%`).
3. **Satisfaction, Network Drops & Support Friction Strongly Distinguish Churned Customers:**
   - Churn rises from **5.84%** among customers with a satisfaction score of `5` to **77.84%** among those scoring `1`.
   - Compared to retained customers, churned subscribers averaged higher **dropped call rates** (`4.27%` vs. `2.90%`), more **support contacts** (`1.59` vs. `0.98`), more **late billing days** (`6.30` vs. `3.13`), and lower **satisfaction** (`3.33` vs. `3.99`).
   - Correlation analysis also shows `dropped_call_rate_pct` (`r = -0.39`) and `support_contacts_30d` (`r = -0.40`) negatively correlate with satisfaction score.
4. **Regional & Fee Differences:** Churn is highest in the **East** (`18.10%`) and **South** (`17.53%`) regions compared to **West** (`15.89%`), and among customers paying **1,200+ INR** (`19.47%`).

*Note: A plan-wise data usage breakdown table/chart and a dedicated network-experience-vs.-satisfaction chart are Not available – requires notebook execution.*

---

## 4. Customer Segmentation Insights (K-Means)

K-Means clustering (`4` segments on `372,602` training records) identified four actionable customer profiles:

| Segment | Size | Profile Summary | Observed Churn Rate |
| :--- | :---: | :--- | :---: |
| **Cluster 0 (High-Friction / At-Risk)** | 75,095 | Lower fees (`₹400.15`), low usage (`11.49 GB`), **highest dropped calls (`5.26%`)**, **most support contacts (`2.07`)**, **lowest satisfaction (`3.00`)** | **33.29%** |
| **Cluster 1 (Mid-High Tier Stable)** | 87,790 | Higher fees (`₹836.73`), moderate usage (`37.60 GB`), good satisfaction (`3.98`) | 14.87% |
| **Cluster 2 (Heavy Data / High Spend)** | 49,106 | Highest fees (`₹1,204.11`), highest data usage (`90.19 GB`), solid satisfaction (`3.88`) | 16.70% |
| **Cluster 3 (Low-Usage / Loyal)** | 160,611 | Lowest usage (`9.34 GB`), lowest fees (`₹356.81`), fewest support contacts (`0.69`), **highest satisfaction (`4.26`)** | **10.31%** |

**Takeaway:** Churn risk is heavily concentrated in **Cluster 0** (`33.29%` churn—over three times Cluster 3's rate), driven by service friction rather than high data consumption.

---

## 5. Data Usage Forecasting Results

`HistGradientBoostingRegressor` accurately estimates next-month data consumption (`next_month_data_gb`) using snapshot-time features:

- **Validation (Sep–Oct 2025, `104,706` rows):** MAE = **4.2909 GB**, RMSE = **8.0427 GB**, R² = **0.9517**
- **Final Test (Nov–Dec 2025, `104,897` rows):** MAE = **4.2966 GB**, RMSE = **8.0134 GB**, R² = **0.9529**
- **Comparison vs. Median Baseline:** *Not available – requires notebook execution.*

This accuracy enables proactive plan-fit alerts when predicted next-month usage diverges from a customer's current allowance.

---

## 6. Retention Prioritization Approach (8% Capacity)

Instead of relying on a fixed `0.50` probability cutoff—which catches only `13%` of churners on the final test set (`2,417` of `18,002`)—subscribers are ranked by predicted churn probability from `HistGradientBoostingClassifier` and capped at **8% of eligible accounts**:

- **Validation 8% Review Queue (`Sep–Oct 2025`):** Selected `8,386` of `104,830` eligible records (`8.0%`), achieving **52% churn precision** and **25% churn recall** (`3.07x` higher churn concentration than the `16.92%` baseline rate, nearly doubling recall compared to the `0.50` threshold).
- **Final Test (`Nov–Dec 2025`) 8% Queue & Classroom Cost Simulation:** *Not available – requires notebook execution.*

---

## 7. Business Relevance & Potential Value (Estimates vs. Proven Impact)

- **What This Prototype Provides:** A reliable, auditable **human review prioritization list** bounded by the 8% team capacity, plus accurate next-month data forecasts (`±4.30 GB` MAE) and a clear service-friction segment (`Cluster 0`) for operational root-cause investigation.
- **What Is NOT Proven:** Model scores and historical correlations are **not causal proof of business savings**. Because no outreach treatment, retention offer, or A/B experiment exists in the dataset, **we cannot claim that contacting flagged subscribers will prevent churn or generate guaranteed revenue savings**.

---

## 8. Limitations & Recommended Next Steps

### Key Limitations
1. **Unverified Test-Set Queue & Ranking Metrics:** Final test-set 8% queue counts, classroom cost simulation, ROC-AUC, PR-AUC, and regression median-baseline comparisons are *Not available – requires notebook execution*.
2. **Low Recall Without Capacity Ranking:** At the default `0.50` threshold, `HistGradientBoostingClassifier` misses `15,585` of `18,002` test-set churners (`13%` recall).
3. **Subgroup Error Profile Unknown:** False-positive/false-negative error analysis across regions, plans, contracts, and satisfaction bands is *Not available – requires notebook execution*.
4. **No Causal Evidence:** Observed links (e.g., month-to-month contracts or dropped calls vs. churn) reflect historical correlation, not intervention impact.

### Recommended Next Steps
1. **Complete Remaining Notebook Checks:** Execute ROC-AUC/PR-AUC, test-set 8% queue + classroom cost simulation, median regression baseline, subgroup error analysis, and missing SQL/statistical checks in `Hack.ipynb`.
2. **Service-Quality Audit on Cluster 0:** Investigate dropped-call and support-ticket drivers in the `East` and `South` regions where service friction coincides with elevated churn.
3. **Controlled Retention Pilot (Next Experiment):** Run a randomized controlled experiment on the top-8% review queue (split into outreach vs. holdout control groups) to measure actual incremental retention lift and true ROI before full rollout.
