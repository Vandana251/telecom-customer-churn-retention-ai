# Decision Note – Churn Model Selection, 8% Review Queue & Operational Scope

**Project:** Manthan Hackathon 2.0 – UC05: Telecom Customer Plan Fit and Retention (NovaLink Mobile)  
**Source of Truth:** Executed code cell outputs in `Hack.ipynb`  

---

## 1. Purpose of This Decision Note

This document records the modeling, validation, leakage-control, and capacity-prioritization decisions made for NovaLink Mobile's 30-day churn prototype, clarifies what the current evidence supports, and identifies items still requiring notebook execution before final sign-off.

---

## 2. Temporal Train / Validation / Test Strategy

To prevent future information from leaking into historical training and to mirror production deployment on upcoming billing months, records were split strictly by `snapshot_month`:

| Split | Period (2025) | Total Clean Rows | Classification Known Labels | Regression Valid Targets | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Train** | Jan – Aug | 379,105 | 372,602 | 371,727 | Fit imputers, encoders, scalers, K-Means, and ML/DL models |
| **Validation** | Sep – Oct | 106,721 | 104,830 | 104,706 | Compare models, tune threshold/queue logic, select candidate |
| **Final Test** | Nov – Dec | 106,974 | 105,144 | 104,897 | Final out-of-time evaluation (no tuning performed on test) |

---

## 3. Data Leakage Prevention

Strict controls were enforced prior to fitting any preprocessing or model:

1. **Identifier & Metadata Exclusion:** `customer_id`, `snapshot_month`, and `ingest_batch_id` were dropped from model features.
2. **Target Isolation:** Both targets (`churn_next_30d` and `next_month_data_gb`) were excluded from the input feature matrix (`15` raw features) in both classification and regression pipelines.
3. **Derived EDA Columns Excluded:** Helper bins created during EDA (`tenure_group`, `fee_group`) were dropped prior to modeling.
4. **Unknown Target Exclusion:** `10,224` rows with unknown/invalid `churn_next_30d` labels were removed before supervised training/scoring rather than imputed as non-churn.
5. **Train-Only Preprocessing Fit:** `SimpleImputer(strategy="median")`, `SimpleImputer(strategy="most_frequent")`, `OneHotEncoder(handle_unknown="ignore")`, and `StandardScaler()` were `.fit()` **exclusively on training data** (`Jan–Aug`) and applied to validation and test sets using `.transform()`.

---

## 4. Models Evaluated and Performance

Three classification architectures were trained on `372,602` training records (`28` encoded features, default class weights) and compared on the `Sep–Oct` validation set (`104,830` records, `17,748` positive churns):

| Model | Validation Accuracy | Validation Churn Precision | Validation Churn Recall | Validation Churn F1 | Validation ROC-AUC | Validation PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (`max_iter=1000`) | 0.839 | 0.612 | 0.134 | 0.220 | Not available – requires notebook execution | Not available – requires notebook execution |
| **HistGradientBoostingClassifier** (`max_iter=100, lr=0.1, max_leaf_nodes=31`) | **0.840** | 0.621 | **0.140** | **0.229** | Not available – requires notebook execution | Not available – requires notebook execution |
| **Keras MLP** (`64 -> Dropout(0.3) -> 32 -> Dropout(0.2) -> 1`, 10 epochs) | 0.838 | **0.685** | 0.083 | 0.147 | Not available – requires notebook execution | Not available – requires notebook execution |

*Additional Validation Tuning Check:* Lowering `HistGradientBoostingClassifier`'s classification threshold from `0.50` to `0.30` increased validation churn recall from `0.14` to `0.37` and churn F1 from `0.23` to `0.41` (precision `0.45`, accuracy `0.82`).

---

## 5. Final Model Selection and Justification

- **Selected Model:** **`HistGradientBoostingClassifier`**
- **Justification:** Among the executed validation comparisons, `HistGradientBoostingClassifier` achieved the highest **Churn F1-Score (`0.229`)**, highest **Churn Recall (`0.140`)**, and highest **Accuracy (`0.840`)** on `Sep–Oct` validation data, outperforming Logistic Regression (`F1 = 0.220`, `Recall = 0.134`) and the Keras MLP (`F1 = 0.147`, `Recall = 0.083`).
- **Caveat on Selection Evidence:** Ranking-based metrics (**ROC-AUC** and **PR-AUC**) and validation 8%-capacity precision/recall comparisons across all three models are *Not available – requires notebook execution*. Because the operational use case ranks the top 8% by predicted probability rather than cutting off at `0.50`, computing ROC-AUC, PR-AUC, and `@8%` precision/recall for all three models is required to confirm whether `HistGradientBoostingClassifier` also dominates in ranking quality.
- **Final Test Evaluation (`Nov–Dec`, `105,144` rows at `0.50` threshold):** `HistGradientBoostingClassifier` achieved `0.84` accuracy, `0.61` churn precision, `0.13` churn recall, and `0.22` churn F1 (`2,417` true positives, `15,585` false negatives, `1,548` false positives, `85,594` true negatives).

---

## 6. 8% Retention Review Capacity & Prioritization Logic

### Prioritization Mechanism
1. Filter to eligible subscribers with valid feature snapshots (deduplicated to latest snapshot per `customer_id`).
2. Score each subscriber using the model's predicted probability `P(churn_next_30d = 1)`.
3. Sort subscribers in descending order of predicted churn risk and select strictly the top `k = int(N * 0.08)` rows so the review queue **never exceeds 8%**.

### Observed Queue Results
- **Validation Set (`val_latest`, `104,830` eligible customers):**
  - **Queue Size (Cell 398, `int(N * 0.08)`):** `8,386` records (`8.0%` — strictly `<= 8.0%`). *(Note: an earlier duplicate cell in Cell 352 used `np.ceil`, yielding `8,387` = `8.00057%`, which slightly exceeds the 8% cap and should be removed.)*
  - **Validation Queue Performance:** Churn Precision = **0.52**, Churn Recall = **0.25**, Churn F1-Score = **0.34**, Accuracy = **0.83**.
  - **Operational Meaning:** Concentrating review capacity on the top 8% raises churn hit rate to `52%` (vs. `16.92%` overall churn rate) and captures `25%` of all validation churners within the fixed workload budget.
- **Final Test Set (`Nov–Dec`) 8% Queue Evaluation:** **Not available – requires notebook execution.**

---

## 7. Classroom Cost Simulation & Assumptions

Per the UC05 case specification, scenario costs are evaluated under stated classroom assumptions (not actual company financials):
- **Missed churn event:** `100` units
- **Unnecessary contact (non-churner contacted):** `5` units
- **Contact outreach cost (every queued customer):** `1` unit
- **No-contact baseline:** `100` units × total observed churn events

**Current Notebook Status:** **Not available – requires notebook execution.** `Hack.ipynb` has not yet executed the 8% queue selection or the cost simulation formula on the final `Nov–Dec` test set (`test_cls`), so simulated queue cost vs. no-contact baseline cost cannot be reported yet.

---

## 8. Risks, Limitations & Operational Recommendations

### Risks and Limitations
1. **No Causal Proof of Retention Savings:** The dataset contains observational monthly snapshots with no retention campaign, offer assignment, or randomized control group. Even once the classroom cost simulation is executed, **neither queue capture nor simulated cost represents measured savings or proof that outreach saves customers**.
2. **Incomplete Ranking & Test-Queue Evidence:** ROC-AUC, PR-AUC, test-set 8% queue performance, subgroup error analysis, and regression median-baseline comparisons remain unexecuted in `Hack.ipynb`.
3. **Class Imbalance & Calibration:** Default-threshold (`0.50`) recall is low (`13%` on test), and probability calibration has not been evaluated.
4. **Reproducibility Gap:** Keras MLP training in `Hack.ipynb` did not set fixed random seeds, causing earlier markdown text to diverge from final cell outputs.

### Operational Recommendations
1. **Deploy Strictly as a Human-in-the-Loop Triage Aid:** Present the top-8% list alongside key risk indicators (e.g., high dropped-call rate, repeated support contacts, late billing days, low satisfaction) so retention specialists can investigate root causes rather than blindly sending discounts.
2. **Execute Missing UC05 Verification Steps Before Submission:** Add ROC-AUC/PR-AUC, test-set 8% queue ranking, classroom cost comparison, subgroup failure review, and fixed random seeds in `Hack.ipynb`.
3. **Validate Impact via Controlled Pilot:** Measure true retention uplift through an A/B holdout trial on the 8%-ranked queue before scaling operational spend.
