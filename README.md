# telecom-customer-churn-retention-ai

A telecom customer analytics and retention platform featuring churn prediction, K-Means customer segmentation, next-month data usage forecasting, and an 8% capacity-constrained retention prioritization dashboard built with Python and Streamlit for **Manthan Hackathon 2.0 – UC05 (NovaLink Mobile)**.

## Repository Structure

- `Hack.ipynb` — End-to-end data cleaning, EDA, statistical analysis, churn classification (Logistic Regression, HistGradientBoostingClassifier, Keras MLP), K-Means clustering, and next-month data usage regression.
- `Hack.html` — Exported HTML render of `Hack.ipynb`.
- `Final_Deliverables/` — Hackathon submission documents:
  - [`requirements.txt`](Final_Deliverables/requirements.txt)
  - [`README.md`](Final_Deliverables/README.md)
  - [`Sponsor_Summary.md`](Final_Deliverables/Sponsor_Summary.md)
  - [`Decision_Note.md`](Final_Deliverables/Decision_Note.md)
  - [`Model_Evidence.md`](Final_Deliverables/Model_Evidence.md)
- `Web_App/` — Interactive multi-page Streamlit SaaS dashboard powered by pre-exported models and verified notebook results ([run instructions](Web_App/README.md)).

> **Dataset Note:** `UC05_Telecom_Plan_Fit_Unclean_600k.jsonl` (~293 MB) is excluded from version control via `.gitignore` because it exceeds GitHub's 100 MB file-size limit. Place it in the repository root to re-run `Hack.ipynb` or `Web_App/export_models.py`.

## Quick Start (Web App)

```bash
cd Web_App
pip install -r requirements.txt
streamlit run app.py
```
