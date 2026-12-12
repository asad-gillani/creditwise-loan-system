# CreditWise Loan System

An end-to-end Machine Learning web application built with **Scikit-Learn Pipelines** and **Streamlit** to evaluate loan approval eligibility and credit risk.

**Live Demo:** [Launch CreditWise on Streamlit Cloud](https://creditwise-loan-system-7glqnhtw97pzvhcndpfxw6.streamlit.app/)

## Overview
Financial institutions need consistent, data-driven underwriting to assess applicants fairly and reduce default risk. **CreditWise Loan System** uses a leakage-free preprocessing and classification pipeline (`src/train.py`) and serves real-time predictions through an interactive web UI (`app.py`).

## Key Evaluation Metrics
Because loan approval datasets are typically imbalanced and errors have different business costs, model quality is evaluated using:
- **ROC-AUC:** Measures ranking ability across all classification thresholds.
- **Precision:** Measures how many predicted approvals are genuinely creditworthy (reduces default risk).
- **Recall:** Measures how many truly eligible applicants are successfully approved (reduces lost business).
- **F1-Score:** Balances precision and recall.

## Project Structure
```text
creditwise-loan-system/
├── data/
│   └── loan_approval_data.csv
├── models/
│   └── loan_pipeline.joblib
├── src/
│   └── train.py
├── app.py
├── pyproject.toml
├── .gitignore
└── README.md

## Limitations & Future Improvements
- **Threshold Tuning:** Default classification thresholds can be adjusted based on business cost (false positives vs. false negatives in loan defaults).
- **Model Benchmarking:** Comparing multiple tabular estimators and calibrating probabilities can further strengthen underwriting reliability.
- **Monitoring:** In production lending, feature drift and score distribution shifts should be tracked continuously.