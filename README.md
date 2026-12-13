# CreditWise Loan System

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-EAB308.svg)](LICENSE)

An end-to-end machine learning application that evaluates loan approval eligibility and credit risk. It combines a leakage-free **scikit-learn Pipeline** for preprocessing and classification with an interactive **Streamlit** interface for real-time predictions.

**[Live Demo → Launch CreditWise on Streamlit Cloud](https://creditwise-loan-system-7glqnhtw97pzvhcndpfxw6.streamlit.app/)**

---

## Overview

Financial institutions need consistent, data-driven underwriting to assess applicants fairly and reduce default risk. CreditWise packages the full workflow into a single reproducible system:

- **Training** (`src/train.py`): builds, evaluates, and serializes a preprocessing + classification pipeline.
- **Serving** (`app.py`): loads the trained pipeline and returns instant eligibility predictions through a web UI.

Because preprocessing and the estimator live in one serialized pipeline, the exact transformations learned during training are applied at inference time. This prevents train/serve skew and data leakage.

---

## Features

- **Leakage-Free Pipeline:** preprocessing is fitted on training data only and bundled with the classifier into a single artifact (`models/loan_pipeline.joblib`).
- **Reproducible Training:** one command trains, evaluates, and saves the model.
- **Real-Time Predictions:** enter applicant details in the Streamlit UI and get an approval decision immediately.
- **Business-Aware Evaluation:** model quality is judged on metrics suited to imbalanced, cost-sensitive lending data (see below).

---

## Evaluation Metrics

Loan approval datasets are typically imbalanced, and the two kinds of error carry different business costs. Accuracy alone is therefore not enough, and the model is evaluated with:

| Metric | What It Measures | Business Impact |
|---|---|---|
| **ROC-AUC** | Ranking ability across all classification thresholds | Threshold-independent model quality |
| **Precision** | Share of predicted approvals that are genuinely creditworthy | Lower default risk |
| **Recall** | Share of truly eligible applicants who are approved | Fewer lost customers |
| **F1-Score** | Harmonic mean of precision and recall | Balanced overall performance |

---

## How It Works

```text
Applicant Data (data/loan_approval_data.csv or UI input)
        │
        ▼
Preprocessing + Classification Pipeline (src/train.py)
  • Fit on training split only (no leakage)
  • Evaluated with ROC-AUC, Precision, Recall, F1
  • Serialized → models/loan_pipeline.joblib
        │
        ▼
Streamlit App (app.py)
  • Loads the saved pipeline
  • Collects applicant details
  • Returns real-time approval prediction
```

---

## Project Structure

```text
creditwise-loan-system/
├── data/
│   └── loan_approval_data.csv      # Loan applicant dataset
├── models/
│   └── loan_pipeline.joblib        # Trained pipeline artifact
├── src/
│   └── train.py                    # Training and evaluation script
├── app.py                          # Streamlit web application
├── pyproject.toml                  # Project dependencies and configuration
├── .gitignore
├── LICENSE
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager (or `pip`)

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/creditwise-loan-system.git
cd creditwise-loan-system
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Train the model

```bash
uv run python src/train.py
```

This evaluates the pipeline and saves it to `models/loan_pipeline.joblib`.

### 4. Launch the app

```bash
uv run streamlit run app.py
```

---

## Deployment on Streamlit Community Cloud

1. Push the repository to the `main` branch on GitHub.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **Create app**.
3. Select your repository, branch `main`, and main file path `app.py`, then click **Deploy**.

> **Note:** The app needs `models/loan_pipeline.joblib` at runtime. Make sure the trained artifact is committed to the repository (and not Git-ignored), or train it on startup.

---

## Limitations & Future Improvements

- **Threshold Tuning:** the default 0.5 decision threshold can be adjusted to reflect the real cost of false positives (approved defaulters) versus false negatives (rejected good applicants).
- **Model Benchmarking:** compare multiple tabular estimators (for example, gradient boosting) and calibrate predicted probabilities for more reliable risk scores.
- **Explainability:** add SHAP or feature-importance views so each decision can be justified to applicants and auditors.
- **Fairness Auditing:** evaluate performance across demographic groups to detect and mitigate bias in lending decisions.
- **Monitoring:** in production, continuously track feature drift and score distribution shifts.

---

## Author

**Syed Asad Gillani**

## License

This project is licensed under the [MIT License](LICENSE).
