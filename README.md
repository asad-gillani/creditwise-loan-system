# CreditWise Loan System

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-EAB308.svg)](LICENSE)

![CreditWise Dashboard](assets/dashboard.png)

An end-to-end machine learning application that predicts loan approval and credit risk in real time. A leakage-free **scikit-learn Pipeline** handles feature engineering, preprocessing, and classification. A **Streamlit** dashboard serves instant decisions with an approval probability, the factors behind each decision, and an adjustable risk appetite.

**[Live Demo → Launch CreditWise on Streamlit Cloud](https://creditwise-loan-system-7glqnhtw97pzvhcndpfxw6.streamlit.app/)**

---

## Highlights

| | |
|---|---|
| **Held-out ROC-AUC** | **0.984** on 190 unseen applicants |
| **Precision / Recall / F1** | 0.891 / 0.950 / 0.919 at the default 50% cut-off |
| **Model** | Gradient boosting, selected by cross-validation over four candidates |
| **Calibration** | Brier score 0.039, so the displayed probabilities are trustworthy |

---

## Features

- **Leakage-Free Pipeline** (`src/features.py`)
  - Ratio features, imputation, scaling, and encoding all live inside one `Pipeline` and are fitted on training data only.
  - Rows with a missing label are dropped, never imputed. A guessed label would poison training.
  - Engineers affordability ratios: `Total_Income`, `Loan_To_Income`, `Monthly_Payment`, `Payment_To_Income`, `Savings_To_Loan`, and `Collateral_Coverage`.

- **Rigorous Model Selection** (`src/train.py`)
  - Compares logistic regression, random forest, gradient boosting, and Naive Bayes with stratified 5-fold cross-validation.
  - Evaluates the winner once on an untouched 20% test split, then refits on all labeled data for shipping.
  - Saves metrics, feature importance, and the UI input profile alongside the model in one artifact.

- **Explainable Decisions** (`src/explain.py`)
  - Every decision lists the inputs that pushed approval up or down, in percentage points versus a typical applicant.
  - Uses two perturbations (removal and insertion) so rejections caused by several weak inputs at once are still explained.

- **Interactive Streamlit App** (`app.py`)
  - Applicant form whose options come from the training data, so the UI can never offer a category the model has not seen.
  - **Risk appetite** control (Strict, Balanced, Lenient) that moves the approval cut-off without retraining.
  - Warns when an input falls outside the range the model was trained on.

---

## Dashboard Preview

![Assessment Result](assets/result.png)

---

## How It Works

```text
Applicant Data (data/loan_approval_data.csv or UI form)
        │
        ▼
Feature Engineering (src/features.py)
  • Ratios: loan-to-income, payment-to-income, savings and collateral coverage
  • Median / mode imputation, scaling (where needed), one-hot encoding
        │
        ▼
Training & Selection (src/train.py)
  • 5-fold CV across 4 models → best by ROC-AUC (ties go to lower Brier score)
  • One-time evaluation on a held-out test split
  • Saves {pipeline, report} → models/loan_pipeline.joblib
        │
        ▼
Streamlit App (app.py)
  • Probability, decision, risk-appetite cut-off
  • Decision drivers (src/explain.py) and affordability ratios
```

---

## Model Results

**Cross-validation** (5-fold, training split only):

| Model | ROC-AUC | Avg. Precision | F1 | Precision | Recall | Brier ↓ |
|---|---|---|---|---|---|---|
| **Gradient Boosting** | **0.985** | **0.953** | **0.935** | 0.906 | 0.966 | **0.034** |
| Random Forest | 0.982 | 0.933 | 0.912 | 0.931 | 0.895 | 0.070 |
| Logistic Regression | 0.930 | 0.857 | 0.789 | 0.722 | 0.870 | 0.105 |
| Naive Bayes | 0.905 | 0.823 | 0.778 | 0.781 | 0.778 | 0.106 |

**Held-out test set** (190 applicants never used for selection):

| ROC-AUC | Accuracy | Precision | Recall | F1 | Confusion (TN / FP / FN / TP) |
|---|---|---|---|---|---|
| 0.984 | 94.7% | 89.1% | 95.0% | 91.9% | 123 / 7 / 3 / 57 |

**What drives approvals** (permutation importance, drop in ROC-AUC): `Credit_Score` (0.268), `DTI_Ratio` (0.204), `Applicant_Income` (0.029), `Loan_Amount` (0.010). `Gender` and `Education_Level` have effectively zero importance (≤ 0.0004), so the model does not rely on them.

**Risk appetite trade-off** (held-out test set):

| Cut-off | Precision | Recall | Approval rate |
|---|---|---|---|
| 0.30 (Lenient) | 0.881 | 0.983 | 35.3% |
| 0.50 (Balanced) | 0.891 | 0.950 | 33.7% |
| 0.70 (Strict) | 0.905 | 0.950 | 33.2% |

---

## Project Structure

```text
creditwise-loan-system/
├── .streamlit/
│   └── config.toml                  # Dark fintech theme
├── assets/                          # README screenshots
├── data/
│   └── loan_approval_data.csv       # Loan applicant dataset (1,000 rows)
├── models/
│   └── loan_pipeline.joblib         # Trained pipeline + training report
├── src/
│   ├── __init__.py
│   ├── explain.py                   # Per-applicant decision drivers
│   ├── features.py                  # Loading, ratio features, pipeline construction
│   └── train.py                     # CV model selection, evaluation, artifact export
├── tests/
│   └── test_pipeline.py             # Leakage, robustness, and explanation tests
├── .gitignore
├── .python-version                  # Pinned Python version for uv
├── app.py                           # Streamlit application
├── LICENSE                          # MIT License
├── pyproject.toml                   # Dependencies, Ruff and pytest configuration
├── README.md
└── uv.lock                          # Locked dependency versions
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager

### 1. Clone the repository

```bash
git clone https://github.com/asad-gillani/creditwise-loan-system.git
cd creditwise-loan-system
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Train the model

```bash
uv run python -m src.train
```

This compares the candidate models, prints the cross-validation and test results, and saves the artifact to `models/loan_pipeline.joblib`.

> Run training with `python -m src.train` from the repository root so the saved model resolves `src.features` correctly.

| Option | Default | Description |
|---|---|---|
| `--data` | `data/loan_approval_data.csv` | Input CSV |
| `--output` | `models/loan_pipeline.joblib` | Where to save the artifact |
| `--test-size` | `0.2` | Fraction held out for the final evaluation |
| `--folds` | `5` | Cross-validation folds |
| `--seed` | `42` | Random seed for reproducible results |

### 4. Launch the app

```bash
uv run streamlit run app.py
```

---

## Dataset

1,000 applicants with 18 input columns. Each column has roughly 5% missing values, and 50 rows have no `Loan_Approved` label.

- **Numeric:** `Applicant_Income`, `Coapplicant_Income`, `Age`, `Dependents`, `Credit_Score`, `Existing_Loans`, `DTI_Ratio`, `Savings`, `Collateral_Value`, `Loan_Amount`, `Loan_Term`
- **Categorical:** `Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Education_Level`, `Gender`, `Employer_Category`
- **Target:** `Loan_Approved` (Yes / No). After dropping unlabeled rows, 31.4% of 950 applicants are approved.

---

## Testing & Code Quality

```bash
uv run pytest
uv run ruff format .
uv run ruff check .
```

The tests use synthetic data and cover label handling, missing and unseen inputs, zero-income edge cases, determinism, artifact contents, and explanation behavior.

---

## Deployment on Streamlit Community Cloud

1. Push the repository to the `main` branch on GitHub. Keep `models/loan_pipeline.joblib` committed, since the app loads it at startup.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **Create app**.
3. Select the repository, branch `main`, and main file path `app.py`, then click **Deploy**.

---

## Limitations & Future Improvements

- **Small, clean dataset:** the data appears to follow near-deterministic rules (a credit score above roughly 650 and a DTI ratio below roughly 0.39 almost fully determine eligibility). Scores this high likely overstate real-world performance, where outcomes are noisier.
- **Not a lending tool:** this is an educational demo and must not be used for real credit decisions.
- **Fairness auditing:** permutation importance shows no reliance on gender, but a proper audit would compare error rates across demographic groups.
- **Interest and term modeling:** `Monthly_Payment` ignores interest because the dataset has no rate column.
- **Monitoring:** in production, track feature drift and score distribution shifts, and recalibrate on fresh outcomes.

---

## Author

**Syed Asad Gillani**

## License

This project is licensed under the [MIT License](LICENSE).
