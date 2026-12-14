"""Data loading, feature engineering, and pipeline construction for CreditWise.

Everything that touches the data lives inside a single scikit-learn ``Pipeline`` (ratio features,
imputation, scaling, encoding, model), so the transformations learned during training are the
exact ones applied at inference time.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "Loan_Approved"
ID_COLUMN = "Applicant_ID"
LABELS = {"yes": 1, "no": 0}

NUMERIC_FEATURES = [
    "Applicant_Income",
    "Coapplicant_Income",
    "Age",
    "Dependents",
    "Credit_Score",
    "Existing_Loans",
    "DTI_Ratio",
    "Savings",
    "Collateral_Value",
    "Loan_Amount",
    "Loan_Term",
]
CATEGORICAL_FEATURES = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Education_Level",
    "Gender",
    "Employer_Category",
]
RAW_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
RATIO_FEATURES = [
    "Total_Income",
    "Loan_To_Income",
    "Monthly_Payment",
    "Payment_To_Income",
    "Savings_To_Loan",
    "Collateral_Coverage",
]


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read the loan CSV and return ``(features, target)``.

    Rows without a label are dropped (never imputed: a guessed label would poison training), the
    identifier column is ignored, and ``Yes``/``No`` is mapped to ``1``/``0``.
    """
    df = pd.read_csv(path)
    missing = [c for c in [*RAW_FEATURES, TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    target = df[TARGET].astype(str).str.strip().str.lower().map(LABELS)
    if target.isna().any():
        raise ValueError(f"{TARGET} must only contain Yes/No values.")
    return df[RAW_FEATURES].copy(), target.astype(int)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide, returning NaN (to be imputed later) wherever the denominator is not positive."""
    return numerator / denominator.where(denominator > 0)


def add_financial_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    """Append affordability and coverage ratios to the raw applicant columns.

    ``Monthly_Payment`` is principal divided by term; it ignores interest because the dataset has
    no rate column, which is fine for a relative affordability signal.
    """
    out = frame.copy()
    out[NUMERIC_FEATURES] = out[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")

    income = out["Applicant_Income"] + out["Coapplicant_Income"]
    out["Total_Income"] = income
    out["Loan_To_Income"] = _safe_divide(out["Loan_Amount"], income)
    out["Monthly_Payment"] = _safe_divide(out["Loan_Amount"], out["Loan_Term"])
    out["Payment_To_Income"] = _safe_divide(out["Monthly_Payment"], income)
    out["Savings_To_Loan"] = _safe_divide(out["Savings"], out["Loan_Amount"])
    out["Collateral_Coverage"] = _safe_divide(out["Collateral_Value"], out["Loan_Amount"])
    return out


def build_preprocessor(scale: bool = False) -> ColumnTransformer:
    """Median-impute numerics (optionally scale) and mode-impute + one-hot encode categoricals."""
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES + RATIO_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )


def build_pipeline(estimator, scale: bool = False) -> Pipeline:
    """Raw applicant columns in, approval probability out. Fitted on training data only."""
    return Pipeline(
        [
            ("features", FunctionTransformer(add_financial_ratios, validate=False)),
            ("preprocess", build_preprocessor(scale=scale)),
            ("model", estimator),
        ]
    )
