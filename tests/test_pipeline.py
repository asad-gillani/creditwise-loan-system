"""Fast, self-contained tests (synthetic data, no dependency on the real CSV)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from src.explain import explain_prediction
from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_FEATURES,
    TARGET,
    add_financial_ratios,
    build_pipeline,
    load_dataset,
)
from src.train import train


def make_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Synthetic applicants whose approval follows a clear credit/DTI/income rule."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "Applicant_ID": np.arange(n),
            "Applicant_Income": rng.integers(2000, 20000, n).astype(float),
            "Coapplicant_Income": rng.integers(0, 10000, n).astype(float),
            "Employment_Status": rng.choice(["Salaried", "Contract", "Self-employed"], n),
            "Age": rng.integers(21, 60, n).astype(float),
            "Marital_Status": rng.choice(["Married", "Single"], n),
            "Dependents": rng.integers(0, 4, n).astype(float),
            "Credit_Score": rng.integers(550, 800, n).astype(float),
            "Existing_Loans": rng.integers(0, 5, n).astype(float),
            "DTI_Ratio": rng.uniform(0.05, 0.6, n).round(2),
            "Savings": rng.integers(0, 20000, n).astype(float),
            "Collateral_Value": rng.integers(0, 50000, n).astype(float),
            "Loan_Amount": rng.integers(2000, 40000, n).astype(float),
            "Loan_Term": rng.choice([12.0, 24.0, 36.0, 48.0, 60.0], n),
            "Loan_Purpose": rng.choice(["Home", "Car", "Personal"], n),
            "Property_Area": rng.choice(["Urban", "Rural"], n),
            "Education_Level": rng.choice(["Graduate", "Not Graduate"], n),
            "Gender": rng.choice(["Male", "Female"], n),
            "Employer_Category": rng.choice(["Private", "MNC"], n),
        }
    )
    approved = (df.Credit_Score > 650) & (df.DTI_Ratio < 0.4) & (df.Applicant_Income > 5000)
    df[TARGET] = np.where(approved, "Yes", "No")
    return df


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory) -> str:
    df = make_frame()
    for column in ["Credit_Score", "Gender", "Loan_Term"]:  # realistic missing values
        df.loc[df.sample(frac=0.05, random_state=1).index, column] = np.nan
    df.loc[:9, TARGET] = np.nan  # unlabeled rows must be dropped, not imputed
    path = tmp_path_factory.mktemp("data") / "loans.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture(scope="module")
def trained(csv_path, tmp_path_factory):
    output = tmp_path_factory.mktemp("models") / "pipeline.joblib"
    train(Path(csv_path), output, test_size=0.2, folds=2, seed=0)
    return joblib.load(output)


def test_load_dataset_drops_unlabeled_rows_and_encodes_target(csv_path):
    X, y = load_dataset(csv_path)
    assert len(X) == len(y) == 390
    assert list(X.columns) == RAW_FEATURES
    assert set(y.unique()) <= {0, 1}


def test_load_dataset_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    make_frame(20).drop(columns=["Credit_Score"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Credit_Score"):
        load_dataset(path)


def test_ratio_features_never_produce_infinity():
    row = make_frame(3)[RAW_FEATURES].copy()
    row.loc[:, ["Applicant_Income", "Coapplicant_Income", "Loan_Amount"]] = 0.0
    out = add_financial_ratios(row)
    assert not np.isinf(out.select_dtypes("number").to_numpy()).any()
    assert out["Loan_To_Income"].isna().all()


def test_pipeline_scores_incomplete_and_unseen_inputs(trained):
    row = make_frame(1)[RAW_FEATURES].copy()
    row.loc[:, "Credit_Score"] = np.nan
    row.loc[:, "Employment_Status"] = "Astronaut"  # category never seen in training
    probability = trained["pipeline"].predict_proba(row)[0, 1]
    assert 0.0 <= probability <= 1.0


def test_artifact_contains_report_and_ui_profile(trained):
    report = trained["report"]
    assert report["test_metrics"]["roc_auc"] > 0.9
    assert set(report["profile"]["categories"]) == set(CATEGORICAL_FEATURES)
    assert set(report["profile"]["ranges"]) == set(NUMERIC_FEATURES)
    assert report["dataset"]["dropped_unlabeled"] == 10


def test_explanation_blames_a_weak_credit_score(trained):
    profile = trained["report"]["profile"]
    typical = pd.DataFrame([{f: profile["baseline"][f] for f in RAW_FEATURES}])
    typical["Credit_Score"] = 520.0
    impacts = explain_prediction(trained["pipeline"], typical, profile["baseline"])
    worst = impacts.loc[impacts["impact"].idxmin()]
    assert worst["feature"] == "Credit_Score"
    assert worst["impact"] < 0


def test_pipeline_is_deterministic():
    X, y = load_dataset_from_frame(make_frame(200))
    first = build_pipeline(HistGradientBoostingClassifier(random_state=0)).fit(X, y)
    second = build_pipeline(HistGradientBoostingClassifier(random_state=0)).fit(X, y)
    assert np.allclose(first.predict_proba(X), second.predict_proba(X))


def load_dataset_from_frame(df: pd.DataFrame):
    return df[RAW_FEATURES], (df[TARGET] == "Yes").astype(int)
