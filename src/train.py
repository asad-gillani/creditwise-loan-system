"""Train, evaluate, and persist the CreditWise loan approval pipeline.

Run from the repository root so the saved artifact resolves ``src.features`` correctly:

    uv run python -m src.train

Workflow: stratified train/test split -> cross-validated model comparison on the training split
-> one honest evaluation on the untouched test split -> refit on all labeled data for shipping.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_pipeline,
    load_dataset,
)

LOGGER = logging.getLogger("creditwise.train")

DEFAULT_DATA = Path("data/loan_approval_data.csv")
DEFAULT_OUTPUT = Path("models/loan_pipeline.joblib")
DECISION_THRESHOLD = 0.5
THRESHOLD_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
CV_SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
    "brier": "neg_brier_score",
}


def candidate_models(seed: int) -> dict:
    """Models compared during selection. Naive Bayes is the original notebook's pick."""
    return {
        "logistic_regression": build_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced"), scale=True
        ),
        "random_forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=seed
            )
        ),
        "gradient_boosting": build_pipeline(
            HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=200, random_state=seed
            )
        ),
        "naive_bayes": build_pipeline(GaussianNB(), scale=True),
    }


def cross_validate_candidates(models: dict, X, y, folds: int, seed: int) -> list[dict]:
    """Stratified k-fold comparison. Every fold refits imputers, scalers, and encoders."""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for name, pipeline in models.items():
        scores = cross_validate(pipeline, X, y, cv=splitter, scoring=CV_SCORING)
        row = {"model": name}
        for metric in CV_SCORING:
            mean = float(scores[f"test_{metric}"].mean())
            row[metric] = -mean if metric == "brier" else mean
        rows.append(row)
        LOGGER.info(
            "%-20s AUC=%.3f  AP=%.3f  F1=%.3f  precision=%.3f  recall=%.3f  brier=%.3f",
            name, row["roc_auc"], row["average_precision"], row["f1"],
            row["precision"], row["recall"], row["brier"],
        )  # fmt: skip
    return rows


def select_best(results: list[dict]) -> dict:
    """Highest ROC-AUC wins; near-ties (same 3 decimals) go to the better-calibrated model."""
    return max(results, key=lambda r: (round(r["roc_auc"], 3), -r["brier"]))


def evaluate(pipeline, X, y, threshold: float = DECISION_THRESHOLD) -> dict:
    """Threshold-dependent and threshold-free metrics on a held-out set."""
    probability = pipeline.predict_proba(X)[:, 1]
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "brier": float(brier_score_loss(y, probability)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y)),
    }


def threshold_table(pipeline, X, y) -> pd.DataFrame:
    """Precision/recall trade-off as the approval cut-off moves (risk appetite)."""
    probability = pipeline.predict_proba(X)[:, 1]
    rows = []
    for cutoff in THRESHOLD_GRID:
        predicted = (probability >= cutoff).astype(int)
        rows.append(
            {
                "threshold": cutoff,
                "precision": precision_score(y, predicted, zero_division=0),
                "recall": recall_score(y, predicted, zero_division=0),
                "f1": f1_score(y, predicted, zero_division=0),
                "approval_rate": float(predicted.mean()),
            }
        )
    return pd.DataFrame(rows)


def feature_importance(pipeline, X, y, seed: int) -> pd.DataFrame:
    """Permutation importance over the raw input columns (drop in ROC-AUC when shuffled)."""
    result = permutation_importance(
        pipeline, X, y, scoring="roc_auc", n_repeats=20, random_state=seed
    )
    frame = pd.DataFrame(
        {
            "feature": X.columns,
            "importance": result.importances_mean,
            "std": result.importances_std,
        }
    )
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def input_profile(X: pd.DataFrame) -> dict:
    """Allowed categories, ranges, and typical values so the UI matches the training data."""
    return {
        "categories": {c: sorted(X[c].dropna().unique().tolist()) for c in CATEGORICAL_FEATURES},
        "ranges": {
            c: {
                "min": float(X[c].min()),
                "median": float(X[c].median()),
                "max": float(X[c].max()),
            }
            for c in NUMERIC_FEATURES
        },
        "choices": {
            c: sorted(float(v) for v in X[c].dropna().unique())
            for c in ("Dependents", "Loan_Term", "Existing_Loans")
        },
        "baseline": {
            **{c: float(X[c].median()) for c in NUMERIC_FEATURES},
            **{c: X[c].mode().iloc[0] for c in CATEGORICAL_FEATURES},
        },
    }


def train(data: Path, output: Path, test_size: float, folds: int, seed: int) -> dict:
    """Run the full workflow and write the artifact. Returns the training report."""
    X, y = load_dataset(data)
    raw_rows = len(pd.read_csv(data))
    LOGGER.info(
        "Loaded %d labeled applicants (%d unlabeled rows dropped). Approval rate: %.1f%%",
        len(y), raw_rows - len(y), y.mean() * 100,
    )  # fmt: skip

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    models = candidate_models(seed)
    LOGGER.info("\n5-fold cross-validation on the training split:")
    cv_results = cross_validate_candidates(models, X_train, y_train, folds, seed)
    best = select_best(cv_results)
    LOGGER.info("Selected model: %s", best["model"])

    holdout_model = candidate_models(seed)[best["model"]].fit(X_train, y_train)
    test_metrics = evaluate(holdout_model, X_test, y_test)
    LOGGER.info(
        "\nHeld-out test set (n=%d): AUC=%.3f  accuracy=%.3f  precision=%.3f  recall=%.3f  F1=%.3f",
        test_metrics["n"], test_metrics["roc_auc"], test_metrics["accuracy"],
        test_metrics["precision"], test_metrics["recall"], test_metrics["f1"],
    )  # fmt: skip

    importance = feature_importance(holdout_model, X_test, y_test, seed)
    thresholds = threshold_table(holdout_model, X_test, y_test)

    # Ship a model fitted on every labeled row; the metrics above stay honest because they came
    # from a model that never saw the test split.
    final_model = candidate_models(seed)[best["model"]].fit(X, y)

    report = {
        "model_name": best["model"],
        "decision_threshold": DECISION_THRESHOLD,
        "cv_results": pd.DataFrame(cv_results),
        "test_metrics": test_metrics,
        "threshold_table": thresholds,
        "importance": importance,
        "dataset": {
            "labeled_rows": int(len(y)),
            "dropped_unlabeled": int(raw_rows - len(y)),
            "approval_rate": float(y.mean()),
            "test_size": test_size,
        },
        "profile": input_profile(X),
        "sklearn_version": sklearn.__version__,
        "seed": seed,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final_model, "report": report}, output)
    LOGGER.info("Saved artifact to %s", output)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the CreditWise loan approval pipeline.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not 0.05 <= args.test_size <= 0.5:
        parser.error("--test-size must be between 0.05 and 0.5.")
    if args.folds < 2:
        parser.error("--folds must be at least 2.")
    return args


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    if not args.data.exists():
        LOGGER.error("Data file not found: %s", args.data)
        return 1
    report = train(args.data, args.output, args.test_size, args.folds, args.seed)
    top = report["importance"].head(5)
    LOGGER.info(
        "\nTop drivers (permutation importance):\n%s",
        top.round(4).to_string(index=False),
    )
    LOGGER.info(
        "\nThreshold trade-off:\n%s",
        report["threshold_table"].round(3).to_string(index=False),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
