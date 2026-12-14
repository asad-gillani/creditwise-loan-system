"""Model-agnostic, per-applicant explanations for CreditWise decisions."""

from __future__ import annotations

import pandas as pd

from src.features import RAW_FEATURES


def explain_prediction(pipeline, applicant: pd.DataFrame, baseline: dict) -> pd.DataFrame:
    """Estimate how much each input moves this applicant's approval probability.

    Two complementary perturbations are averaged for every raw feature:

    * *Removal*: swap the applicant's value for the typical (median / most common) training value
      and see how far the probability falls.
    * *Insertion*: start from a fully typical applicant, add only this applicant's value, and see
      how far the probability moves.

    Removal alone misses rejections caused by two weak inputs at once (fixing one still fails on
    the other); insertion catches those. ``impact`` is the average, in percentage points:
    positive means the applicant's value helps approval relative to a typical applicant, negative
    means it hurts.
    """
    typical = pd.DataFrame([{f: baseline[f] for f in RAW_FEATURES}])
    removals, insertions = [], []
    for feature in RAW_FEATURES:
        removed = applicant.copy()
        removed[feature] = baseline[feature]
        removals.append(removed)
        inserted = typical.copy()
        inserted[feature] = applicant.iloc[0][feature]
        insertions.append(inserted)

    batch = pd.concat([applicant, typical, *removals, *insertions], ignore_index=True)
    probability = pipeline.predict_proba(batch)[:, 1]
    n = len(RAW_FEATURES)
    applicant_p, typical_p = probability[0], probability[1]
    removal_drop = applicant_p - probability[2 : 2 + n]
    insertion_gain = probability[2 + n :] - typical_p

    result = pd.DataFrame(
        {
            "feature": RAW_FEATURES,
            "value": [applicant.iloc[0][f] for f in RAW_FEATURES],
            "typical": [baseline[f] for f in RAW_FEATURES],
            "impact": (removal_drop + insertion_gain) / 2 * 100.0,
        }
    )
    order = result["impact"].abs().sort_values(ascending=False).index
    return result.loc[order].reset_index(drop=True)
