"""Evaluation metrics for predictive performance and group fairness."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def _safe_rate(mask: np.ndarray) -> float:
    """Return the mean of a boolean mask, guarding against empty groups."""
    if len(mask) == 0:
        return float("nan")
    return float(np.mean(mask))


def group_rates(y_true, y_pred, group) -> pd.DataFrame:
    """Compute selection and true positive rates by group."""
    frame = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "group": group})
    rows = []
    for group_value, subset in frame.groupby("group"):
        positives = subset[subset["y_true"] == 1]
        rows.append(
            {
                "group": int(group_value),
                "n": int(len(subset)),
                "base_rate": float(subset["y_true"].mean()),
                "selection_rate": float(subset["y_pred"].mean()),
                "true_positive_rate": _safe_rate(positives["y_pred"].to_numpy() == 1),
            }
        )
    return pd.DataFrame(rows)


def fairness_gaps(y_true, y_pred, group) -> dict:
    """Compute demographic parity and equal opportunity gaps.

    The gaps are absolute differences between the two abstract groups.
    Smaller values indicate more similar group-level outcomes.
    """
    rates = group_rates(y_true, y_pred, group)
    if len(rates) != 2:
        raise ValueError("This prototype expects exactly two groups: 0 and 1.")
    selection_gap = abs(rates.loc[0, "selection_rate"] - rates.loc[1, "selection_rate"])
    tpr_gap = abs(rates.loc[0, "true_positive_rate"] - rates.loc[1, "true_positive_rate"])
    return {
        "demographic_parity_gap": float(selection_gap),
        "equal_opportunity_gap": float(tpr_gap),
    }


def evaluate_predictions(y_true, y_pred, group) -> dict:
    """Return standard classification and fairness metrics."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    metrics.update(fairness_gaps(y_true, y_pred, group))
    return metrics


def metrics_to_frame(results: dict[str, dict]) -> pd.DataFrame:
    """Convert nested result dictionaries to a readable table."""
    return pd.DataFrame(results).T.reset_index(names="method")
