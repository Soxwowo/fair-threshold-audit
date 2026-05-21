"""Fairness-aware post-processing model utilities."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score

from src.evaluation import evaluate_predictions


@dataclass
class ThresholdPolicy:
    """Decision thresholds for the two abstract groups."""

    threshold_group_0: float
    threshold_group_1: float

    def as_dict(self) -> dict:
        return {
            "threshold_group_0": self.threshold_group_0,
            "threshold_group_1": self.threshold_group_1,
        }


def predict_with_group_thresholds(probabilities, group, policy: ThresholdPolicy) -> np.ndarray:
    """Apply group-specific thresholds to model probabilities."""
    probabilities = np.asarray(probabilities)
    group = np.asarray(group)
    thresholds = np.where(group == 0, policy.threshold_group_0, policy.threshold_group_1)
    return (probabilities >= thresholds).astype(int)


def find_fair_threshold_policy(
    probabilities,
    y_true,
    group,
    candidate_thresholds=None,
    max_accuracy_drop: float = 0.04,
    fairness_weight: float = 0.65,
) -> tuple[ThresholdPolicy, dict]:
    """Search for a threshold policy that balances accuracy and fairness.

    The baseline uses one threshold for everyone. This post-processing method
    searches over two thresholds and prefers policies with lower demographic
    parity and equal opportunity gaps while keeping accuracy close to the
    baseline. It is intentionally simple and transparent.
    """
    if candidate_thresholds is None:
        candidate_thresholds = np.arange(0.30, 0.71, 0.02)

    probabilities = np.asarray(probabilities)
    y_true = np.asarray(y_true)
    group = np.asarray(group)

    baseline_predictions = (probabilities >= 0.50).astype(int)
    baseline_accuracy = accuracy_score(y_true, baseline_predictions)

    best_policy = ThresholdPolicy(0.50, 0.50)
    best_metrics = evaluate_predictions(y_true, baseline_predictions, group)
    best_score = float("inf")

    for t0, t1 in itertools.product(candidate_thresholds, repeat=2):
        policy = ThresholdPolicy(float(t0), float(t1))
        predictions = predict_with_group_thresholds(probabilities, group, policy)
        metrics = evaluate_predictions(y_true, predictions, group)
        accuracy_drop = baseline_accuracy - metrics["accuracy"]

        if accuracy_drop > max_accuracy_drop:
            continue

        fairness_penalty = (
            metrics["demographic_parity_gap"] + metrics["equal_opportunity_gap"]
        ) / 2
        performance_penalty = max(0.0, accuracy_drop)
        score = fairness_weight * fairness_penalty + (1 - fairness_weight) * performance_penalty

        if score < best_score:
            best_score = score
            best_policy = policy
            best_metrics = metrics

    return best_policy, best_metrics
