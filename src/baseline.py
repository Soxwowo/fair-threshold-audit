"""Baseline classifier for the fairness audit prototype."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression


def train_baseline_model(x_train, y_train) -> LogisticRegression:
    """Train a logistic regression model with a single global threshold.

    The protected group attribute is deliberately excluded from training
    features. The fairness audit still evaluates group-level outcomes.
    """
    model = LogisticRegression(max_iter=1000, solver="lbfgs")
    model.fit(x_train, y_train)
    return model


def predict_with_global_threshold(model, x_test, threshold: float = 0.50):
    """Return predicted labels and repayment probabilities."""
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return predictions, probabilities
