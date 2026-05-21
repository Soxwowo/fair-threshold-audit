"""Basic tests for the fairness audit prototype."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline import predict_with_global_threshold, train_baseline_model
from src.data_generator import generate_synthetic_credit_data
from src.evaluation import evaluate_predictions
from src.model import find_fair_threshold_policy
from src.preprocessing import make_train_test_split


def test_data_generator_has_expected_columns():
    df = generate_synthetic_credit_data(n_samples=100, random_state=1)
    expected = {
        "income",
        "debt_ratio",
        "employment_years",
        "prior_defaults",
        "requested_amount",
        "digital_access_score",
        "group",
        "repaid",
    }
    assert expected.issubset(df.columns)
    assert len(df) == 100


def test_experiment_components_run_end_to_end():
    df = generate_synthetic_credit_data(n_samples=400, random_state=2)
    split = make_train_test_split(df, random_state=2)
    model = train_baseline_model(split.x_train, split.y_train)
    pred, probs = predict_with_global_threshold(model, split.x_test)
    metrics = evaluate_predictions(split.y_test, pred, split.group_test)
    policy, fair_metrics = find_fair_threshold_policy(probs, split.y_test, split.group_test)

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= fair_metrics["demographic_parity_gap"] <= 1.0
    assert 0.30 <= policy.threshold_group_0 <= 0.70
    assert 0.30 <= policy.threshold_group_1 <= 0.70
