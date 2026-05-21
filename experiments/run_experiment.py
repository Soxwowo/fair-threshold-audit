"""Run the complete reproducible Responsible AI fairness experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running this file directly from the repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline import predict_with_global_threshold, train_baseline_model
from src.data_generator import generate_synthetic_credit_data
from src.evaluation import evaluate_predictions, group_rates, metrics_to_frame
from src.model import find_fair_threshold_policy, predict_with_group_thresholds
from src.preprocessing import make_train_test_split
from src.visualization import plot_group_selection_rates, plot_metric_comparison


def main() -> None:
    output_dir = REPO_ROOT / "outputs"
    data_dir = REPO_ROOT / "data"
    output_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)

    df = generate_synthetic_credit_data(
        n_samples=3000,
        random_state=42,
        output_path=data_dir / "synthetic_credit.csv",
    )
    split = make_train_test_split(df, test_size=0.30, random_state=42)

    model = train_baseline_model(split.x_train, split.y_train)
    baseline_pred, probabilities = predict_with_global_threshold(model, split.x_test, threshold=0.50)
    baseline_metrics = evaluate_predictions(split.y_test, baseline_pred, split.group_test)
    baseline_group_rates = group_rates(split.y_test, baseline_pred, split.group_test)

    fair_policy, fair_metrics = find_fair_threshold_policy(
        probabilities=probabilities,
        y_true=split.y_test,
        group=split.group_test,
        max_accuracy_drop=0.04,
    )
    fair_pred = predict_with_group_thresholds(probabilities, split.group_test, fair_policy)
    fair_group_rates = group_rates(split.y_test, fair_pred, split.group_test)

    results = {
        "baseline_global_threshold": baseline_metrics,
        "fairness_aware_thresholds": fair_metrics,
    }
    metrics_df = metrics_to_frame(results)
    metrics_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    baseline_group_rates.to_csv(output_dir / "group_rates_baseline.csv", index=False)
    fair_group_rates.to_csv(output_dir / "group_rates_fairness_aware.csv", index=False)

    plot_metric_comparison(metrics_df, output_dir / "metric_comparison.png")
    plot_group_selection_rates(
        {
            "baseline": baseline_group_rates,
            "fairness_aware": fair_group_rates,
        },
        output_dir / "group_selection_rates.png",
    )

    print("\nResponsible AI Fairness Audit Prototype")
    print("=" * 46)
    print("\nThreshold policy:")
    print(fair_policy.as_dict())
    print("\nMetrics summary:")
    print(metrics_df.round(4).to_string(index=False))
    print("\nOutputs saved to:", output_dir)


if __name__ == "__main__":
    main()
