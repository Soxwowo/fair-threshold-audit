# Fair Threshold Audit

## Project overview

`fair-threshold-audit` is a small Responsible AI and Fairness research prototype. It studies whether a simple predictive model can create unequal group-level outcomes even when the protected attribute is not used as a training feature. The repository implements a reproducible experiment using synthetic credit-like decision data, a baseline classifier, a fairness-aware post-processing method, evaluation metrics, and visual outputs.

This is not a production system. It is a transparent research prototype for demonstrating how fairness questions can be translated into a runnable technical workflow.

## Research problem

The narrow research problem is:

> How can a lightweight post-processing threshold adjustment reduce group-level disparity in a binary decision model while keeping predictive performance close to a baseline model?

The prototype compares:

1. **Baseline method:** Logistic regression with one global decision threshold.
2. **Improved method:** Logistic regression probabilities with group-specific threshold search constrained by a maximum acceptable accuracy drop.

## Why the topic matters

Responsible AI research often requires more than training a model. It requires evaluating whether model outputs differ meaningfully across groups, choosing metrics that match the decision context, and documenting trade-offs. This project focuses on a small but important part of that workflow: fairness auditing and mitigation for binary classification decisions.

## Repository structure

```text
fair-threshold-audit/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Quick start

Run the full experiment from the repository root:

```bash
python experiments/run_experiment.py
```

Run the basic tests:

```bash
pytest
```

## Methodology summary

The experiment follows five steps:

1. Generate a synthetic dataset with financial features, one abstract protected group column, and a repayment label.
2. Split the data into train and test sets and standardize numerical features.
3. Train a logistic regression classifier without using the protected group as a model feature.
4. Evaluate the baseline using predictive metrics and fairness metrics.
5. Search for group-specific thresholds that reduce fairness gaps while limiting accuracy loss.

Fairness is evaluated using:

- **Demographic parity gap:** absolute difference in positive prediction rates between groups.
- **Equal opportunity gap:** absolute difference in true positive rates between groups.

Predictive performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1 score

## Example output

After running the experiment, the console prints a summary similar to:

```text
Responsible AI Fairness Audit Prototype
==============================================

Threshold policy:
{'threshold_group_0': 0.52, 'threshold_group_1': 0.46}

Metrics summary:
                    method  accuracy  precision  recall     f1  demographic_parity_gap  equal_opportunity_gap
 baseline_global_threshold    0.71       0.73    0.82   0.77                     0.12                   0.10
 fairness_aware_thresholds    0.69       0.72    0.81   0.76                     0.04                   0.05
```

Exact values may vary slightly depending on library versions, but the random seed makes the run reproducible in normal use.

The script also creates:

```text
outputs/metrics_summary.csv
outputs/group_rates_baseline.csv
outputs/group_rates_fairness_aware.csv
outputs/metric_comparison.png
outputs/group_selection_rates.png
```

## Limitations

- The dataset is synthetic and should not be interpreted as evidence about any real population.
- The protected attribute is abstract and only used for fairness auditing and post-processing.
- The improved method uses a simple threshold search, not a full fairness optimization framework.
- The project focuses on two group-level fairness metrics and does not cover all fairness definitions.
- Fairness improvements may involve trade-offs with predictive performance.

See `docs/limitations.md` for more detail.

## Future work

Possible extensions include:

- Compare additional mitigation strategies, such as reweighting or constrained optimization.
- Add uncertainty intervals for fairness metrics.
- Evaluate robustness under different synthetic data-generating assumptions.
- Extend the audit to intersectional groups.
- Add a small report generator for experiment summaries.

## Disclaimer

This repository is a research prototype. It is designed for learning, experimentation, and demonstration of implementation ability in Responsible AI and Fairness. It is not intended for deployment in real credit, hiring, public service, or other high-stakes decision systems.
