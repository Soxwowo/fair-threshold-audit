# Limitations

## Synthetic data

The dataset is synthetic. It is useful for a controlled experiment but cannot support claims about real applicants, institutions, or social groups. Any real-world use would require domain review, data governance, legal review, and stakeholder evaluation.

## Simplified protected group structure

The prototype uses one binary abstract group variable. Real fairness audits may involve multiple protected attributes, intersectional groups, missing group labels, or proxy variables.

## Limited fairness definitions

The project evaluates demographic parity gap and equal opportunity gap. These metrics are useful but incomplete. Different contexts may require calibration, false positive rate parity, predictive parity, individual fairness, counterfactual fairness, or other measures.

## Threshold post-processing trade-offs

Group-specific thresholds can reduce some group-level disparities, but they may create other concerns. Threshold policies must be interpreted carefully, especially in high-stakes decision settings. The method should not be treated as a universal fairness solution.

## No deployment claims

This repository does not include production monitoring, security controls, model governance workflows, user interfaces, or integration with real decision systems. It is only a research prototype.
