"""Synthetic data generator for a small Responsible AI fairness audit.

The data is intentionally synthetic. It mimics a simple decision-support
setting where an automated model predicts whether an applicant is likely to
repay a small loan. The protected attribute is included only for fairness
auditing and mitigation experiments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def generate_synthetic_credit_data(
    n_samples: int = 3000,
    random_state: int = 42,
    output_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Generate a synthetic credit-like dataset with a measurable fairness issue.

    Parameters
    ----------
    n_samples:
        Number of rows to create.
    random_state:
        Random seed for reproducibility.
    output_path:
        Optional CSV path. If provided, the dataset is saved to disk.

    Returns
    -------
    pandas.DataFrame
        Synthetic dataset with features, a protected group column, and label.
    """
    rng = np.random.default_rng(random_state)

    # group=0 and group=1 are abstract groups. They do not represent any
    # specific real-world population.
    group = rng.binomial(1, 0.45, n_samples)

    income = rng.normal(58_000 - 6_000 * group, 15_000, n_samples).clip(18_000, 130_000)
    debt_ratio = rng.beta(2.0 + 0.4 * group, 5.0, n_samples).clip(0.02, 0.95)
    employment_years = rng.gamma(3.2 - 0.4 * group, 2.0, n_samples).clip(0, 25)
    prior_defaults = rng.poisson(0.22 + 0.16 * group, n_samples).clip(0, 4)
    requested_amount = rng.normal(11_000 + 1_200 * group, 3_200, n_samples).clip(1_000, 25_000)
    digital_access_score = rng.normal(0.70 - 0.08 * group, 0.14, n_samples).clip(0.10, 1.00)

    # Outcome process: repayment likelihood depends on financial variables.
    # A mild group effect is included to simulate historical inequity or
    # unmeasured structural differences in the data-generating process.
    logit = (
        -1.25
        + 0.000035 * income
        - 2.7 * debt_ratio
        + 0.085 * employment_years
        - 0.85 * prior_defaults
        - 0.000035 * requested_amount
        + 1.25 * digital_access_score
        - 0.22 * group
        + rng.normal(0, 0.45, n_samples)
    )
    repayment_probability = 1 / (1 + np.exp(-logit))
    repaid = rng.binomial(1, repayment_probability)

    df = pd.DataFrame(
        {
            "income": income.round(2),
            "debt_ratio": debt_ratio.round(4),
            "employment_years": employment_years.round(2),
            "prior_defaults": prior_defaults,
            "requested_amount": requested_amount.round(2),
            "digital_access_score": digital_access_score.round(4),
            "group": group,
            "repaid": repaid,
        }
    )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    generate_synthetic_credit_data(output_path="data/synthetic_credit.csv")
    print("Saved data/synthetic_credit.csv")
