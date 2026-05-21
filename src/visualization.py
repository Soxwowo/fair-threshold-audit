"""Visualization utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> None:
    """Save a bar chart comparing baseline and fairness-aware metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = metrics_df.set_index("method")[[
        "accuracy",
        "f1",
        "demographic_parity_gap",
        "equal_opportunity_gap",
    ]]
    ax = plot_df.plot(kind="bar", figsize=(9, 5), rot=0)
    ax.set_title("Predictive Performance and Fairness Metrics")
    ax.set_ylabel("Score / Gap")
    ax.set_ylim(0, 1)
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_group_selection_rates(group_rate_tables: dict[str, pd.DataFrame], output_path: str | Path) -> None:
    """Save a comparison chart of selection rates by group."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for method, table in group_rate_tables.items():
        for _, row in table.iterrows():
            rows.append({"method": method, "group": f"group_{int(row['group'])}", "selection_rate": row["selection_rate"]})
    plot_df = pd.DataFrame(rows).pivot(index="method", columns="group", values="selection_rate")

    ax = plot_df.plot(kind="bar", figsize=(7, 4), rot=0)
    ax.set_title("Selection Rates by Abstract Group")
    ax.set_ylabel("Selection rate")
    ax.set_ylim(0, 1)
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
