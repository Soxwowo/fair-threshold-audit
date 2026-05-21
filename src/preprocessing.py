"""Preprocessing utilities for model training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "income",
    "debt_ratio",
    "employment_years",
    "prior_defaults",
    "requested_amount",
    "digital_access_score",
]
PROTECTED_COLUMN = "group"
TARGET_COLUMN = "repaid"


@dataclass
class SplitData:
    """Container for train/test data and fitted scaler."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    group_train: pd.Series
    group_test: pd.Series
    scaler: StandardScaler


def make_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.30,
    random_state: int = 42,
) -> SplitData:
    """Split the dataset and standardize feature columns."""
    required = set(FEATURE_COLUMNS + [PROTECTED_COLUMN, TARGET_COLUMN])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    group = df[PROTECTED_COLUMN]

    x_train, x_test, y_train, y_test, group_train, group_test = train_test_split(
        x,
        y,
        group,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    x_train_scaled = pd.DataFrame(
        scaler.fit_transform(x_train), columns=FEATURE_COLUMNS, index=x_train.index
    )
    x_test_scaled = pd.DataFrame(
        scaler.transform(x_test), columns=FEATURE_COLUMNS, index=x_test.index
    )

    return SplitData(
        x_train=x_train_scaled,
        x_test=x_test_scaled,
        y_train=y_train,
        y_test=y_test,
        group_train=group_train,
        group_test=group_test,
        scaler=scaler,
    )
