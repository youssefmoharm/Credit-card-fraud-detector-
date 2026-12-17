"""Loading, validating and generating transaction data."""
from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

KAGGLE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]


class DatasetError(ValueError):
    """Raised when an uploaded dataset cannot be used for training."""


@dataclass(frozen=True)
class DatasetSummary:
    rows: int
    features: list[str]
    target: str
    fraud_count: int
    legit_count: int
    dropped_rows: int
    dropped_columns: list[str]

    @property
    def fraud_rate(self) -> float:
        return self.fraud_count / self.rows if self.rows else 0.0


def load_table(file: BinaryIO, filename: str) -> pd.DataFrame:
    name = filename.lower()
    try:
        if name.endswith(".csv"):
            return pd.read_csv(file)
        if name.endswith((".xls", ".xlsx")):
            return pd.read_excel(file)
    except Exception as exc:  # pandas raises many parser-specific errors
        raise DatasetError(f"Could not read {filename}: {exc}") from exc
    raise DatasetError("Upload a .csv, .xls or .xlsx file")


def validate_dataset(df: pd.DataFrame, target: str, min_per_class: int = 10) -> tuple[pd.DataFrame, DatasetSummary]:
    """Return a clean numeric frame ready for training, or raise DatasetError.

    - drops rows with missing values and exact duplicates
    - drops non-numeric feature columns (reported back to the user)
    - requires a binary 0/1 target with enough examples of each class
    """
    if target not in df.columns:
        raise DatasetError(f"Target column '{target}' not found")
    before = len(df)
    df = df.dropna().drop_duplicates()

    y = df[target]
    values = set(pd.unique(y))
    if not values <= {0, 1, True, False}:
        raise DatasetError(f"Target column '{target}' must contain only 0 (legitimate) and 1 (fraud)")

    features = df.drop(columns=[target])
    numeric = features.select_dtypes(include=[np.number, "bool"])
    dropped_cols = [c for c in features.columns if c not in numeric.columns]
    if numeric.shape[1] == 0:
        raise DatasetError("No numeric feature columns found")

    y = y.astype(int)
    fraud, legit = int(y.sum()), int((y == 0).sum())
    if min(fraud, legit) < min_per_class:
        raise DatasetError(
            f"Need at least {min_per_class} rows of each class to train and test (found {fraud} fraud, {legit} legitimate)"
        )

    clean = numeric.astype(float).assign(**{target: y})
    summary = DatasetSummary(
        rows=len(clean),
        features=list(numeric.columns),
        target=target,
        fraud_count=fraud,
        legit_count=legit,
        dropped_rows=before - len(clean),
        dropped_columns=dropped_cols,
    )
    return clean, summary


def make_synthetic_transactions(
    n_rows: int = 20_000, fraud_rate: float = 0.005, seed: int = 42, class_sep: float = 1.2
) -> pd.DataFrame:
    """Synthetic data with the same schema as the Kaggle ULB credit card dataset.

    V1..V28 stand in for the PCA components of the real data; Time and Amount
    are drawn from plausible distributions. Fraud is rare (default 0.5%), which
    keeps the class-imbalance problem realistic. ``class_sep`` controls how
    separable fraud is (higher is easier). It is NOT real transaction data.
    """
    rng = np.random.default_rng(seed)
    X, y = make_classification(
        n_samples=n_rows,
        n_features=28,
        n_informative=10,
        n_redundant=6,
        n_clusters_per_class=2,
        weights=[1 - fraud_rate],
        flip_y=0.001,
        class_sep=class_sep,
        random_state=seed,
    )
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n_rows)).round())
    amount = rng.lognormal(mean=3.2, sigma=1.3, size=n_rows)
    amount[y == 1] *= rng.uniform(0.3, 2.5, size=int(y.sum()))
    df["Amount"] = amount.round(2)
    df["Class"] = y
    return df[KAGGLE_COLUMNS]
