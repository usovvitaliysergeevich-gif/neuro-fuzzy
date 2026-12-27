"""CSV loading, deterministic dataset splitting, and feature scaling.

The scaler must be fitted on the training partition only. Apply the resulting
transformation to validation/test data to avoid information leakage.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class CSVDataSet:
    """Numeric features/targets loaded from a CSV file."""

    X: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.X.ndim != 2 or self.y.ndim != 2:
            raise ValueError("X and y must be two-dimensional arrays")
        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError("X and y must contain the same number of rows")


def load_csv_dataset(
    path: str | Path,
    *,
    target_columns: Sequence[str],
    feature_columns: Sequence[str] | None = None,
    delimiter: str = ",",
    encoding: str = "utf-8-sig",
) -> CSVDataSet:
    """Load selected numeric columns from a CSV file with a header row.

    Empty cells, non-numeric values, NaN and infinity are rejected with a
    row/column-specific error instead of being silently dropped or imputed.
    """
    path = Path(path)
    if not target_columns:
        raise ValueError("target_columns must contain at least one column name")
    if delimiter == "":
        raise ValueError("delimiter must not be empty")

    with path.open("r", newline="", encoding=encoding) as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError("CSV file must contain a header row")
        headers = [name.strip() if name is not None else "" for name in reader.fieldnames]
        if any(not name for name in headers):
            raise ValueError("CSV header contains an empty column name")
        if len(set(headers)) != len(headers):
            raise ValueError("CSV header contains duplicate column names")

        targets = tuple(target_columns)
        features = tuple(feature_columns) if feature_columns is not None else tuple(
            name for name in headers if name not in targets
        )
        if not features:
            raise ValueError("feature_columns must contain at least one column name")
        if len(set(features)) != len(features) or len(set(targets)) != len(targets):
            raise ValueError("feature and target column lists must not contain duplicates")
        missing = [name for name in (*features, *targets) if name not in headers]
        if missing:
            raise ValueError(f"CSV columns not found: {missing}")
        overlap = set(features).intersection(targets)
        if overlap:
            raise ValueError(f"feature and target columns overlap: {sorted(overlap)}")

        x_rows: list[list[float]] = []
        y_rows: list[list[float]] = []
        for row_number, raw_row in enumerate(reader, start=2):
            if None in raw_row:
                raise ValueError(f"CSV row {row_number} has more fields than the header")
            row_values = list(raw_row.values())
            if len(row_values) != len(headers):
                raise ValueError(f"CSV row {row_number} has fewer fields than the header")
            row = dict(zip(headers, row_values))
            x_values: list[float] = []
            y_values: list[float] = []
            for name in features:
                raw = row.get(name)
                try:
                    value = float(raw) if raw is not None else float("nan")
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid numeric value at row {row_number}, column '{name}': {raw!r}"
                    ) from exc
                if not np.isfinite(value):
                    raise ValueError(
                        f"Non-finite or empty value at row {row_number}, column '{name}'"
                    )
                x_values.append(value)
            for name in targets:
                raw = row.get(name)
                try:
                    value = float(raw) if raw is not None else float("nan")
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid numeric value at row {row_number}, column '{name}': {raw!r}"
                    ) from exc
                if not np.isfinite(value):
                    raise ValueError(
                        f"Non-finite or empty value at row {row_number}, column '{name}'"
                    )
                y_values.append(value)
            x_rows.append(x_values)
            y_rows.append(y_values)

    if not x_rows:
        raise ValueError("CSV file contains no data rows")
    return CSVDataSet(
        X=np.asarray(x_rows, dtype=float),
        y=np.asarray(y_rows, dtype=float),
        feature_names=features,
        target_names=targets,
    )


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_state: int = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Shuffle and split paired rows into train/validation/test partitions."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim not in (1, 2):
        raise ValueError("X must be 2D and y must be 1D or 2D")
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must contain the same number of rows")
    if X.shape[0] < 3:
        raise ValueError("at least 3 rows are required for train/validation/test")
    fractions = np.asarray([train_fraction, validation_fraction, test_fraction], dtype=float)
    if not np.all(np.isfinite(fractions)) or np.any(fractions <= 0):
        raise ValueError("split fractions must be finite and positive")
    if not np.isclose(fractions.sum(), 1.0, atol=1e-8):
        raise ValueError("split fractions must sum to 1.0")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must contain only finite values")

    n = X.shape[0]
    counts = np.floor(fractions * n).astype(int)
    counts[0] += n - int(counts.sum())
    # Guarantee at least one row in every partition.
    if np.any(counts == 0):
        raise ValueError("dataset is too small for the requested split fractions")
    indices = np.random.default_rng(random_state).permutation(n)
    a, b = counts[0], counts[0] + counts[1]
    partitions = {
        "train": indices[:a],
        "validation": indices[a:b],
        "test": indices[b:],
    }
    return {name: (X[idx], y[idx]) for name, idx in partitions.items()}


class StandardScaler:
    """Column-wise standardization with statistics learned from training data."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array")
        if not np.all(np.isfinite(values)):
            raise ValueError("X must contain only finite values")
        mean = np.mean(values, axis=0)
        scale = np.std(values, axis=0)
        scale[scale == 0.0] = 1.0
        self.mean_ = mean
        self.scale_ = scale
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform")
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.mean_.shape[0]:
            raise ValueError(f"X must have {self.mean_.shape[0]} feature columns")
        if not np.all(np.isfinite(values)):
            raise ValueError("X must contain only finite values")
        return (values - self.mean_) / self.scale_

    @classmethod
    def from_parameters(cls, mean: np.ndarray, scale: np.ndarray) -> "StandardScaler":
        """Restore a fitted scaler from persisted mean/scale arrays."""
        mean_values = np.asarray(mean, dtype=float)
        scale_values = np.asarray(scale, dtype=float)
        if mean_values.ndim != 1 or scale_values.shape != mean_values.shape:
            raise ValueError("mean and scale must be 1D arrays of the same shape")
        if mean_values.size == 0 or not np.all(np.isfinite(mean_values)):
            raise ValueError("mean must be a non-empty finite array")
        if not np.all(np.isfinite(scale_values)) or np.any(scale_values <= 0):
            raise ValueError("scale must contain only finite positive values")
        scaler = cls()
        scaler.mean_ = mean_values.copy()
        scaler.scale_ = scale_values.copy()
        return scaler

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
