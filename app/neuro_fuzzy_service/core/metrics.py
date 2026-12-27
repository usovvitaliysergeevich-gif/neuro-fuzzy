"""Regression metrics for evaluating neuro-fuzzy models.

All functions accept arrays shaped (n_samples,) or (n_samples, n_outputs).
For multi-output data, metrics aggregate all elements except R2, which
computes one score per output and returns their arithmetic mean.
"""
from __future__ import annotations

import numpy as np


def _validated_arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)

    if true.ndim == 1:
        true = true.reshape(-1, 1)
    if pred.ndim == 1:
        pred = pred.reshape(-1, 1)

    if true.ndim != 2 or pred.ndim != 2:
        raise ValueError("y_true and y_pred must be 1D or 2D arrays")
    if true.shape != pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape; "
            f"got {true.shape} and {pred.shape}"
        )
    if true.shape[0] == 0 or true.shape[1] == 0:
        raise ValueError("y_true and y_pred must not be empty")
    if not np.all(np.isfinite(true)) or not np.all(np.isfinite(pred)):
        raise ValueError("y_true and y_pred must contain only finite values")

    return true, pred


def mse(y_true, y_pred) -> float:
    """Mean squared error."""
    true, pred = _validated_arrays(y_true, y_pred)
    return float(np.mean((true - pred) ** 2))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error, in the same units as the target."""
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true, y_pred) -> float:
    """Mean absolute error."""
    true, pred = _validated_arrays(y_true, y_pred)
    return float(np.mean(np.abs(true - pred)))


def r2_score(y_true, y_pred) -> float:
    """Coefficient of determination; constant targets use finite convention.

    Returns 1.0 for a perfect prediction of a constant target and 0.0 for
    an imperfect prediction of a constant target. Negative scores are valid
    and mean that the model is worse than predicting the target mean.
    """
    true, pred = _validated_arrays(y_true, y_pred)
    numerator = np.sum((true - pred) ** 2, axis=0)
    centered = true - np.mean(true, axis=0, keepdims=True)
    denominator = np.sum(centered ** 2, axis=0)

    scores = np.empty(true.shape[1], dtype=float)
    non_constant = denominator > 0
    scores[non_constant] = 1.0 - numerator[non_constant] / denominator[non_constant]
    scores[~non_constant] = (numerator[~non_constant] == 0).astype(float)
    return float(np.mean(scores))
