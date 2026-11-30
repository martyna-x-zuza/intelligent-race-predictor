"""Regression metrics.

The median absolute percentage error is reported next to the mean: a few badly predicted
races pull the mean far above the typical error.
"""

from dataclasses import dataclass

import numpy as np

from race_predictor.exceptions import DataValidationError
from race_predictor.features import FloatArray


@dataclass(frozen=True)
class Metrics:
    """Regression metrics of a prediction.

    Attributes:
        mae: Mean absolute error.
        rmse: Root mean squared error.
        nrmse_pct: RMSE as a percentage of the range of the true values.
        mape_pct: Mean absolute percentage error.
        median_ape_pct: Median absolute percentage error.
    """

    mae: float
    rmse: float
    nrmse_pct: float
    mape_pct: float
    median_ape_pct: float


def evaluate(actual: FloatArray, predicted: FloatArray) -> Metrics:
    """Compute the regression metrics of a prediction.

    Args:
        actual: True values; all must be positive.
        predicted: Predicted values, same shape as ``actual``.

    Returns:
        The metrics of ``predicted`` against ``actual``.

    Raises:
        DataValidationError: If the arrays are empty, differ in shape or ``actual`` has a
            non-positive value (percentage errors are then undefined).
    """
    true, pred = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if true.shape != pred.shape or true.size == 0:
        raise DataValidationError(f"cannot compare shapes {true.shape} and {pred.shape}")
    if (true <= 0).any():
        raise DataValidationError("true values must be positive")
    error = pred - true
    rmse = float(np.sqrt(np.mean(error**2)))
    span = float(true.max() - true.min()) or 1.0
    ape = np.abs(error) / true
    return Metrics(
        mae=float(np.mean(np.abs(error))),
        rmse=rmse,
        nrmse_pct=100 * rmse / span,
        mape_pct=float(100 * np.mean(ape)),
        median_ape_pct=float(100 * np.median(ape)),
    )
