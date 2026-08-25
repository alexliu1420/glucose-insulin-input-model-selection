"""Local sensitivity and Fisher diagnostics used for P1 pipeline qualification."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .model import FREE_PARAMETERS, InsulinInput, predict_glucose


def local_sensitivity(
    theta: Sequence[float],
    t: Sequence[float],
    insulin: InsulinInput,
    *,
    Gb: float,
    Ib: float,
    free: Sequence[str] = FREE_PARAMETERS,
    relative_step: float = 1e-4,
    log_parameters: bool = True,
) -> np.ndarray:
    """Compute central finite-difference output sensitivities.

    With ``log_parameters=True``, columns are ``dG/dlog(theta_j)`` and are comparable
    across parameters with different physical units.
    """

    values = np.asarray(theta, dtype=float)
    if values.ndim != 1 or values.size != len(free) or np.any(values <= 0):
        raise ValueError("theta must contain one positive value per free parameter")
    if not np.isfinite(relative_step) or relative_step <= 0:
        raise ValueError("relative_step must be finite and positive")

    sensitivity = np.empty((len(t), values.size), dtype=float)
    for index, value in enumerate(values):
        lower = values.copy()
        upper = values.copy()
        if log_parameters:
            lower[index] = value * np.exp(-relative_step)
            upper[index] = value * np.exp(relative_step)
            denominator = 2.0 * relative_step
        else:
            step = relative_step * value
            lower[index] = value - step
            upper[index] = value + step
            denominator = 2.0 * step
        glucose_lower = predict_glucose(lower, t, insulin, Gb=Gb, Ib=Ib, free=free)
        glucose_upper = predict_glucose(upper, t, insulin, Gb=Gb, Ib=Ib, free=free)
        sensitivity[:, index] = (glucose_upper - glucose_lower) / denominator
    return sensitivity


def fisher_and_covariance(
    sensitivity: np.ndarray, sigma: float | Sequence[float]
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Return Fisher matrix, pseudoinverse covariance, condition number, and correlation."""

    matrix = np.asarray(sensitivity, dtype=float)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
        raise ValueError("sensitivity must be a finite two-dimensional matrix")
    scale = np.asarray(sigma, dtype=float)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("sigma must be finite and positive")
    if scale.ndim == 0:
        weighted = matrix / float(scale)
    elif scale.shape == (matrix.shape[0],):
        weighted = matrix / scale[:, None]
    else:
        raise ValueError("sigma must be scalar or have one value per observation")

    fisher = weighted.T @ weighted
    condition_number = float(np.linalg.cond(fisher))
    covariance = np.linalg.pinv(fisher, hermitian=True)
    standard_deviation = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    denominator = np.outer(standard_deviation, standard_deviation)
    correlation = np.divide(
        covariance,
        denominator,
        out=np.zeros_like(covariance),
        where=denominator > 0,
    )
    return fisher, covariance, condition_number, correlation
