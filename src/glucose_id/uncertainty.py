"""Local uncertainty baselines for P1 qualification.

These intervals use a quadratic approximation around one optimum. They are not substitutes for
profile likelihood or posterior geometry in scientifically consequential studies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .estimation import FitResult
from .identifiability import fisher_and_covariance, local_sensitivity
from .input_estimation import JointFitResult
from .model import FREE_PARAMETERS, InsulinInput, predict_glucose
from .synthetic import ErrorModel


@dataclass(frozen=True)
class LocalUncertainty:
    covariance_log: np.ndarray
    correlation_log: np.ndarray
    intervals: dict[str, tuple[float, float]]
    confidence_level: float
    fisher_condition_number: float


@dataclass(frozen=True)
class GlucoseConfidenceBand:
    predicted: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    confidence_level: float


def local_log_wald_intervals(
    fit: FitResult,
    t: Sequence[float],
    insulin: InsulinInput,
    *,
    Gb: float,
    Ib: float,
    error_model: ErrorModel,
    error_scale: float,
    confidence_level: float = 0.95,
) -> LocalUncertainty:
    """Propagate a known observation scale through the local log-parameter Fisher matrix."""

    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")
    if error_model == "none":
        raise ValueError("intervals require a stochastic observation model")

    sensitivity = local_sensitivity(
        fit.theta,
        t,
        insulin,
        Gb=Gb,
        Ib=Ib,
        free=fit.free,
        log_parameters=True,
    )
    if error_model == "lognormal":
        residual_sensitivity = sensitivity / fit.glucose_predicted[:, None]
    else:
        residual_sensitivity = sensitivity
    _, covariance, condition_number, correlation = fisher_and_covariance(
        residual_sensitivity, error_scale
    )
    critical = float(norm.ppf(0.5 + confidence_level / 2.0))
    intervals: dict[str, tuple[float, float]] = {}
    for index, name in enumerate(fit.free):
        half_width = critical * np.sqrt(max(covariance[index, index], 0.0))
        intervals[name] = (
            float(fit.theta[index] * np.exp(-half_width)),
            float(fit.theta[index] * np.exp(half_width)),
        )

    si_gradient = np.zeros(len(fit.free))
    if "SI" in fit.free:
        si_gradient[fit.free.index("SI")] = 1.0
    else:
        si_gradient[fit.free.index("p3")] = 1.0
        si_gradient[fit.free.index("p2")] = -1.0
    si_variance = float(si_gradient @ covariance @ si_gradient)
    si_half_width = critical * np.sqrt(max(si_variance, 0.0))
    intervals["SI"] = (
        float(fit.SI * np.exp(-si_half_width)),
        float(fit.SI * np.exp(si_half_width)),
    )

    if "p3" not in intervals:
        p3_gradient = np.zeros(len(fit.free))
        p3_gradient[fit.free.index("p2")] = 1.0
        p3_gradient[fit.free.index("SI")] = 1.0
        p3_variance = float(p3_gradient @ covariance @ p3_gradient)
        p3_half_width = critical * np.sqrt(max(p3_variance, 0.0))
        intervals["p3"] = (
            float(fit.p3 * np.exp(-p3_half_width)),
            float(fit.p3 * np.exp(p3_half_width)),
        )

    return LocalUncertainty(
        covariance_log=covariance,
        correlation_log=correlation,
        intervals=intervals,
        confidence_level=confidence_level,
        fisher_condition_number=condition_number,
    )


def joint_log_wald_intervals(
    fit: JointFitResult, *, confidence_level: float = 0.95
) -> dict[str, tuple[float, float]]:
    """Return physiology and derived-``SI`` intervals from the full joint covariance."""

    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")
    critical = float(norm.ppf(0.5 + confidence_level / 2.0))
    intervals: dict[str, tuple[float, float]] = {}
    for index, name in enumerate(FREE_PARAMETERS):
        half_width = critical * np.sqrt(max(fit.covariance_log[index, index], 0.0))
        intervals[name] = (
            float(fit.theta[index] * np.exp(-half_width)),
            float(fit.theta[index] * np.exp(half_width)),
        )
    si_gradient = np.zeros(len(fit.free))
    si_gradient[fit.free.index("p3")] = 1.0
    si_gradient[fit.free.index("p2")] = -1.0
    si_variance = float(si_gradient @ fit.covariance_log @ si_gradient)
    half_width = critical * np.sqrt(max(si_variance, 0.0))
    intervals["SI"] = (
        float(fit.SI * np.exp(-half_width)),
        float(fit.SI * np.exp(half_width)),
    )
    return intervals


def latent_glucose_confidence_band(
    theta: Sequence[float],
    covariance_log: np.ndarray,
    t: Sequence[float],
    insulin: InsulinInput,
    *,
    Gb: float,
    Ib: float,
    confidence_level: float = 0.95,
) -> GlucoseConfidenceBand:
    """Propagate physiological parameter covariance to a latent glucose trajectory."""

    values = np.asarray(theta, dtype=float)
    covariance = np.asarray(covariance_log, dtype=float)
    if values.shape != (4,) or covariance.shape != (4, 4):
        raise ValueError("theta and covariance_log must have shapes (4,) and (4, 4)")
    if np.any(values <= 0) or not np.all(np.isfinite(covariance)):
        raise ValueError("theta must be positive and covariance_log finite")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")

    predicted = predict_glucose(values, t, insulin, Gb=Gb, Ib=Ib)
    sensitivity = local_sensitivity(
        values,
        t,
        insulin,
        Gb=Gb,
        Ib=Ib,
        log_parameters=True,
    )
    log_sensitivity = sensitivity / predicted[:, None]
    log_variance = np.einsum("ij,jk,ik->i", log_sensitivity, covariance, log_sensitivity)
    critical = float(norm.ppf(0.5 + confidence_level / 2.0))
    half_width = critical * np.sqrt(np.clip(log_variance, 0.0, None))
    return GlucoseConfidenceBand(
        predicted=predicted,
        lower=predicted * np.exp(-half_width),
        upper=predicted * np.exp(half_width),
        confidence_level=confidence_level,
    )
