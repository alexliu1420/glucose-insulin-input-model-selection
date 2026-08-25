"""Diagnostics and operating-characteristic helpers for input-model selection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, norm


@dataclass(frozen=True)
class LackOfFitDecision:
    """One residual lack-of-fit decision with its declared reference distribution."""

    statistic: float
    degrees_of_freedom: int
    p_value: float
    select_flexible: bool


def rigid_input_lack_of_fit(
    residuals: Sequence[float],
    *,
    fitted_parameter_count: int,
    alpha: float,
) -> LackOfFitDecision:
    """Apply the declared approximate chi-square rule to standardized residuals."""

    values = np.asarray(residuals, dtype=float)
    if values.ndim != 1 or values.size == 0 or np.any(~np.isfinite(values)):
        raise ValueError("residuals must be a non-empty finite vector")
    if not isinstance(fitted_parameter_count, int) or fitted_parameter_count < 0:
        raise ValueError("fitted_parameter_count must be a non-negative integer")
    degrees_of_freedom = values.size - fitted_parameter_count
    if degrees_of_freedom <= 0:
        raise ValueError("residual degrees of freedom must be positive")
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    statistic = float(values @ values)
    p_value = float(chi2.sf(statistic, degrees_of_freedom))
    return LackOfFitDecision(
        statistic=statistic,
        degrees_of_freedom=degrees_of_freedom,
        p_value=p_value,
        select_flexible=p_value < alpha,
    )


def wilson_interval(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Return the two-sided Wilson score interval for a binomial rate."""

    if not isinstance(successes, int) or not isinstance(trials, int):
        raise TypeError("successes and trials must be integers")
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("require 0 <= successes <= trials and trials > 0")
    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    z = float(norm.ppf(0.5 + confidence / 2.0))
    proportion = successes / trials
    denominator = 1.0 + z**2 / trials
    center = (proportion + z**2 / (2.0 * trials)) / denominator
    half_width = (
        z
        * np.sqrt(
            proportion * (1.0 - proportion) / trials
            + z**2 / (4.0 * trials**2)
        )
        / denominator
    )
    return float(max(0.0, center - half_width)), float(min(1.0, center + half_width))
