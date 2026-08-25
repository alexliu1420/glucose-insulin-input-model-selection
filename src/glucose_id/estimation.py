"""Bounded log-parameter estimation with an explicit observation model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import differential_evolution, least_squares

from .model import FREE_PARAMETERS, InsulinInput, predict_glucose, validate_time_grid
from .synthetic import ErrorModel


@dataclass(frozen=True)
class FitResult:
    theta: np.ndarray
    free: tuple[str, ...]
    success: bool
    cost: float
    glucose_predicted: np.ndarray
    residuals: np.ndarray
    message: str
    nfev: int

    @property
    def named(self) -> dict[str, float]:
        return dict(zip(self.free, self.theta, strict=True))

    @property
    def SI(self) -> float:
        if "SI" in self.named:
            return self.named["SI"]
        return self.named["p3"] / self.named["p2"]

    @property
    def p3(self) -> float:
        if "p3" in self.named:
            return self.named["p3"]
        return self.named["p2"] * self.named["SI"]


@dataclass(frozen=True)
class MultiStartResult:
    """All local fits and the lowest-cost converged fit from deterministic starts."""

    best: FitResult
    fits: tuple[FitResult, ...]
    initial_points: np.ndarray

    @property
    def convergence_fraction(self) -> float:
        return float(np.mean([fit.success for fit in self.fits]))


def _validate_fit_inputs(
    t: Sequence[float],
    glucose_observed: Sequence[float],
    error_model: ErrorModel,
    error_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    time = validate_time_grid(t)
    observed = np.asarray(glucose_observed, dtype=float)
    if observed.shape != time.shape or not np.all(np.isfinite(observed)):
        raise ValueError("glucose observations must be finite and match t")
    if error_model not in ("none", "additive_gaussian", "lognormal"):
        raise ValueError(f"unsupported error model: {error_model}")
    if not np.isfinite(error_scale) or error_scale < 0:
        raise ValueError("error_scale must be finite and non-negative")
    if error_model == "lognormal" and np.any(observed <= 0):
        raise ValueError("lognormal observations must be positive")
    return time, observed


def _validate_bounds(
    bounds: Sequence[tuple[float, float]], n_parameters: int
) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(bounds, dtype=float)
    if array.shape != (n_parameters, 2):
        raise ValueError(f"bounds must have shape ({n_parameters}, 2)")
    lower, upper = array[:, 0], array[:, 1]
    if not np.all(np.isfinite(array)) or np.any(lower <= 0) or np.any(lower >= upper):
        raise ValueError("bounds must be finite, positive, and ordered")
    return lower, upper


def observation_residuals(
    glucose_predicted: np.ndarray,
    glucose_observed: np.ndarray,
    *,
    error_model: ErrorModel,
    error_scale: float,
) -> np.ndarray:
    """Return residuals matching the declared synthetic observation model."""

    if error_model == "lognormal":
        return (np.log(glucose_predicted) - np.log(glucose_observed)) / error_scale
    scale = error_scale if error_model == "additive_gaussian" else 1.0
    return (glucose_predicted - glucose_observed) / scale


def _residuals_from_log_theta(
    log_theta: np.ndarray,
    t: np.ndarray,
    insulin: InsulinInput,
    glucose_observed: np.ndarray,
    Gb: float,
    Ib: float,
    free: tuple[str, ...],
    error_model: ErrorModel,
    error_scale: float,
) -> np.ndarray:
    predicted = predict_glucose(np.exp(log_theta), t, insulin, Gb=Gb, Ib=Ib, free=free)
    return observation_residuals(
        predicted, glucose_observed, error_model=error_model, error_scale=error_scale
    )


def fit_least_squares(
    t: Sequence[float],
    insulin: InsulinInput,
    glucose_observed: Sequence[float],
    *,
    Gb: float,
    Ib: float,
    theta0: Sequence[float],
    bounds: Sequence[tuple[float, float]],
    error_model: ErrorModel,
    error_scale: float,
    free: Sequence[str] = FREE_PARAMETERS,
    max_nfev: int = 2_000,
) -> FitResult:
    """Fit from one initial point while preserving the declared positive bounds."""

    time, observed = _validate_fit_inputs(t, glucose_observed, error_model, error_scale)
    parameter_names = tuple(free)
    lower, upper = _validate_bounds(bounds, len(parameter_names))
    initial = np.asarray(theta0, dtype=float)
    if initial.shape != lower.shape or np.any(initial < lower) or np.any(initial > upper):
        raise ValueError("theta0 must have one in-bounds value per free parameter")

    solution = least_squares(
        _residuals_from_log_theta,
        np.log(initial),
        bounds=(np.log(lower), np.log(upper)),
        args=(
            time,
            insulin,
            observed,
            Gb,
            Ib,
            parameter_names,
            error_model,
            error_scale,
        ),
        method="trf",
        max_nfev=max_nfev,
    )
    theta = np.exp(solution.x)
    predicted = predict_glucose(theta, time, insulin, Gb=Gb, Ib=Ib, free=parameter_names)
    residuals = observation_residuals(
        predicted, observed, error_model=error_model, error_scale=error_scale
    )
    return FitResult(
        theta=theta,
        free=parameter_names,
        success=bool(solution.success),
        cost=0.5 * float(residuals @ residuals),
        glucose_predicted=predicted,
        residuals=residuals,
        message=str(solution.message),
        nfev=int(solution.nfev),
    )


def fit_global(
    t: Sequence[float],
    insulin: InsulinInput,
    glucose_observed: Sequence[float],
    *,
    Gb: float,
    Ib: float,
    bounds: Sequence[tuple[float, float]],
    error_model: ErrorModel,
    error_scale: float,
    free: Sequence[str] = FREE_PARAMETERS,
    seed: int = 0,
    maxiter: int = 100,
    popsize: int = 10,
    local_max_nfev: int = 2_000,
) -> FitResult:
    """Run deterministic differential-evolution presearch and bounded local polishing."""

    time, observed = _validate_fit_inputs(t, glucose_observed, error_model, error_scale)
    parameter_names = tuple(free)
    lower, upper = _validate_bounds(bounds, len(parameter_names))
    log_bounds = list(zip(np.log(lower), np.log(upper), strict=True))

    def objective(log_theta: np.ndarray) -> float:
        residuals = _residuals_from_log_theta(
            log_theta,
            time,
            insulin,
            observed,
            Gb,
            Ib,
            parameter_names,
            error_model,
            error_scale,
        )
        return 0.5 * float(residuals @ residuals)

    global_result = differential_evolution(
        objective,
        log_bounds,
        seed=seed,
        maxiter=maxiter,
        popsize=popsize,
        polish=False,
        tol=1e-8,
        updating="immediate",
        workers=1,
    )
    local_result = fit_least_squares(
        time,
        insulin,
        observed,
        Gb=Gb,
        Ib=Ib,
        theta0=np.exp(global_result.x),
        bounds=list(zip(lower, upper, strict=True)),
        error_model=error_model,
        error_scale=error_scale,
        free=parameter_names,
        max_nfev=local_max_nfev,
    )
    message = f"global: {global_result.message}; local: {local_result.message}"
    return FitResult(
        theta=local_result.theta,
        free=local_result.free,
        success=local_result.success,
        cost=local_result.cost,
        glucose_predicted=local_result.glucose_predicted,
        residuals=local_result.residuals,
        message=message,
        nfev=int(global_result.nfev) + local_result.nfev,
    )


def fit_multistart(
    t: Sequence[float],
    insulin: InsulinInput,
    glucose_observed: Sequence[float],
    *,
    Gb: float,
    Ib: float,
    bounds: Sequence[tuple[float, float]],
    error_model: ErrorModel,
    error_scale: float,
    free: Sequence[str] = FREE_PARAMETERS,
    n_starts: int = 12,
    seed: int = 0,
    max_nfev: int = 2_000,
) -> MultiStartResult:
    """Fit deterministic log-uniform starts, including the log-bound midpoint."""

    if not isinstance(n_starts, int) or n_starts < 1:
        raise ValueError("n_starts must be a positive integer")
    parameter_names = tuple(free)
    lower, upper = _validate_bounds(bounds, len(parameter_names))
    rng = np.random.default_rng(seed)
    initial_log = rng.uniform(np.log(lower), np.log(upper), size=(n_starts, lower.size))
    initial_log[0] = 0.5 * (np.log(lower) + np.log(upper))
    initial_points = np.exp(initial_log)

    fits = tuple(
        fit_least_squares(
            t,
            insulin,
            glucose_observed,
            Gb=Gb,
            Ib=Ib,
            theta0=start,
            bounds=bounds,
            error_model=error_model,
            error_scale=error_scale,
            free=parameter_names,
            max_nfev=max_nfev,
        )
        for start in initial_points
    )
    converged = [fit for fit in fits if fit.success]
    candidates = converged or list(fits)
    best = min(candidates, key=lambda fit: fit.cost)
    return MultiStartResult(best=best, fits=fits, initial_points=initial_points)
