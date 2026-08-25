"""Joint estimation of Minimal-Model physiology and a measured insulin trajectory."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .model import FREE_PARAMETERS, MinimalModelParams, validate_time_grid
from .synthetic import BiexponentialInputParams, biexponential_insulin

JOINT_PARAMETERS = (*FREE_PARAMETERS, "A", "kd", "rate_gap")
INPUT_PARAMETERS = ("A", "kd", "rate_gap")


@dataclass(frozen=True)
class InputFitResult:
    theta: np.ndarray
    success: bool
    cost: float
    predicted: np.ndarray
    residuals: np.ndarray
    covariance_log: np.ndarray
    message: str
    nfev: int

    @property
    def input_params(self) -> BiexponentialInputParams:
        return BiexponentialInputParams(
            A=self.theta[0], kd=self.theta[1], kr=self.theta[1] + self.theta[2]
        )


@dataclass(frozen=True)
class JointFitResult:
    theta: np.ndarray
    free: tuple[str, ...]
    success: bool
    cost: float
    glucose_predicted: np.ndarray
    insulin_predicted: np.ndarray
    residuals: np.ndarray
    covariance_log: np.ndarray
    correlation_log: np.ndarray
    fisher_condition_number: float
    message: str
    nfev: int

    @property
    def named(self) -> dict[str, float]:
        return dict(zip(self.free, self.theta, strict=True))

    @property
    def SI(self) -> float:
        return self.named["p3"] / self.named["p2"]

    @property
    def physiology_theta(self) -> np.ndarray:
        return self.theta[:4].copy()

    @property
    def input_params(self) -> BiexponentialInputParams:
        return BiexponentialInputParams(
            A=self.named["A"],
            kd=self.named["kd"],
            kr=self.named["kd"] + self.named["rate_gap"],
        )

    def physiology(self, *, Gb: float, Ib: float) -> MinimalModelParams:
        return MinimalModelParams.from_vector(self.physiology_theta, Gb=Gb, Ib=Ib)


@dataclass(frozen=True)
class JointMultiStartResult:
    best: JointFitResult
    fits: tuple[JointFitResult, ...]
    initial_points: np.ndarray

    @property
    def convergence_fraction(self) -> float:
        return float(np.mean([fit.success for fit in self.fits]))


def _input_residuals(
    log_theta: np.ndarray,
    time: np.ndarray,
    observed: np.ndarray,
    Ib: float,
    error_scale: float,
) -> np.ndarray:
    theta = np.exp(log_theta)
    params = BiexponentialInputParams(A=theta[0], kd=theta[1], kr=theta[1] + theta[2])
    input_function = biexponential_insulin(Ib, params)
    predicted = np.asarray([input_function(value) for value in time])
    return (np.log(predicted) - np.log(observed)) / error_scale


def fit_biexponential_input(
    t_insulin: Sequence[float],
    insulin_observed: Sequence[float],
    *,
    Ib: float,
    theta0: Sequence[float],
    bounds: Sequence[tuple[float, float]],
    error_scale: float,
    max_nfev: int = 2_000,
) -> InputFitResult:
    """Fit a smooth bi-exponential input to noisy positive insulin samples."""

    time = validate_time_grid(t_insulin)
    observed = np.asarray(insulin_observed, dtype=float)
    if observed.shape != time.shape or np.any(~np.isfinite(observed)) or np.any(observed <= 0):
        raise ValueError("insulin observations must be finite, positive, and match t_insulin")
    if not np.isfinite(Ib) or Ib < 0:
        raise ValueError("Ib must be finite and non-negative")
    if not np.isfinite(error_scale) or error_scale <= 0:
        raise ValueError("error_scale must be finite and positive")
    lower, upper = _validate_bounds(bounds, len(INPUT_PARAMETERS))
    initial = np.asarray(theta0, dtype=float)
    if initial.shape != lower.shape or np.any(initial < lower) or np.any(initial > upper):
        raise ValueError("theta0 must have one in-bounds value per input parameter")
    args = (time, observed, Ib, error_scale)
    solution = least_squares(
        _input_residuals,
        np.log(initial),
        bounds=(np.log(lower), np.log(upper)),
        args=args,
        method="trf",
        max_nfev=max_nfev,
    )
    theta = np.exp(solution.x)
    params = BiexponentialInputParams(A=theta[0], kd=theta[1], kr=theta[1] + theta[2])
    input_function = biexponential_insulin(Ib, params)
    predicted = np.asarray([input_function(value) for value in time])
    residuals = _input_residuals(solution.x, *args)
    fisher = solution.jac.T @ solution.jac
    return InputFitResult(
        theta=theta,
        success=bool(solution.success),
        cost=0.5 * float(residuals @ residuals),
        predicted=predicted,
        residuals=residuals,
        covariance_log=np.linalg.pinv(fisher, hermitian=True),
        message=str(solution.message),
        nfev=int(solution.nfev),
    )


def fit_biexponential_input_multistart(
    t_insulin: Sequence[float],
    insulin_observed: Sequence[float],
    *,
    Ib: float,
    bounds: Sequence[tuple[float, float]],
    error_scale: float,
    n_starts: int = 5,
    seed: int = 0,
    max_nfev: int = 2_000,
) -> tuple[InputFitResult, ...]:
    """Return deterministic input-only fits ordered from lowest to highest cost."""

    if not isinstance(n_starts, int) or n_starts < 1:
        raise ValueError("n_starts must be a positive integer")
    lower, upper = _validate_bounds(bounds, len(INPUT_PARAMETERS))
    rng = np.random.default_rng(seed)
    initial_log = rng.uniform(np.log(lower), np.log(upper), size=(n_starts, lower.size))
    initial_log[0] = 0.5 * (np.log(lower) + np.log(upper))
    fits = [
        fit_biexponential_input(
            t_insulin,
            insulin_observed,
            Ib=Ib,
            theta0=np.exp(start),
            bounds=bounds,
            error_scale=error_scale,
            max_nfev=max_nfev,
        )
        for start in initial_log
    ]
    return tuple(sorted(fits, key=lambda result: (not result.success, result.cost)))


def _validate_bounds(
    bounds: Sequence[tuple[float, float]], n_parameters: int
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(bounds, dtype=float)
    if values.shape != (n_parameters, 2):
        raise ValueError(f"bounds must have shape ({n_parameters}, 2)")
    lower, upper = values[:, 0], values[:, 1]
    if not np.all(np.isfinite(values)) or np.any(lower <= 0) or np.any(lower >= upper):
        raise ValueError("bounds must be finite, positive, and ordered")
    return lower, upper


def _unpack_joint_theta(
    theta: np.ndarray, *, Gb: float, Ib: float
) -> tuple[MinimalModelParams, BiexponentialInputParams]:
    physiology = MinimalModelParams.from_vector(theta[:4], Gb=Gb, Ib=Ib)
    input_params = BiexponentialInputParams(A=theta[4], kd=theta[5], kr=theta[5] + theta[6])
    return physiology, input_params


def _joint_residuals(
    log_theta: np.ndarray,
    t_glucose: np.ndarray,
    glucose_observed: np.ndarray,
    t_insulin: np.ndarray,
    insulin_observed: np.ndarray,
    Gb: float,
    Ib: float,
    glucose_error_scale: float,
    insulin_error_scale: float,
) -> np.ndarray:
    physiology, input_params = _unpack_joint_theta(np.exp(log_theta), Gb=Gb, Ib=Ib)
    insulin = biexponential_insulin(Ib, input_params)
    from .model import simulate

    glucose_predicted = simulate(physiology, t_glucose, insulin)
    insulin_predicted = np.asarray([insulin(value) for value in t_insulin])
    glucose_residuals = (np.log(glucose_predicted) - np.log(glucose_observed)) / (
        glucose_error_scale
    )
    insulin_residuals = (np.log(insulin_predicted) - np.log(insulin_observed)) / (
        insulin_error_scale
    )
    return np.concatenate((glucose_residuals, insulin_residuals))


def fit_joint_least_squares(
    t_glucose: Sequence[float],
    glucose_observed: Sequence[float],
    t_insulin: Sequence[float],
    insulin_observed: Sequence[float],
    *,
    Gb: float,
    Ib: float,
    theta0: Sequence[float],
    bounds: Sequence[tuple[float, float]],
    glucose_error_scale: float,
    insulin_error_scale: float,
    max_nfev: int = 2_000,
) -> JointFitResult:
    """Fit physiology and bi-exponential input parameters in one scaled likelihood."""

    glucose_time = validate_time_grid(t_glucose)
    insulin_time = validate_time_grid(t_insulin)
    glucose = np.asarray(glucose_observed, dtype=float)
    insulin = np.asarray(insulin_observed, dtype=float)
    if glucose.shape != glucose_time.shape or insulin.shape != insulin_time.shape:
        raise ValueError("observations must match their respective time grids")
    if np.any(~np.isfinite(glucose)) or np.any(glucose <= 0):
        raise ValueError("glucose observations must be finite and positive")
    if np.any(~np.isfinite(insulin)) or np.any(insulin <= 0):
        raise ValueError("insulin observations must be finite and positive")
    if not np.isfinite(glucose_error_scale) or glucose_error_scale <= 0:
        raise ValueError("glucose_error_scale must be finite and positive")
    if not np.isfinite(insulin_error_scale) or insulin_error_scale <= 0:
        raise ValueError("insulin_error_scale must be finite and positive")

    lower, upper = _validate_bounds(bounds, len(JOINT_PARAMETERS))
    initial = np.asarray(theta0, dtype=float)
    if initial.shape != lower.shape or np.any(initial < lower) or np.any(initial > upper):
        raise ValueError("theta0 must have one in-bounds value per joint parameter")
    args = (
        glucose_time,
        glucose,
        insulin_time,
        insulin,
        Gb,
        Ib,
        glucose_error_scale,
        insulin_error_scale,
    )
    solution = least_squares(
        _joint_residuals,
        np.log(initial),
        bounds=(np.log(lower), np.log(upper)),
        args=args,
        method="trf",
        max_nfev=max_nfev,
    )
    theta = np.exp(solution.x)
    physiology, input_params = _unpack_joint_theta(theta, Gb=Gb, Ib=Ib)
    insulin_function = biexponential_insulin(Ib, input_params)
    from .model import simulate

    glucose_predicted = simulate(physiology, glucose_time, insulin_function)
    insulin_predicted = np.asarray([insulin_function(value) for value in insulin_time])
    residuals = _joint_residuals(solution.x, *args)
    fisher = solution.jac.T @ solution.jac
    covariance = np.linalg.pinv(fisher, hermitian=True)
    standard_deviation = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    denominator = np.outer(standard_deviation, standard_deviation)
    correlation = np.divide(
        covariance,
        denominator,
        out=np.zeros_like(covariance),
        where=denominator > 0,
    )
    return JointFitResult(
        theta=theta,
        free=JOINT_PARAMETERS,
        success=bool(solution.success),
        cost=0.5 * float(residuals @ residuals),
        glucose_predicted=glucose_predicted,
        insulin_predicted=insulin_predicted,
        residuals=residuals,
        covariance_log=covariance,
        correlation_log=correlation,
        fisher_condition_number=float(np.linalg.cond(fisher)),
        message=str(solution.message),
        nfev=int(solution.nfev),
    )


def fit_joint_multistart(
    t_glucose: Sequence[float],
    glucose_observed: Sequence[float],
    t_insulin: Sequence[float],
    insulin_observed: Sequence[float],
    *,
    Gb: float,
    Ib: float,
    bounds: Sequence[tuple[float, float]],
    glucose_error_scale: float,
    insulin_error_scale: float,
    n_starts: int = 5,
    seed: int = 0,
    max_nfev: int = 2_000,
) -> JointMultiStartResult:
    """Run deterministic log-uniform starts for the joint likelihood."""

    if not isinstance(n_starts, int) or n_starts < 1:
        raise ValueError("n_starts must be a positive integer")
    lower, upper = _validate_bounds(bounds, len(JOINT_PARAMETERS))
    rng = np.random.default_rng(seed)
    initial_log = rng.uniform(np.log(lower), np.log(upper), size=(n_starts, lower.size))
    initial_log[0] = 0.5 * (np.log(lower) + np.log(upper))
    initial_points = np.exp(initial_log)
    fits = tuple(
        fit_joint_least_squares(
            t_glucose,
            glucose_observed,
            t_insulin,
            insulin_observed,
            Gb=Gb,
            Ib=Ib,
            theta0=start,
            bounds=bounds,
            glucose_error_scale=glucose_error_scale,
            insulin_error_scale=insulin_error_scale,
            max_nfev=max_nfev,
        )
        for start in initial_points
    )
    converged = [fit for fit in fits if fit.success]
    best = min(converged or list(fits), key=lambda fit: fit.cost)
    return JointMultiStartResult(best=best, fits=fits, initial_points=initial_points)
