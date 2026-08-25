"""Flexible positive insulin inputs and penalized joint plant estimation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares

from .model import FREE_PARAMETERS, MinimalModelParams, validate_time_grid


class LogSplineInsulinInput:
    """Positive total-insulin trajectory represented by a B-spline on the log scale."""

    def __init__(
        self,
        knots: Sequence[float],
        coefficients: Sequence[float],
        degree: int,
    ) -> None:
        knot_array = np.asarray(knots, dtype=float)
        coefficient_array = np.asarray(coefficients, dtype=float)
        if not isinstance(degree, int) or degree < 1:
            raise ValueError("degree must be a positive integer")
        expected = knot_array.size - degree - 1
        if knot_array.ndim != 1 or expected < degree + 1:
            raise ValueError("knots do not define a valid B-spline basis")
        if coefficient_array.shape != (expected,):
            raise ValueError("coefficients must match the B-spline basis dimension")
        if np.any(~np.isfinite(knot_array)) or np.any(~np.isfinite(coefficient_array)):
            raise ValueError("knots and coefficients must be finite")
        if np.any(np.diff(knot_array) < 0):
            raise ValueError("knots must be nondecreasing")
        self.knots = knot_array.copy()
        self.coefficients = coefficient_array.copy()
        self.degree = degree
        self._spline = BSpline(
            self.knots, self.coefficients, self.degree, extrapolate=False
        )
        unique = np.unique(self.knots)
        self.domain = (float(self.knots[degree]), float(self.knots[-degree - 1]))
        self.breakpoints = tuple(
            float(value)
            for value in unique
            if self.domain[0] < value < self.domain[1]
        )

    def __call__(self, time: float) -> float:
        value = float(time)
        if not np.isfinite(value) or not self.domain[0] <= value <= self.domain[1]:
            raise ValueError("time must be finite and inside the spline domain")
        return float(np.exp(self._spline(value)))


@dataclass(frozen=True)
class LogSplineInputFitResult:
    coefficients: np.ndarray
    smoothing_lambda: float
    effective_degrees_of_freedom: float
    loocv_score: float
    predicted: np.ndarray
    standardized_residuals: np.ndarray
    covariance_penalized: np.ndarray
    lambda_at_grid_boundary: bool
    knots: np.ndarray
    degree: int

    @property
    def input_function(self) -> LogSplineInsulinInput:
        return LogSplineInsulinInput(self.knots, self.coefficients, self.degree)


@dataclass(frozen=True)
class FlexibleJointFitResult:
    physiology_theta: np.ndarray
    input_coefficients: np.ndarray
    success: bool
    cost: float
    data_cost: float
    glucose_predicted: np.ndarray
    insulin_predicted: np.ndarray
    residuals: np.ndarray
    covariance_transformed: np.ndarray
    correlation_transformed: np.ndarray
    fisher_condition_number: float
    message: str
    nfev: int
    knots: np.ndarray
    degree: int
    smoothing_lambda: float
    near_bound: np.ndarray

    @property
    def SI(self) -> float:
        return float(self.physiology_theta[2] / self.physiology_theta[1])

    @property
    def input_function(self) -> LogSplineInsulinInput:
        return LogSplineInsulinInput(self.knots, self.input_coefficients, self.degree)

    def physiology(self, *, Gb: float, Ib: float) -> MinimalModelParams:
        return MinimalModelParams.from_vector(self.physiology_theta, Gb=Gb, Ib=Ib)


@dataclass(frozen=True)
class FlexibleJointMultiStartResult:
    best: FlexibleJointFitResult
    fits: tuple[FlexibleJointFitResult, ...]
    input_only: LogSplineInputFitResult
    initial_points: np.ndarray

    @property
    def convergence_fraction(self) -> float:
        return float(np.mean([fit.success for fit in self.fits]))


def clamped_bspline_knots(
    start: float,
    end: float,
    internal_knots: Sequence[float],
    degree: int,
) -> np.ndarray:
    """Return a clamped knot vector after validating a fixed internal-knot design."""

    if not isinstance(degree, int) or degree < 1:
        raise ValueError("degree must be a positive integer")
    if not np.isfinite(start) or not np.isfinite(end) or start >= end:
        raise ValueError("start and end must be finite and ordered")
    internal = np.asarray(internal_knots, dtype=float)
    if internal.ndim != 1 or np.any(~np.isfinite(internal)):
        raise ValueError("internal_knots must be a finite one-dimensional sequence")
    if internal.size and (
        np.any(np.diff(internal) <= 0) or internal[0] <= start or internal[-1] >= end
    ):
        raise ValueError("internal knots must be strictly increasing inside the domain")
    return np.concatenate(
        (np.repeat(start, degree + 1), internal, np.repeat(end, degree + 1))
    )


def bspline_design_matrix(
    time: Sequence[float], knots: Sequence[float], degree: int
) -> np.ndarray:
    """Evaluate a B-spline design matrix without extrapolation."""

    grid = np.asarray(time, dtype=float)
    knot_array = np.asarray(knots, dtype=float)
    if grid.ndim != 1 or np.any(~np.isfinite(grid)):
        raise ValueError("time must be a finite one-dimensional sequence")
    if grid.size == 0:
        raise ValueError("time must not be empty")
    try:
        design = BSpline.design_matrix(grid, knot_array, degree, extrapolate=False)
    except ValueError as exc:
        raise ValueError("time must lie inside a valid B-spline domain") from exc
    return design.toarray()


def integrated_derivative_penalty(
    knots: Sequence[float],
    degree: int,
    derivative_order: int = 2,
) -> np.ndarray:
    """Return a factor whose squared norm is integrated spline-derivative energy.

    Unlike an unweighted coefficient-difference penalty, this construction is invariant to the
    deliberately nonuniform knot spacing used by the study design.
    """

    knot_array = np.asarray(knots, dtype=float)
    coefficient_count = knot_array.size - degree - 1
    if not isinstance(derivative_order, int) or not 1 <= derivative_order <= degree:
        raise ValueError("derivative_order must be a positive integer no larger than degree")
    if coefficient_count <= degree:
        raise ValueError("knots do not define a valid B-spline basis")
    basis = BSpline(knot_array, np.eye(coefficient_count), degree, extrapolate=False)
    derivative = basis.derivative(derivative_order)
    nodes, weights = np.polynomial.legendre.leggauss(max(8, degree + 1))
    gram = np.zeros((coefficient_count, coefficient_count), dtype=float)
    unique_knots = np.unique(knot_array)
    for left, right in pairwise(unique_knots):
        if right <= left:
            continue
        transformed = 0.5 * (right - left) * nodes + 0.5 * (left + right)
        transformed_weights = 0.5 * (right - left) * weights
        values = np.asarray(derivative(transformed), dtype=float)
        gram += values.T @ (transformed_weights[:, None] * values)
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (gram + gram.T))
    tolerance = np.finfo(float).eps * coefficient_count * max(float(eigenvalues[-1]), 1.0)
    positive = eigenvalues > tolerance
    return np.sqrt(eigenvalues[positive])[:, None] * eigenvectors[:, positive].T


def _fit_coefficients_at_lambda(
    design: np.ndarray,
    log_observed: np.ndarray,
    error_scale: float,
    penalty: np.ndarray,
    smoothing_lambda: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    information = design.T @ design / error_scale**2
    system = information + smoothing_lambda * (penalty.T @ penalty)
    inverse = np.linalg.pinv(system, hermitian=True)
    coefficients = inverse @ (design.T @ log_observed / error_scale**2)
    hat = design @ inverse @ design.T / error_scale**2
    return coefficients, hat, inverse


def fit_log_spline_input(
    t_insulin: Sequence[float],
    insulin_observed: Sequence[float],
    *,
    internal_knots: Sequence[float],
    degree: int,
    error_scale: float,
    lambda_grid: Sequence[float],
    input_bounds: tuple[float, float],
    derivative_order: int = 2,
) -> LogSplineInputFitResult:
    """Select and fit a penalized log-insulin B-spline using analytic LOOCV."""

    time = validate_time_grid(t_insulin)
    observed = np.asarray(insulin_observed, dtype=float)
    if observed.shape != time.shape or np.any(~np.isfinite(observed)) or np.any(observed <= 0):
        raise ValueError("insulin observations must be finite, positive, and match t_insulin")
    if not np.isfinite(error_scale) or error_scale <= 0:
        raise ValueError("error_scale must be finite and positive")
    lambdas = np.asarray(lambda_grid, dtype=float)
    if (
        lambdas.ndim != 1
        or lambdas.size < 2
        or np.any(~np.isfinite(lambdas))
        or np.any(lambdas <= 0)
        or np.any(np.diff(lambdas) <= 0)
    ):
        raise ValueError("lambda_grid must be finite, positive, and strictly increasing")
    lower, upper = input_bounds
    if not np.isfinite(lower) or not np.isfinite(upper) or lower <= 0 or lower >= upper:
        raise ValueError("input_bounds must be finite, positive, and ordered")

    knots = clamped_bspline_knots(time[0], time[-1], internal_knots, degree)
    design = bspline_design_matrix(time, knots, degree)
    penalty = integrated_derivative_penalty(knots, degree, derivative_order)
    log_observed = np.log(observed)
    candidates: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray]] = []
    coefficient_lower, coefficient_upper = np.log([lower, upper])
    for index, smoothing_lambda in enumerate(lambdas):
        coefficients, hat, covariance = _fit_coefficients_at_lambda(
            design, log_observed, error_scale, penalty, smoothing_lambda
        )
        leverage_denominator = 1.0 - np.diag(hat)
        if (
            np.any(leverage_denominator <= np.sqrt(np.finfo(float).eps))
            or np.any(coefficients < coefficient_lower)
            or np.any(coefficients > coefficient_upper)
        ):
            continue
        fitted = design @ coefficients
        deleted_residuals = (log_observed - fitted) / (
            error_scale * leverage_denominator
        )
        score = float(np.mean(deleted_residuals**2))
        candidates.append((score, index, coefficients, hat, covariance))
    if not candidates:
        raise RuntimeError("no smoothing candidate satisfied leverage and coefficient bounds")
    score, index, coefficients, hat, covariance = min(candidates, key=lambda item: item[0])
    fitted = design @ coefficients
    return LogSplineInputFitResult(
        coefficients=coefficients,
        smoothing_lambda=float(lambdas[index]),
        effective_degrees_of_freedom=float(np.trace(hat)),
        loocv_score=score,
        predicted=np.exp(fitted),
        standardized_residuals=(fitted - log_observed) / error_scale,
        covariance_penalized=covariance,
        lambda_at_grid_boundary=index in {0, lambdas.size - 1},
        knots=knots,
        degree=degree,
    )


def _flexible_joint_residuals(
    transformed: np.ndarray,
    t_glucose: np.ndarray,
    glucose_observed: np.ndarray,
    t_insulin: np.ndarray,
    insulin_observed: np.ndarray,
    Gb: float,
    Ib: float,
    glucose_error_scale: float,
    insulin_error_scale: float,
    knots: np.ndarray,
    degree: int,
    penalty: np.ndarray,
    smoothing_lambda: float,
) -> np.ndarray:
    physiology = MinimalModelParams.from_vector(np.exp(transformed[:4]), Gb=Gb, Ib=Ib)
    input_function = LogSplineInsulinInput(knots, transformed[4:], degree)
    from .model import simulate

    glucose_predicted = simulate(physiology, t_glucose, input_function)
    insulin_predicted = np.asarray([input_function(value) for value in t_insulin])
    glucose_residuals = (np.log(glucose_predicted) - np.log(glucose_observed)) / (
        glucose_error_scale
    )
    insulin_residuals = (np.log(insulin_predicted) - np.log(insulin_observed)) / (
        insulin_error_scale
    )
    penalty_residuals = np.sqrt(smoothing_lambda) * (penalty @ transformed[4:])
    return np.concatenate((glucose_residuals, insulin_residuals, penalty_residuals))


def fit_flexible_joint_least_squares(
    t_glucose: Sequence[float],
    glucose_observed: Sequence[float],
    t_insulin: Sequence[float],
    insulin_observed: Sequence[float],
    *,
    Gb: float,
    Ib: float,
    physiology_theta0: Sequence[float],
    input_coefficients0: Sequence[float],
    physiology_bounds: Sequence[tuple[float, float]],
    input_bounds: tuple[float, float],
    knots: Sequence[float],
    degree: int,
    derivative_order: int,
    smoothing_lambda: float,
    glucose_error_scale: float,
    insulin_error_scale: float,
    max_nfev: int = 3_000,
) -> FlexibleJointFitResult:
    """Fit physiology and a penalized log-spline input in one scaled objective."""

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
    if not np.isfinite(smoothing_lambda) or smoothing_lambda <= 0:
        raise ValueError("smoothing_lambda must be finite and positive")

    physiology_bounds_array = np.asarray(physiology_bounds, dtype=float)
    if physiology_bounds_array.shape != (len(FREE_PARAMETERS), 2):
        raise ValueError("physiology_bounds must have one pair per free parameter")
    physiology_lower = physiology_bounds_array[:, 0]
    physiology_upper = physiology_bounds_array[:, 1]
    if (
        np.any(~np.isfinite(physiology_bounds_array))
        or np.any(physiology_lower <= 0)
        or np.any(physiology_lower >= physiology_upper)
    ):
        raise ValueError("physiology bounds must be finite, positive, and ordered")
    input_lower, input_upper = input_bounds
    if (
        not np.isfinite(input_lower)
        or not np.isfinite(input_upper)
        or input_lower <= 0
        or input_lower >= input_upper
    ):
        raise ValueError("input_bounds must be finite, positive, and ordered")

    knot_array = np.asarray(knots, dtype=float)
    coefficient_count = knot_array.size - degree - 1
    physiology_initial = np.asarray(physiology_theta0, dtype=float)
    coefficient_initial = np.asarray(input_coefficients0, dtype=float)
    if physiology_initial.shape != (len(FREE_PARAMETERS),):
        raise ValueError("physiology_theta0 must match the free physiology parameters")
    if coefficient_initial.shape != (coefficient_count,):
        raise ValueError("input_coefficients0 must match the B-spline basis")
    coefficient_lower, coefficient_upper = np.log([input_lower, input_upper])
    lower = np.concatenate((np.log(physiology_lower), np.repeat(coefficient_lower, coefficient_count)))
    upper = np.concatenate((np.log(physiology_upper), np.repeat(coefficient_upper, coefficient_count)))
    initial = np.concatenate((np.log(physiology_initial), coefficient_initial))
    if np.any(initial < lower) or np.any(initial > upper):
        raise ValueError("initial values must lie inside all parameter bounds")
    penalty = integrated_derivative_penalty(knot_array, degree, derivative_order)
    args = (
        glucose_time,
        glucose,
        insulin_time,
        insulin,
        Gb,
        Ib,
        glucose_error_scale,
        insulin_error_scale,
        knot_array,
        degree,
        penalty,
        smoothing_lambda,
    )
    solution = least_squares(
        _flexible_joint_residuals,
        initial,
        bounds=(lower, upper),
        args=args,
        method="trf",
        max_nfev=max_nfev,
    )
    physiology_theta = np.exp(solution.x[:4])
    coefficients = solution.x[4:]
    input_function = LogSplineInsulinInput(knot_array, coefficients, degree)
    physiology = MinimalModelParams.from_vector(physiology_theta, Gb=Gb, Ib=Ib)
    from .model import simulate

    glucose_predicted = simulate(physiology, glucose_time, input_function)
    insulin_predicted = np.asarray([input_function(value) for value in insulin_time])
    residuals = _flexible_joint_residuals(solution.x, *args)
    data_residual_count = glucose_time.size + insulin_time.size
    data_cost = 0.5 * float(residuals[:data_residual_count] @ residuals[:data_residual_count])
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
    span = upper - lower
    distance = np.minimum(solution.x - lower, upper - solution.x) / span
    return FlexibleJointFitResult(
        physiology_theta=physiology_theta,
        input_coefficients=coefficients,
        success=bool(solution.success),
        cost=0.5 * float(residuals @ residuals),
        data_cost=data_cost,
        glucose_predicted=glucose_predicted,
        insulin_predicted=insulin_predicted,
        residuals=residuals,
        covariance_transformed=covariance,
        correlation_transformed=correlation,
        fisher_condition_number=float(np.linalg.cond(fisher)),
        message=str(solution.message),
        nfev=int(solution.nfev),
        knots=knot_array,
        degree=degree,
        smoothing_lambda=smoothing_lambda,
        near_bound=distance <= 0.01,
    )


def fit_flexible_joint_multistart(
    t_glucose: Sequence[float],
    glucose_observed: Sequence[float],
    t_insulin: Sequence[float],
    insulin_observed: Sequence[float],
    *,
    Gb: float,
    Ib: float,
    physiology_bounds: Sequence[tuple[float, float]],
    input_bounds: tuple[float, float],
    internal_knots: Sequence[float],
    degree: int,
    derivative_order: int,
    lambda_grid: Sequence[float],
    glucose_error_scale: float,
    insulin_error_scale: float,
    n_starts: int = 5,
    seed: int = 0,
    max_nfev: int = 3_000,
) -> FlexibleJointMultiStartResult:
    """Select input smoothness once, then run deterministic joint multistarts."""

    if not isinstance(n_starts, int) or n_starts < 1:
        raise ValueError("n_starts must be a positive integer")
    input_only = fit_log_spline_input(
        t_insulin,
        insulin_observed,
        internal_knots=internal_knots,
        degree=degree,
        error_scale=insulin_error_scale,
        lambda_grid=lambda_grid,
        input_bounds=input_bounds,
        derivative_order=derivative_order,
    )
    bounds = np.asarray(physiology_bounds, dtype=float)
    if bounds.shape != (len(FREE_PARAMETERS), 2):
        raise ValueError("physiology_bounds must have one pair per free parameter")
    rng = np.random.default_rng(seed)
    physiology_log = rng.uniform(
        np.log(bounds[:, 0]), np.log(bounds[:, 1]), size=(n_starts, len(FREE_PARAMETERS))
    )
    physiology_log[0] = 0.5 * (np.log(bounds[:, 0]) + np.log(bounds[:, 1]))
    coefficient_lower, coefficient_upper = np.log(input_bounds)
    coefficient_starts = np.tile(input_only.coefficients, (n_starts, 1))
    if n_starts > 1:
        coefficient_starts[1:] += rng.normal(
            0.0, 0.05, size=(n_starts - 1, input_only.coefficients.size)
        )
    coefficient_starts = np.clip(coefficient_starts, coefficient_lower, coefficient_upper)
    initial_points = np.column_stack((np.exp(physiology_log), coefficient_starts))
    fits = tuple(
        fit_flexible_joint_least_squares(
            t_glucose,
            glucose_observed,
            t_insulin,
            insulin_observed,
            Gb=Gb,
            Ib=Ib,
            physiology_theta0=initial[:4],
            input_coefficients0=initial[4:],
            physiology_bounds=physiology_bounds,
            input_bounds=input_bounds,
            knots=input_only.knots,
            degree=degree,
            derivative_order=derivative_order,
            smoothing_lambda=input_only.smoothing_lambda,
            glucose_error_scale=glucose_error_scale,
            insulin_error_scale=insulin_error_scale,
            max_nfev=max_nfev,
        )
        for initial in initial_points
    )
    converged = [fit for fit in fits if fit.success]
    best = min(converged or list(fits), key=lambda fit: fit.cost)
    return FlexibleJointMultiStartResult(
        best=best,
        fits=fits,
        input_only=input_only,
        initial_points=initial_points,
    )
