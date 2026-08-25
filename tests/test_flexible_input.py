import numpy as np
import pytest
from scipy.interpolate import BSpline

from glucose_id.flexible_input import (
    LogSplineInsulinInput,
    bspline_design_matrix,
    clamped_bspline_knots,
    fit_flexible_joint_least_squares,
    fit_log_spline_input,
    integrated_derivative_penalty,
)
from glucose_id.model import simulate
from glucose_id.synthetic import (
    DEFAULT_TRUE_PARAMS,
    BiexponentialInputParams,
    BiphasicGammaInsulinInput,
    GammaInsulinInput,
    biexponential_insulin,
)

TIME = np.array(
    [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 180],
    dtype=float,
)
INTERNAL_KNOTS = np.array([2, 4, 6, 8, 12, 16, 25, 40, 60, 100, 140], dtype=float)
DEGREE = 3
LAMBDA_GRID = np.logspace(-4, 8, 49)
PHYSIOLOGY_BOUNDS = [(1e-3, 1e-1), (1e-3, 1e-1), (1e-6, 1e-3), (150.0, 400.0)]


def _smooth_observations() -> np.ndarray:
    return 10.0 + 75.0 * np.exp(-((TIME - 12.0) / 17.0) ** 2)


def test_bspline_input_is_positive_partitioned_and_declares_internal_knots() -> None:
    knots = clamped_bspline_knots(0.0, 180.0, INTERNAL_KNOTS, DEGREE)
    dense = np.linspace(0.0, 180.0, 501)
    design = bspline_design_matrix(dense, knots, DEGREE)
    np.testing.assert_allclose(np.sum(design, axis=1), 1.0, atol=1e-14)

    coefficients = np.log(np.linspace(10.0, 80.0, design.shape[1]))
    insulin = LogSplineInsulinInput(knots, coefficients, DEGREE)
    values = np.asarray([insulin(value) for value in dense])
    assert np.all(np.isfinite(values))
    assert np.all(values > 0)
    assert insulin.breakpoints == tuple(INTERNAL_KNOTS)


def test_integrated_derivative_penalty_matches_direct_quadrature() -> None:
    knots = clamped_bspline_knots(0.0, 180.0, INTERNAL_KNOTS, DEGREE)
    coefficient_count = knots.size - DEGREE - 1
    coefficients = np.random.default_rng(8).normal(size=coefficient_count)
    penalty = integrated_derivative_penalty(knots, DEGREE, 2)
    spline_second = BSpline(knots, coefficients, DEGREE).derivative(2)
    dense = np.linspace(0.0, 180.0, 20_001)
    direct = np.trapezoid(spline_second(dense) ** 2, dense)
    factored = np.linalg.norm(penalty @ coefficients) ** 2
    assert factored == pytest.approx(direct, rel=2e-4)


def test_analytic_loocv_matches_explicit_deleted_refits() -> None:
    observed = _smooth_observations() * np.exp(
        0.05 * np.random.default_rng(44).standard_normal(TIME.size)
    )
    result = fit_log_spline_input(
        TIME,
        observed,
        internal_knots=INTERNAL_KNOTS,
        degree=DEGREE,
        error_scale=0.05,
        lambda_grid=LAMBDA_GRID,
        input_bounds=(1.0, 600.0),
    )
    design = bspline_design_matrix(TIME, result.knots, DEGREE)
    hat = design @ result.covariance_penalized @ design.T / 0.05**2
    analytic = (np.log(observed) - design @ result.coefficients) / (
        0.05 * (1.0 - np.diag(hat))
    )
    penalty = integrated_derivative_penalty(result.knots, DEGREE, 2)
    explicit = []
    for index in range(TIME.size):
        keep = np.arange(TIME.size) != index
        retained = design[keep]
        system = (
            retained.T @ retained / 0.05**2
            + result.smoothing_lambda * (penalty.T @ penalty)
        )
        coefficients = np.linalg.solve(
            system, retained.T @ np.log(observed[keep]) / 0.05**2
        )
        explicit.append(
            (np.log(observed[index]) - design[index] @ coefficients) / 0.05
        )
    np.testing.assert_allclose(analytic, explicit, rtol=2e-8, atol=2e-8)
    assert result.loocv_score == pytest.approx(float(np.mean(analytic**2)))


def test_smoothing_selection_is_deterministic() -> None:
    observed = _smooth_observations() * np.exp(
        0.15 * np.random.default_rng(17).standard_normal(TIME.size)
    )
    kwargs = {
        "internal_knots": INTERNAL_KNOTS,
        "degree": DEGREE,
        "error_scale": 0.15,
        "lambda_grid": LAMBDA_GRID,
        "input_bounds": (1.0, 600.0),
    }
    first = fit_log_spline_input(TIME, observed, **kwargs)
    second = fit_log_spline_input(TIME, observed, **kwargs)
    assert first.smoothing_lambda == second.smoothing_lambda
    assert first.loocv_score == second.loocv_score
    np.testing.assert_array_equal(first.coefficients, second.coefficients)


def test_frozen_basis_has_capacity_for_all_declared_input_families() -> None:
    true = DEFAULT_TRUE_PARAMS
    generators = (
        biexponential_insulin(
            true.Ib, BiexponentialInputParams(A=115.0, kd=0.035, kr=0.35)
        ),
        GammaInsulinInput(true.Ib, 80.13629115747865, 13.547903841225793, 1.0),
        BiphasicGammaInsulinInput(
            true.Ib,
            80.13629120747915,
            5.246231043746169,
            8.743718406243614,
            20.984924174984677,
            0.7,
            2.0,
        ),
    )
    knots = clamped_bspline_knots(0.0, 180.0, INTERNAL_KNOTS, DEGREE)
    sampled_design = bspline_design_matrix(TIME, knots, DEGREE)
    dense_time = np.linspace(0.0, 180.0, 2_001)
    dense_design = bspline_design_matrix(dense_time, knots, DEGREE)
    for generator in generators:
        sampled = np.asarray([generator(value) for value in TIME])
        coefficients = np.linalg.lstsq(sampled_design, np.log(sampled), rcond=None)[0]
        predicted = np.exp(dense_design @ coefficients)
        exact = np.asarray([generator(value) for value in dense_time])
        relative_l2 = np.linalg.norm(predicted - exact) / np.linalg.norm(exact)
        assert relative_l2 < 0.05


def test_joint_fit_recovers_data_generated_from_the_same_spline() -> None:
    true = DEFAULT_TRUE_PARAMS
    knots = clamped_bspline_knots(0.0, 180.0, INTERNAL_KNOTS, DEGREE)
    coefficient_count = knots.size - DEGREE - 1
    centers = np.linspace(0.0, 1.0, coefficient_count)
    coefficients = np.log(10.0 + 70.0 * np.exp(-((centers - 0.18) / 0.18) ** 2))
    insulin = LogSplineInsulinInput(knots, coefficients, DEGREE)
    t_glucose = np.arange(0.0, 182.0, 4.0)
    glucose = simulate(true, t_glucose, insulin)
    insulin_observed = np.asarray([insulin(value) for value in TIME])

    result = fit_flexible_joint_least_squares(
        t_glucose,
        glucose,
        TIME,
        insulin_observed,
        Gb=true.Gb,
        Ib=true.Ib,
        physiology_theta0=true.as_vector() * np.array([1.02, 0.98, 1.02, 0.995]),
        input_coefficients0=coefficients + 0.01,
        physiology_bounds=PHYSIOLOGY_BOUNDS,
        input_bounds=(1.0, 600.0),
        knots=knots,
        degree=DEGREE,
        derivative_order=2,
        smoothing_lambda=1e-8,
        glucose_error_scale=0.01,
        insulin_error_scale=0.05,
    )
    assert result.success
    np.testing.assert_allclose(result.physiology_theta, true.as_vector(), rtol=5e-4)
    np.testing.assert_allclose(result.input_coefficients, coefficients, rtol=2e-3, atol=2e-3)
    assert not np.any(result.near_bound)


@pytest.mark.parametrize(
    "bad_time",
    [np.array([-1.0, 1.0]), np.array([0.0, 181.0])],
)
def test_design_matrix_rejects_extrapolation(bad_time: np.ndarray) -> None:
    knots = clamped_bspline_knots(0.0, 180.0, INTERNAL_KNOTS, DEGREE)
    with pytest.raises(ValueError, match="inside"):
        bspline_design_matrix(bad_time, knots, DEGREE)
