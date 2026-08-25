import numpy as np
import pytest

from glucose_id.estimation import fit_least_squares
from glucose_id.input_estimation import (
    JOINT_PARAMETERS,
    fit_biexponential_input,
    fit_joint_least_squares,
)
from glucose_id.model import InsulinInput, simulate
from glucose_id.synthetic import (
    DEFAULT_TRUE_PARAMS,
    BiexponentialInputParams,
    BiphasicGammaInsulinInput,
    GammaInsulinInput,
    biexponential_insulin,
    insulin_from_samples,
    make_input_information_experiment,
    two_pulse_biexponential_insulin,
)
from glucose_id.uncertainty import joint_log_wald_intervals, latent_glucose_confidence_band

PHYSIOLOGY_BOUNDS = [(1e-3, 1e-1), (1e-3, 1e-1), (1e-6, 1e-3), (150.0, 400.0)]
INPUT_BOUNDS = [(10.0, 500.0), (0.005, 0.2), (0.01, 1.0)]
MISSPECIFIED_INPUTS: tuple[InsulinInput, ...] = (
    GammaInsulinInput(10.0, 80.13629115747865, 13.547903841225793, 1.0),
    BiphasicGammaInsulinInput(
        10.0,
        80.13629120747915,
        5.246231043746169,
        8.743718406243614,
        20.984924174984677,
        0.7,
        2.0,
    ),
)


@pytest.mark.parametrize("insulin", MISSPECIFIED_INPUTS)
def test_oracle_estimator_recovers_truth_for_alternative_inputs(insulin: InsulinInput) -> None:
    true = DEFAULT_TRUE_PARAMS
    time = np.linspace(0.0, 180.0, 46)
    glucose = simulate(true, time, insulin)
    result = fit_least_squares(
        time,
        insulin,
        glucose,
        Gb=true.Gb,
        Ib=true.Ib,
        theta0=true.as_vector() * np.asarray([1.02, 0.98, 1.02, 0.995]),
        bounds=PHYSIOLOGY_BOUNDS,
        error_model="lognormal",
        error_scale=0.01,
    )

    assert result.success
    np.testing.assert_allclose(result.theta, true.as_vector(), rtol=2e-4)


def test_input_only_exact_sample_recovery() -> None:
    true = DEFAULT_TRUE_PARAMS
    input_true = BiexponentialInputParams(A=115.0, kd=0.035, kr=0.35)
    input_function = biexponential_insulin(true.Ib, input_true)
    time = np.array([0, 2, 4, 6, 8, 10, 14, 20, 30, 50, 80, 120, 180], dtype=float)
    observed = np.asarray([input_function(value) for value in time])
    theta_true = np.asarray([input_true.A, input_true.kd, input_true.rate_gap])
    result = fit_biexponential_input(
        time,
        observed,
        Ib=true.Ib,
        theta0=theta_true * np.asarray([1.05, 0.95, 1.05]),
        bounds=INPUT_BOUNDS,
        error_scale=0.05,
    )

    assert result.success
    np.testing.assert_allclose(result.theta, theta_true, rtol=2e-4)
    assert np.all(np.isfinite(result.covariance_log))


def test_plugin_recovers_truth_when_generator_uses_same_interpolant() -> None:
    """Positive control: the plug-in estimator is unbiased under its own input model."""

    true = DEFAULT_TRUE_PARAMS
    input_true = BiexponentialInputParams(A=115.0, kd=0.035, kr=0.35)
    smooth_input = biexponential_insulin(true.Ib, input_true)
    t_glucose = np.linspace(0.0, 180.0, 46)
    t_insulin = np.array(
        [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 180],
        dtype=float,
    )
    sampled = np.asarray([smooth_input(value) for value in t_insulin])
    plugin_input = insulin_from_samples(t_insulin, sampled)
    glucose = simulate(true, t_glucose, plugin_input)
    result = fit_least_squares(
        t_glucose,
        plugin_input,
        glucose,
        Gb=true.Gb,
        Ib=true.Ib,
        theta0=true.as_vector() * np.array([1.05, 0.95, 1.05, 0.99]),
        bounds=PHYSIOLOGY_BOUNDS,
        error_model="lognormal",
        error_scale=0.01,
    )

    assert result.success
    np.testing.assert_allclose(result.theta, true.as_vector(), rtol=2e-4)
    assert result.SI == pytest.approx(true.SI, rel=2e-4)


def test_joint_exact_trajectory_recovery() -> None:
    true = DEFAULT_TRUE_PARAMS
    input_true = BiexponentialInputParams(A=115.0, kd=0.035, kr=0.35)
    insulin_function = biexponential_insulin(true.Ib, input_true)
    t_glucose = np.linspace(0.0, 180.0, 46)
    t_insulin = np.array(
        [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 180],
        dtype=float,
    )
    glucose = simulate(true, t_glucose, insulin_function)
    insulin = np.asarray([insulin_function(value) for value in t_insulin])
    theta_true = np.concatenate(
        (true.as_vector(), [input_true.A, input_true.kd, input_true.rate_gap])
    )
    result = fit_joint_least_squares(
        t_glucose,
        glucose,
        t_insulin,
        insulin,
        Gb=true.Gb,
        Ib=true.Ib,
        theta0=theta_true * np.array([1.05, 0.95, 1.05, 0.99, 1.05, 0.95, 1.05]),
        bounds=[*PHYSIOLOGY_BOUNDS, *INPUT_BOUNDS],
        glucose_error_scale=0.01,
        insulin_error_scale=0.05,
    )

    assert result.success
    assert result.free == JOINT_PARAMETERS
    np.testing.assert_allclose(result.theta, theta_true, rtol=2e-3)
    assert result.SI == pytest.approx(true.SI, rel=2e-3)
    assert np.all(np.isfinite(result.covariance_log))


def test_joint_noisy_fit_returns_valid_ordered_input() -> None:
    true = DEFAULT_TRUE_PARAMS
    input_true = BiexponentialInputParams(A=115.0, kd=0.035, kr=0.35)
    times = np.array([0, 2, 4, 6, 10, 14, 20, 30, 50, 80, 120, 180], dtype=float)
    experiment = make_input_information_experiment(
        true,
        input_true,
        t_insulin=times,
        insulin_error_scale=0.05,
        seed=9,
    )
    theta_true = np.concatenate(
        (true.as_vector(), [input_true.A, input_true.kd, input_true.rate_gap])
    )
    result = fit_joint_least_squares(
        experiment.t_glucose,
        experiment.glucose_observed,
        experiment.t_insulin,
        experiment.insulin_observed,
        Gb=true.Gb,
        Ib=true.Ib,
        theta0=theta_true,
        bounds=[*PHYSIOLOGY_BOUNDS, *INPUT_BOUNDS],
        glucose_error_scale=experiment.glucose_error_scale,
        insulin_error_scale=experiment.insulin_error_scale,
    )

    assert result.success
    assert result.input_params.kr > result.input_params.kd > 0
    assert result.fisher_condition_number > 1.0

    intervals = joint_log_wald_intervals(result)
    assert set(intervals) == {"SG", "p2", "p3", "G0", "SI"}
    assert intervals["SI"][0] < result.SI < intervals["SI"][1]

    challenge = two_pulse_biexponential_insulin(
        true.Ib,
        input_true,
        second_pulse_time=35.0,
        second_pulse_amplitude_fraction=0.55,
    )
    band = latent_glucose_confidence_band(
        result.physiology_theta,
        result.covariance_log[:4, :4],
        experiment.t_glucose,
        challenge,
        Gb=true.Gb,
        Ib=true.Ib,
    )
    assert np.all(band.lower <= band.predicted)
    assert np.all(band.predicted <= band.upper)
