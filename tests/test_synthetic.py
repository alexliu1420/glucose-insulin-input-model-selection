import numpy as np
import pytest

from glucose_id.estimation import observation_residuals
from glucose_id.model import InsulinInput
from glucose_id.synthetic import (
    DEFAULT_TRUE_PARAMS,
    BiexponentialInputParams,
    BiphasicGammaInsulinInput,
    DelayedTwoLogGaussianInsulinInput,
    GammaInsulinInput,
    LogGaussianInsulinInput,
    biexponential_insulin,
    make_input_information_experiment,
    make_measured_input_experiment,
    make_synthetic,
    single_bolus_insulin,
    two_pulse_biexponential_insulin,
)

MATCHED_PEAK = 80.13629115747865
MATCHED_AUC = 2951.109281858361


def test_synthetic_generation_is_seed_deterministic() -> None:
    first = make_synthetic(seed=17, error_model="lognormal", error_scale=0.02)
    second = make_synthetic(seed=17, error_model="lognormal", error_scale=0.02)

    np.testing.assert_array_equal(first.t, second.t)
    np.testing.assert_array_equal(first.glucose_true, second.glucose_true)
    np.testing.assert_array_equal(first.glucose_observed, second.glucose_observed)


def test_noiseless_generation_matches_forward_model() -> None:
    experiment = make_synthetic(error_model="none", error_scale=0.0)
    np.testing.assert_array_equal(experiment.glucose_observed, experiment.glucose_true)


def test_lognormal_residual_matches_generator_scale() -> None:
    scale = 0.03
    seed = 5
    experiment = make_synthetic(seed=seed, error_model="lognormal", error_scale=scale)
    residual = observation_residuals(
        experiment.glucose_true,
        experiment.glucose_observed,
        error_model="lognormal",
        error_scale=scale,
    )
    expected = -np.random.default_rng(seed).standard_normal(experiment.t.size)
    np.testing.assert_allclose(residual, expected, rtol=1e-12, atol=1e-12)


def test_single_bolus_returns_to_basal() -> None:
    insulin = single_bolus_insulin(DEFAULT_TRUE_PARAMS.Ib, peak=60.0, t_peak=5.0, decay=0.05)
    assert insulin(0.0) == pytest.approx(DEFAULT_TRUE_PARAMS.Ib)
    assert insulin(5.0) == pytest.approx(DEFAULT_TRUE_PARAMS.Ib + 60.0)
    assert insulin(500.0) == pytest.approx(DEFAULT_TRUE_PARAMS.Ib, abs=1e-8)


def test_biexponential_input_is_causal_positive_and_smooth_at_origin() -> None:
    input_params = BiexponentialInputParams(A=115.0, kd=0.035, kr=0.35)
    insulin = biexponential_insulin(10.0, input_params)

    assert insulin(-1.0) == pytest.approx(10.0)
    assert insulin(0.0) == pytest.approx(10.0)
    assert insulin(5.0) > 10.0
    assert input_params.rate_gap == pytest.approx(0.315)


def test_input_information_experiment_pairs_reproducible_observations() -> None:
    params = BiexponentialInputParams(A=115.0, kd=0.035, kr=0.35)
    insulin_times = np.array([0.0, 2.0, 5.0, 10.0, 30.0, 90.0, 180.0])
    first = make_input_information_experiment(
        DEFAULT_TRUE_PARAMS,
        params,
        t_insulin=insulin_times,
        insulin_error_scale=0.05,
        seed=21,
    )
    second = make_input_information_experiment(
        DEFAULT_TRUE_PARAMS,
        params,
        t_insulin=insulin_times,
        insulin_error_scale=0.05,
        seed=21,
    )

    np.testing.assert_array_equal(first.glucose_observed, second.glucose_observed)
    np.testing.assert_array_equal(first.insulin_observed, second.insulin_observed)
    assert np.all(first.insulin_observed > 0)


def test_two_pulse_challenge_matches_first_pulse_before_second() -> None:
    params = BiexponentialInputParams(A=115.0, kd=0.035, kr=0.35)
    first = biexponential_insulin(10.0, params)
    challenge = two_pulse_biexponential_insulin(
        10.0,
        params,
        second_pulse_time=35.0,
        second_pulse_amplitude_fraction=0.55,
    )

    assert challenge(20.0) == pytest.approx(first(20.0))
    assert challenge(50.0) > first(50.0)


@pytest.mark.parametrize(
    "insulin",
    [
        GammaInsulinInput(
            Ib=10.0,
            amplitude=MATCHED_PEAK,
            t_peak=13.547903841225793,
            power=1.0,
        ),
        BiphasicGammaInsulinInput(
            Ib=10.0,
            amplitude=80.13629120747915,
            first_t_peak=5.246231043746169,
            second_delay=8.743718406243614,
            second_t_peak=20.984924174984677,
            second_amplitude_fraction=0.7,
            power=2.0,
        ),
    ],
)
def test_misspecified_generators_match_nominal_peak_and_area(insulin: InsulinInput) -> None:
    time = np.linspace(0.0, 180.0, 200_001)
    above_basal = np.asarray([insulin(value) - 10.0 for value in time])

    assert np.max(above_basal) == pytest.approx(MATCHED_PEAK, rel=1e-6)
    assert np.trapezoid(above_basal, time) == pytest.approx(MATCHED_AUC, rel=1e-6)


@pytest.mark.parametrize(
    "insulin",
    [
        LogGaussianInsulinInput(
            Ib=10.0,
            amplitude=80.13629113665722,
            t_peak=7.577941194403587,
            log_width=1.1,
        ),
        DelayedTwoLogGaussianInsulinInput(
            Ib=10.0,
            amplitude=80.01395247616907,
            time_scale=10.348429081059543,
            first_peak=1.0,
            first_log_width=0.8,
            second_delay=1.5,
            second_peak=1.0,
            second_log_width=0.6,
            second_amplitude_fraction=0.45,
        ),
    ],
)
def test_heldout_shape_generators_match_nominal_peak_and_area(
    insulin: InsulinInput,
) -> None:
    time = np.linspace(0.0, 180.0, 200_001)
    above_basal = np.asarray([insulin(value) - 10.0 for value in time])

    assert insulin(-1.0) == pytest.approx(10.0)
    assert np.max(above_basal) == pytest.approx(MATCHED_PEAK, rel=1e-6)
    assert np.trapezoid(above_basal, time) == pytest.approx(MATCHED_AUC, rel=1e-6)


def test_general_measured_input_experiment_uses_common_random_numbers() -> None:
    first_input = GammaInsulinInput(10.0, MATCHED_PEAK, 13.547903841225793, 1.0)
    second_input = BiphasicGammaInsulinInput(
        10.0,
        80.13629120747915,
        5.246231043746169,
        8.743718406243614,
        20.984924174984677,
        0.7,
        2.0,
    )
    insulin_times = np.array([0.0, 2.0, 5.0, 10.0, 30.0, 90.0, 180.0])
    first = make_measured_input_experiment(
        DEFAULT_TRUE_PARAMS, first_input, t_insulin=insulin_times, seed=31
    )
    second = make_measured_input_experiment(
        DEFAULT_TRUE_PARAMS, second_input, t_insulin=insulin_times, seed=31
    )

    np.testing.assert_allclose(
        np.log(first.glucose_observed / first.glucose_true),
        np.log(second.glucose_observed / second.glucose_true),
    )
    np.testing.assert_allclose(
        np.log(first.insulin_observed / first.insulin_true),
        np.log(second.insulin_observed / second.insulin_true),
    )


def test_invalid_observation_configuration_fails() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        make_synthetic(error_model="not-a-model")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive error_scale"):
        make_synthetic(error_model="lognormal", error_scale=0.0)
