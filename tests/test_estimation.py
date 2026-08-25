import numpy as np
import pytest

from glucose_id.estimation import fit_global, fit_least_squares, fit_multistart
from glucose_id.model import SI_PARAMETERS
from glucose_id.synthetic import DEFAULT_TRUE_PARAMS, make_synthetic, single_bolus_insulin
from glucose_id.uncertainty import local_log_wald_intervals

BOUNDS = [
    (1e-3, 1e-1),
    (1e-3, 1e-1),
    (1e-6, 1e-3),
    (150.0, 400.0),
]


def test_noiseless_local_recovery_from_perturbed_start() -> None:
    true = DEFAULT_TRUE_PARAMS
    experiment = make_synthetic(error_model="none", error_scale=0.0, dt=3.0)
    theta0 = true.as_vector() * np.array([1.2, 0.8, 1.15, 0.95])

    result = fit_least_squares(
        experiment.t,
        experiment.insulin,
        experiment.glucose_observed,
        Gb=true.Gb,
        Ib=true.Ib,
        theta0=theta0,
        bounds=BOUNDS,
        error_model=experiment.error_model,
        error_scale=experiment.error_scale,
    )

    assert result.success, result.message
    np.testing.assert_allclose(result.theta, true.as_vector(), rtol=5e-3, atol=0.0)


def test_local_fit_preserves_bounds() -> None:
    true = DEFAULT_TRUE_PARAMS
    experiment = make_synthetic(error_model="none", error_scale=0.0, dt=6.0)
    tight_bounds = [(0.02, 0.03), (0.02, 0.03), (1e-5, 2e-5), (250.0, 300.0)]

    result = fit_least_squares(
        experiment.t,
        experiment.insulin,
        experiment.glucose_observed,
        Gb=true.Gb,
        Ib=true.Ib,
        theta0=[0.025, 0.025, 1.5e-5, 275.0],
        bounds=tight_bounds,
        error_model=experiment.error_model,
        error_scale=experiment.error_scale,
    )

    lower = np.asarray([item[0] for item in tight_bounds])
    upper = np.asarray([item[1] for item in tight_bounds])
    assert np.all(result.theta >= lower)
    assert np.all(result.theta <= upper)


def test_si_parameterization_recovers_noiseless_truth() -> None:
    true = DEFAULT_TRUE_PARAMS
    experiment = make_synthetic(error_model="none", error_scale=0.0, dt=4.0)
    si_bounds = [BOUNDS[0], BOUNDS[1], (1e-5, 1e-2), BOUNDS[3]]
    result = fit_least_squares(
        experiment.t,
        experiment.insulin,
        experiment.glucose_observed,
        Gb=true.Gb,
        Ib=true.Ib,
        theta0=true.as_vector(SI_PARAMETERS) * np.array([1.1, 0.9, 1.2, 0.98]),
        bounds=si_bounds,
        error_model=experiment.error_model,
        error_scale=experiment.error_scale,
        free=SI_PARAMETERS,
    )

    assert result.success
    np.testing.assert_allclose(result.theta, true.as_vector(SI_PARAMETERS), rtol=5e-3)
    assert result.p3 == pytest.approx(true.p3, rel=5e-3)


def test_multistart_is_deterministic_and_selects_minimum_cost() -> None:
    true = DEFAULT_TRUE_PARAMS
    experiment = make_synthetic(error_model="lognormal", error_scale=0.01, dt=6.0, seed=7)
    kwargs = {
        "Gb": true.Gb,
        "Ib": true.Ib,
        "bounds": BOUNDS,
        "error_model": experiment.error_model,
        "error_scale": experiment.error_scale,
        "n_starts": 3,
        "seed": 12,
    }
    first = fit_multistart(
        experiment.t, experiment.insulin, experiment.glucose_observed, **kwargs
    )
    second = fit_multistart(
        experiment.t, experiment.insulin, experiment.glucose_observed, **kwargs
    )

    np.testing.assert_allclose(first.initial_points, second.initial_points)
    np.testing.assert_allclose(first.best.theta, second.best.theta)
    assert first.best.cost == min(fit.cost for fit in first.fits if fit.success)
    assert 0.0 <= first.convergence_fraction <= 1.0


def test_local_intervals_include_derived_si() -> None:
    true = DEFAULT_TRUE_PARAMS
    experiment = make_synthetic(error_model="lognormal", error_scale=0.01, dt=4.0, seed=4)
    fit = fit_least_squares(
        experiment.t,
        experiment.insulin,
        experiment.glucose_observed,
        Gb=true.Gb,
        Ib=true.Ib,
        theta0=true.as_vector(),
        bounds=BOUNDS,
        error_model=experiment.error_model,
        error_scale=experiment.error_scale,
    )
    uncertainty = local_log_wald_intervals(
        fit,
        experiment.t,
        experiment.insulin,
        Gb=true.Gb,
        Ib=true.Ib,
        error_model=experiment.error_model,
        error_scale=experiment.error_scale,
    )

    assert set(uncertainty.intervals) == {"SG", "p2", "p3", "G0", "SI"}
    assert uncertainty.intervals["SI"][0] < fit.SI < uncertainty.intervals["SI"][1]
    assert np.all(np.isfinite(uncertainty.covariance_log))


@pytest.mark.slow
def test_frozen_noisy_global_smoke_thresholds() -> None:
    true = DEFAULT_TRUE_PARAMS
    insulin = single_bolus_insulin(true.Ib, peak=60.0, t_peak=5.0, decay=0.05)
    experiment = make_synthetic(
        true,
        error_model="lognormal",
        error_scale=0.01,
        insulin=insulin,
        seed=1,
    )

    result = fit_global(
        experiment.t,
        experiment.insulin,
        experiment.glucose_observed,
        Gb=true.Gb,
        Ib=true.Ib,
        bounds=BOUNDS,
        error_model=experiment.error_model,
        error_scale=experiment.error_scale,
        seed=1,
        maxiter=35,
        popsize=6,
    )

    rmse = np.sqrt(np.mean((result.glucose_predicted - experiment.glucose_observed) ** 2))
    assert result.success, result.message
    assert rmse < 0.05 * np.mean(experiment.glucose_observed)
    assert result.named["SG"] == pytest.approx(true.SG, rel=0.25)
    assert result.named["G0"] == pytest.approx(true.G0, rel=0.10)
    assert result.SI == pytest.approx(true.SI, rel=0.30)
