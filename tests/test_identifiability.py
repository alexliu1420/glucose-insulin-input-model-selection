import numpy as np

from glucose_id.identifiability import fisher_and_covariance, local_sensitivity
from glucose_id.synthetic import DEFAULT_TRUE_PARAMS, make_synthetic


def test_log_sensitivity_and_fisher_shapes() -> None:
    experiment = make_synthetic(error_model="none", error_scale=0.0, dt=6.0)
    sensitivity = local_sensitivity(
        DEFAULT_TRUE_PARAMS.as_vector(),
        experiment.t,
        experiment.insulin,
        Gb=DEFAULT_TRUE_PARAMS.Gb,
        Ib=DEFAULT_TRUE_PARAMS.Ib,
        log_parameters=True,
    )
    log_output_sensitivity = sensitivity / experiment.glucose_true[:, None]
    fisher, covariance, condition_number, correlation = fisher_and_covariance(
        log_output_sensitivity, sigma=0.01
    )

    assert sensitivity.shape == (experiment.t.size, 4)
    assert fisher.shape == covariance.shape == correlation.shape == (4, 4)
    np.testing.assert_allclose(fisher, fisher.T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(covariance, covariance.T, rtol=1e-12, atol=1e-12)
    assert np.isfinite(condition_number)
    assert condition_number > 1.0


def test_vector_sigma_matches_scalar_sigma() -> None:
    sensitivity = np.arange(20, dtype=float).reshape(5, 4) + 1.0
    scalar = fisher_and_covariance(sensitivity, 2.0)[0]
    vector = fisher_and_covariance(sensitivity, np.full(5, 2.0))[0]
    np.testing.assert_allclose(scalar, vector)
