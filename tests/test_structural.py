import numpy as np

from glucose_id.model import simulate_states
from glucose_id.structural import (
    coefficient_map_is_injective,
    known_input_regression,
    verify_known_input_elimination,
)
from glucose_id.synthetic import DEFAULT_TRUE_PARAMS, single_bolus_insulin


def test_symbolic_known_input_elimination_is_exact() -> None:
    assert verify_known_input_elimination()


def test_normalized_coefficient_map_is_injective() -> None:
    assert coefficient_map_is_injective()


def test_exact_trajectory_satisfies_full_rank_input_output_relation() -> None:
    params = DEFAULT_TRUE_PARAMS
    time = np.linspace(0.0, 180.0, 361)
    insulin = single_bolus_insulin(params.Ib)
    states = simulate_states(params, time, insulin, rtol=1e-11, atol=1e-13)
    glucose = states[:, 0]
    remote = states[:, 1]
    insulin_values = np.asarray([insulin(value) for value in time])
    input_above_basal = insulin_values - params.Ib

    glucose_dot = -(params.SG + remote) * glucose + params.SG * params.Gb
    remote_dot = -params.p2 * remote + params.p3 * input_above_basal
    glucose_ddot = -(params.SG + remote) * glucose_dot - remote_dot * glucose
    design, target = known_input_regression(
        glucose,
        glucose_dot,
        glucose_ddot,
        input_above_basal,
        Gb=params.Gb,
    )
    beta, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)

    assert rank == 4
    np.testing.assert_allclose(
        beta,
        [params.SG, params.p2, params.p2 * params.SG, params.p3],
        rtol=2e-7,
        atol=1e-11,
    )
    np.testing.assert_allclose(beta[2], beta[0] * beta[1], rtol=2e-7, atol=1e-11)


def test_known_input_regression_rejects_mismatched_arrays() -> None:
    with np.testing.assert_raises(ValueError):
        known_input_regression(
            np.ones(4),
            np.ones(3),
            np.ones(4),
            np.ones(4),
            Gb=90.0,
        )
