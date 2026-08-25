import numpy as np
import pytest

from glucose_id.model import SI_PARAMETERS, MinimalModelParams, simulate, simulate_states


def test_basal_equilibrium_is_constant() -> None:
    params = MinimalModelParams(SG=0.02, p2=0.03, p3=1e-5, G0=90.0, Gb=90.0, Ib=10.0)
    time = np.linspace(0.0, 180.0, 91)

    states = simulate_states(params, time, lambda _: params.Ib)

    np.testing.assert_allclose(states[:, 0], params.Gb, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(states[:, 1], 0.0, rtol=0.0, atol=1e-12)


def test_observed_state_matches_full_state() -> None:
    params = MinimalModelParams(SG=0.02, p2=0.03, p3=1e-5, G0=180.0, Gb=90.0, Ib=10.0)
    time = np.linspace(0.0, 60.0, 31)
    insulin = lambda _: params.Ib

    np.testing.assert_allclose(simulate(params, time, insulin), simulate_states(params, time, insulin)[:, 0])


@pytest.mark.parametrize(
    "time",
    [np.array([0.0]), np.array([0.0, 0.0]), np.array([0.0, np.nan]), np.array([[0.0, 1.0]])],
)
def test_invalid_time_grids_fail(time: np.ndarray) -> None:
    params = MinimalModelParams(SG=0.02, p2=0.03, p3=1e-5, G0=90.0, Gb=90.0, Ib=10.0)
    with pytest.raises(ValueError):
        simulate(params, time, lambda _: params.Ib)


def test_invalid_parameters_fail() -> None:
    with pytest.raises(ValueError, match="p2"):
        MinimalModelParams(SG=0.02, p2=0.0, p3=1e-5, G0=90.0, Gb=90.0, Ib=10.0)
    with pytest.raises(ValueError, match="Ib"):
        MinimalModelParams(SG=0.02, p2=0.03, p3=1e-5, G0=90.0, Gb=90.0, Ib=-1.0)


def test_si_and_units_are_consistent_with_definition() -> None:
    params = MinimalModelParams(SG=0.02, p2=0.025, p3=1.25e-5, G0=90.0, Gb=90.0, Ib=10.0)
    assert params.SI == pytest.approx(5e-4)


def test_si_parameter_vector_round_trip() -> None:
    params = MinimalModelParams(SG=0.02, p2=0.025, p3=1.25e-5, G0=180.0, Gb=90.0, Ib=10.0)
    restored = MinimalModelParams.from_vector(
        params.as_vector(SI_PARAMETERS), Gb=params.Gb, Ib=params.Ib, free=SI_PARAMETERS
    )
    assert restored == params
