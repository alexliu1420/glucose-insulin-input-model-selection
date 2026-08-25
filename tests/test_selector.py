import numpy as np
import pytest
from scipy.stats import chi2

from glucose_id.selector import rigid_input_lack_of_fit, wilson_interval


def test_lack_of_fit_matches_declared_chi_square_rule() -> None:
    residuals = np.array([1.0, -2.0, 0.5, 1.5, -0.25])
    result = rigid_input_lack_of_fit(
        residuals, fitted_parameter_count=2, alpha=0.01
    )
    expected_statistic = float(residuals @ residuals)
    assert result.statistic == pytest.approx(expected_statistic)
    assert result.degrees_of_freedom == 3
    assert result.p_value == pytest.approx(chi2.sf(expected_statistic, 3))
    assert result.select_flexible == (result.p_value < 0.01)


def test_lack_of_fit_rejects_invalid_reference_specification() -> None:
    with pytest.raises(ValueError, match="degrees of freedom"):
        rigid_input_lack_of_fit([1.0, 2.0], fitted_parameter_count=2, alpha=0.01)
    with pytest.raises(ValueError, match="alpha"):
        rigid_input_lack_of_fit([1.0, 2.0], fitted_parameter_count=1, alpha=1.0)


@pytest.mark.parametrize(
    ("successes", "expected"),
    [
        (0, (0.0, 0.2424940067)),
        (12, (0.7575059933, 1.0)),
    ],
)
def test_wilson_interval_matches_pilot_extremes(
    successes: int, expected: tuple[float, float]
) -> None:
    assert wilson_interval(successes, 12) == pytest.approx(expected)


def test_wilson_interval_rejects_invalid_counts() -> None:
    with pytest.raises(ValueError, match="0 <= successes"):
        wilson_interval(2, 1)
