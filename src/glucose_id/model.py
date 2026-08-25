"""Bergman glucose minimal model with an exogenous insulin trajectory.

Each study must declare whether that trajectory is prescribed, measured, interpolated, or latent;
the simulator itself does not equate those information sets.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.integrate import solve_ivp

InsulinInput = Callable[[float], float]
FREE_PARAMETERS = ("SG", "p2", "p3", "G0")
SI_PARAMETERS = ("SG", "p2", "SI", "G0")
SUPPORTED_PARAMETERIZATIONS = (FREE_PARAMETERS, SI_PARAMETERS)


def _finite_scalar(name: str, value: float, *, positive: bool = True) -> None:
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class MinimalModelParams:
    """Parameters for the glucose minimal model.

    Units
    -----
    SG, p2
        1/min.
    p3
        mL/(microU min^2), so ``SI = p3 / p2`` has units mL/(microU min).
    G0, Gb
        mg/dL.
    Ib
        microU/mL.
    """

    SG: float
    p2: float
    p3: float
    G0: float
    Gb: float
    Ib: float

    def __post_init__(self) -> None:
        for name in ("SG", "p2", "p3", "G0", "Gb"):
            _finite_scalar(name, float(getattr(self, name)))
        _finite_scalar("Ib", float(self.Ib), positive=False)
        if self.Ib < 0:
            raise ValueError("Ib must be non-negative")

    @property
    def SI(self) -> float:
        """Derived insulin sensitivity, ``p3 / p2``."""

        return self.p3 / self.p2

    def as_vector(self, free: Sequence[str] = FREE_PARAMETERS) -> np.ndarray:
        parameter_names = tuple(free)
        if parameter_names not in SUPPORTED_PARAMETERIZATIONS:
            raise ValueError(f"unsupported parameterization: {parameter_names}")
        return np.asarray([getattr(self, name) for name in parameter_names], dtype=float)

    @classmethod
    def from_vector(
        cls,
        theta: Sequence[float],
        *,
        Gb: float,
        Ib: float,
        free: Sequence[str] = FREE_PARAMETERS,
    ) -> MinimalModelParams:
        if len(theta) != len(free):
            raise ValueError("theta and free must have the same length")
        parameter_names = tuple(free)
        if parameter_names not in SUPPORTED_PARAMETERIZATIONS:
            raise ValueError(f"unsupported parameterization: {parameter_names}")
        values = dict(zip(parameter_names, np.asarray(theta, dtype=float), strict=True))
        if "SI" in values:
            values["p3"] = values.pop("SI") * values["p2"]
        return cls(Gb=Gb, Ib=Ib, **values)


def validate_time_grid(t: Sequence[float]) -> np.ndarray:
    grid = np.asarray(t, dtype=float)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("t must be a one-dimensional grid with at least two points")
    if not np.all(np.isfinite(grid)):
        raise ValueError("t must contain only finite values")
    if np.any(np.diff(grid) <= 0):
        raise ValueError("t must be strictly increasing")
    return grid


def simulate_states(
    params: MinimalModelParams,
    t: Sequence[float],
    insulin: InsulinInput,
    *,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> np.ndarray:
    """Return glucose and remote insulin-action states on ``t`` as shape ``(n, 2)``."""

    grid = validate_time_grid(t)
    _finite_scalar("rtol", rtol)
    _finite_scalar("atol", atol)

    def rhs(time: float, state: np.ndarray) -> tuple[float, float]:
        glucose, remote_action = state
        insulin_value = float(insulin(time))
        if not np.isfinite(insulin_value) or insulin_value < 0:
            raise ValueError("insulin input must be finite and non-negative")
        d_glucose = -(params.SG + remote_action) * glucose + params.SG * params.Gb
        d_remote = -params.p2 * remote_action + params.p3 * (insulin_value - params.Ib)
        return d_glucose, d_remote

    declared_breakpoints = np.asarray(getattr(insulin, "breakpoints", []), dtype=float)
    if declared_breakpoints.ndim != 1 or np.any(~np.isfinite(declared_breakpoints)):
        raise ValueError("input breakpoints must be a finite one-dimensional sequence")
    internal_breakpoints = declared_breakpoints[
        (declared_breakpoints > grid[0]) & (declared_breakpoints < grid[-1])
    ]
    if internal_breakpoints.size and np.any(np.diff(internal_breakpoints) <= 0):
        raise ValueError("input breakpoints must be strictly increasing")

    segment_edges = np.concatenate(([grid[0]], internal_breakpoints, [grid[-1]]))
    states = np.empty((grid.size, 2), dtype=float)
    states[0] = (params.G0, 0.0)
    current_state = states[0].copy()
    for left, right in pairwise(segment_edges):
        target_indices = np.flatnonzero((grid > left) & (grid <= right))
        target_times = grid[target_indices]
        evaluation_times = np.unique(np.concatenate((target_times, [right])))
        solution = solve_ivp(
            rhs,
            t_span=(float(left), float(right)),
            y0=current_state,
            t_eval=evaluation_times,
            method="LSODA",
            rtol=rtol,
            atol=atol,
        )
        if not solution.success:
            raise RuntimeError(f"ODE integration failed: {solution.message}")
        if solution.y.shape != (2, evaluation_times.size) or not np.all(
            np.isfinite(solution.y)
        ):
            raise RuntimeError("ODE integration returned invalid state output")
        current_state = solution.y[:, -1]
        if target_indices.size:
            positions = np.searchsorted(evaluation_times, target_times)
            states[target_indices] = solution.y[:, positions].T
    return states


def simulate(
    params: MinimalModelParams,
    t: Sequence[float],
    insulin: InsulinInput,
    *,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> np.ndarray:
    """Return the observed glucose state on ``t``."""

    return simulate_states(params, t, insulin, rtol=rtol, atol=atol)[:, 0]


def predict_glucose(
    theta: Sequence[float],
    t: Sequence[float],
    insulin: InsulinInput,
    *,
    Gb: float,
    Ib: float,
    free: Sequence[str] = FREE_PARAMETERS,
) -> np.ndarray:
    """Map a free-parameter vector to a glucose trajectory."""

    params = MinimalModelParams.from_vector(theta, Gb=Gb, Ib=Ib, free=free)
    return simulate(params, t, insulin)
