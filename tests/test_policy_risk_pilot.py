"""Qualification tests for the P1-S1 estimator-policy risk pilot."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


def _load_module():
    project = Path(__file__).resolve().parents[1]
    study = project / "studies" / "p1_s1_input_information"
    sys.path.insert(0, str(study))
    path = study / "policy_risk_pilot.py"
    spec = importlib.util.spec_from_file_location("policy_risk_pilot_tested", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_convex_mixture_has_declared_endpoints_and_breakpoint() -> None:
    module = _load_module()

    class Endpoint:
        def __init__(self, slope: float, breakpoints: list[float]) -> None:
            self.slope = slope
            self.breakpoints = np.asarray(breakpoints)

        def __call__(self, time: float) -> float:
            return 10.0 + self.slope * time

    exact = Endpoint(1.0, [])
    biphasic = Endpoint(3.0, [8.5])
    zero = module.ConvexMixtureInsulinInput(10.0, exact, biphasic, 0.0)
    middle = module.ConvexMixtureInsulinInput(10.0, exact, biphasic, 0.25)
    one = module.ConvexMixtureInsulinInput(10.0, exact, biphasic, 1.0)
    assert zero(2.0) == exact(2.0)
    assert one(2.0) == biphasic(2.0)
    assert middle(2.0) == pytest.approx(13.0)
    assert np.array_equal(middle.breakpoints, np.asarray([8.5]))


def test_policy_losses_keep_components_separate_from_si() -> None:
    module = _load_module()
    truth = {"SG": 2.0, "p2": 4.0, "p3": 8.0, "G0": 16.0, "SI": 2.0}
    record = {
        "estimate": {"SG": 4.0, "p2": 2.0, "p3": 4.0, "G0": 16.0, "SI": 2.0},
        "challenge": {"rmse": 3.0},
    }
    losses = module._losses(record, truth)
    assert losses["SI"] == 0.0
    assert losses["component_composite"] > 0.0
    assert losses["challenge_mse"] == 9.0


def test_paired_bootstrap_is_deterministic_and_contains_mean() -> None:
    module = _load_module()
    values = np.asarray([-2.0, -1.0, 1.0, 2.0])
    first = module._bootstrap_mean_interval(
        values, confidence=0.95, replicates=2000, rng=np.random.default_rng(12)
    )
    second = module._bootstrap_mean_interval(
        values, confidence=0.95, replicates=2000, rng=np.random.default_rng(12)
    )
    assert first == second
    assert first[0] <= np.mean(values) <= first[1]
