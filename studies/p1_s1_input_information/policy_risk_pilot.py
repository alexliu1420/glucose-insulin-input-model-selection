"""Run the frozen P1-S1 transition-cell estimator-policy risk pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import tomllib
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from flexible_input_pilot import (
    PARAMETER_NAMES,
    _exact_representation_checks,
    _make_generators,
    _record,
)
from scipy.stats import chi2, spearmanr

from glucose_id.estimation import fit_multistart
from glucose_id.flexible_input import fit_flexible_joint_multistart
from glucose_id.input_estimation import (
    fit_biexponential_input_multistart,
    fit_joint_multistart,
)
from glucose_id.model import InsulinInput, MinimalModelParams, simulate
from glucose_id.synthetic import (
    BiexponentialInputParams,
    biexponential_insulin,
    insulin_from_samples,
    make_measured_input_experiment,
    two_pulse_biexponential_insulin,
)

STUDY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STUDY_ROOT.parents[1]
DEFAULT_SOURCE_CONFIG = STUDY_ROOT / "config" / "flexible_input_pilot.toml"
DEFAULT_BOUNDARY_CONFIG = STUDY_ROOT / "config" / "graded_boundary_probe.toml"
DEFAULT_BOUNDARY_RESULT = PROJECT_ROOT / "results" / "p1_s1_graded_boundary_probe.json"
DEFAULT_CONFIG = STUDY_ROOT / "config" / "policy_risk_pilot.toml"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "p1_s1_policy_risk_pilot.json"
POLICIES = ("plugin_linear", "rigid_joint", "flexible_joint", "selected_joint")
PRIMARY_LOSSES = ("component_composite", "SI", "challenge_mse")


@dataclass(frozen=True)
class ConvexMixtureInsulinInput:
    """Above-basal convex path between two already matched input endpoints."""

    Ib: float
    exact: InsulinInput
    biphasic: InsulinInput
    severity: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.Ib) or self.Ib < 0:
            raise ValueError("Ib must be finite and non-negative")
        if not np.isfinite(self.severity) or not 0.0 <= self.severity <= 1.0:
            raise ValueError("severity must lie in [0, 1]")

    @property
    def breakpoints(self) -> np.ndarray:
        values = []
        for endpoint in (self.exact, self.biphasic):
            values.extend(np.asarray(getattr(endpoint, "breakpoints", []), dtype=float))
        return np.unique(values)

    def __call__(self, time: float) -> float:
        exact_above = self.exact(time) - self.Ib
        biphasic_above = self.biphasic(time) - self.Ib
        return float(
            self.Ib
            + (1.0 - self.severity) * exact_above
            + self.severity * biphasic_above
        )


def _cell_name(severity: float, noise: float) -> str:
    return f"severity={severity:.3f}|noise={noise:.3f}"


def _expected_transition_cells(
    boundary_config: dict[str, object], boundary_result: dict[str, object]
) -> set[tuple[float, float]]:
    expected: set[tuple[float, float]] = set()
    targets = boundary_config["interpretation"]["transition_probabilities"]
    severities = [float(value) for value in boundary_config["probe"]["severity"]]
    for noise in boundary_config["probe"]["insulin_error_scales"]:
        fractions = {
            severity: boundary_result["summary"]["groups"][
                _cell_name(severity, float(noise))
            ]["flexible_fraction"]
            for severity in severities
        }
        selected = {severities[0], severities[-1]}
        for target in targets:
            for lower, upper in pairwise(severities):
                if fractions[lower] < target <= fractions[upper]:
                    selected.update((lower, upper))
                    break
        expected.update((severity, float(noise)) for severity in selected)
    return expected


def _losses(record: dict[str, object], truth: dict[str, float]) -> dict[str, float]:
    parameter_losses = {
        parameter: float(np.log(record["estimate"][parameter] / truth[parameter]) ** 2)
        for parameter in PARAMETER_NAMES
    }
    parameter_losses["component_composite"] = float(
        np.mean([parameter_losses[name] for name in ("SG", "p2", "p3")])
    )
    parameter_losses["challenge_mse"] = float(record["challenge"]["rmse"] ** 2)
    return parameter_losses


def _bootstrap_mean_interval(
    values: np.ndarray,
    *,
    confidence: float,
    replicates: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    if values.ndim != 1 or values.size < 2 or np.any(~np.isfinite(values)):
        raise ValueError("bootstrap values must be a finite vector of length at least two")
    indices = rng.integers(0, values.size, size=(replicates, values.size))
    means = np.mean(values[indices], axis=1)
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(means, tail)), float(np.quantile(means, 1.0 - tail))


def summarize(
    records: list[dict[str, object]],
    truth: dict[str, float],
    config: dict[str, object],
) -> dict[str, object]:
    analysis = config["analysis"]
    rng = np.random.default_rng(analysis["paired_bootstrap_seed"])
    cell_summaries: dict[str, object] = {}
    record_lookup = {
        (
            record["seed"],
            float(record["severity"]),
            float(record["insulin_error_scale"]),
            record["estimator"],
        ): record
        for record in records
    }
    cell_risks: dict[tuple[float, float], dict[str, dict[str, float]]] = {}

    for cell in config["experiment"]["cells"]:
        severity = float(cell["severity"])
        noise = float(cell["insulin_error_scale"])
        name = _cell_name(severity, noise)
        subset = [
            record
            for record in records
            if record["severity"] == severity
            and record["insulin_error_scale"] == noise
        ]
        seeds = sorted({record["seed"] for record in subset})
        losses_by_policy = {
            policy: np.asarray(
                [
                    list(
                        _losses(
                            record_lookup[(seed, severity, noise, policy)], truth
                        ).values()
                    )
                    for seed in seeds
                ]
            )
            for policy in POLICIES
        }
        loss_names = list(
            _losses(record_lookup[(seeds[0], severity, noise, POLICIES[0])], truth)
        )
        risks: dict[str, dict[str, float]] = {}
        policy_summary: dict[str, object] = {}
        for policy in POLICIES:
            policy_records = [record_lookup[(seed, severity, noise, policy)] for seed in seeds]
            policy_losses = losses_by_policy[policy]
            risks[policy] = {
                outcome: float(np.mean(policy_losses[:, index]))
                for index, outcome in enumerate(loss_names)
            }
            policy_summary[policy] = {
                "replicates": len(seeds),
                "fit_success_fraction": float(
                    np.mean([record["success"] for record in policy_records])
                ),
                "mean_start_convergence_fraction": float(
                    np.mean(
                        [record["start_convergence_fraction"] for record in policy_records]
                    )
                ),
                "near_bound_fraction": float(
                    np.mean([record["near_bound"] for record in policy_records])
                ),
                "risk": risks[policy],
                "median_absolute_relative_error": {
                    parameter: float(
                        np.median(
                            [
                                abs(
                                    record["estimate"][parameter] / truth[parameter]
                                    - 1.0
                                )
                                for record in policy_records
                            ]
                        )
                    )
                    for parameter in PARAMETER_NAMES
                },
                "mean_challenge_rmse": float(
                    np.mean([record["challenge"]["rmse"] for record in policy_records])
                ),
                "median_challenge_rmse": float(
                    np.median([record["challenge"]["rmse"] for record in policy_records])
                ),
            }
        cell_risks[(severity, noise)] = risks

        regret: dict[str, object] = {}
        for outcome in PRIMARY_LOSSES:
            best_policy = min(POLICIES, key=lambda policy: risks[policy][outcome])
            best_risk = risks[best_policy][outcome]
            regret[outcome] = {
                "best_policy": best_policy,
                "best_risk": best_risk,
                "by_policy": {
                    policy: float(risks[policy][outcome] - best_risk)
                    for policy in POLICIES
                },
            }

        paired: dict[str, object] = {}
        selected_losses = losses_by_policy["selected_joint"]
        for comparator in ("rigid_joint", "flexible_joint", "plugin_linear"):
            comparator_losses = losses_by_policy[comparator]
            outcome_results: dict[str, object] = {}
            for outcome in PRIMARY_LOSSES:
                index = loss_names.index(outcome)
                differences = selected_losses[:, index] - comparator_losses[:, index]
                interval = _bootstrap_mean_interval(
                    differences,
                    confidence=analysis["confidence"],
                    replicates=analysis["paired_bootstrap_replicates"],
                    rng=rng,
                )
                outcome_results[outcome] = {
                    "mean_difference": float(np.mean(differences)),
                    "percentile_interval": list(interval),
                    "negative_favors_selected": True,
                }
            paired[f"selected_minus_{comparator}"] = outcome_results

        selected_records = [
            record_lookup[(seed, severity, noise, "selected_joint")] for seed in seeds
        ]
        cell_summaries[name] = {
            "replicates": len(seeds),
            "flexible_selection_fraction": float(
                np.mean(
                    [record["selected_kind"] == "flexible_joint" for record in selected_records]
                )
            ),
            "policies": policy_summary,
            "empirical_regret": regret,
            "paired_selected_contrasts": paired,
        }

    relationships: dict[str, object] = {}
    for noise in sorted({float(cell["insulin_error_scale"]) for cell in config["experiment"]["cells"]}):
        pairs = [
            (float(cell["severity"]), float(cell["insulin_error_scale"]))
            for cell in config["experiment"]["cells"]
            if float(cell["insulin_error_scale"]) == noise
        ]
        statistics: list[float] = []
        outcomes = {
            "rigid_component_loss": [],
            "rigid_SI_loss": [],
            "rigid_challenge_mse": [],
            "flexible_advantage_component": [],
            "flexible_advantage_challenge": [],
        }
        for severity, _ in pairs:
            seeds = sorted(
                {
                    record["seed"]
                    for record in records
                    if record["severity"] == severity
                    and record["insulin_error_scale"] == noise
                }
            )
            for seed in seeds:
                rigid = record_lookup[(seed, severity, noise, "rigid_joint")]
                flexible = record_lookup[(seed, severity, noise, "flexible_joint")]
                rigid_losses = _losses(rigid, truth)
                flexible_losses = _losses(flexible, truth)
                statistics.append(float(rigid["rigid_input_statistic"]))
                outcomes["rigid_component_loss"].append(
                    rigid_losses["component_composite"]
                )
                outcomes["rigid_SI_loss"].append(rigid_losses["SI"])
                outcomes["rigid_challenge_mse"].append(rigid_losses["challenge_mse"])
                outcomes["flexible_advantage_component"].append(
                    rigid_losses["component_composite"]
                    - flexible_losses["component_composite"]
                )
                outcomes["flexible_advantage_challenge"].append(
                    rigid_losses["challenge_mse"] - flexible_losses["challenge_mse"]
                )
        relationships[f"noise={noise:.3f}"] = {
            name: {
                "spearman_rho": float(spearmanr(statistics, values).statistic),
                "two_sided_p_value_descriptive": float(
                    spearmanr(statistics, values).pvalue
                ),
            }
            for name, values in outcomes.items()
        }

    aggregate: dict[str, object] = {}
    for policy in POLICIES:
        aggregate[policy] = {
            outcome: float(
                np.mean(
                    [
                        cell_risks[(float(cell["severity"]), float(cell["insulin_error_scale"]))][
                            policy
                        ][outcome]
                        for cell in config["experiment"]["cells"]
                    ]
                )
            )
            for outcome in PRIMARY_LOSSES
        }
    return {
        "cells": cell_summaries,
        "diagnostic_relationships": relationships,
        "equal_cell_aggregate_risk_descriptive": aggregate,
    }


def run(
    source_config_path: Path,
    boundary_config_path: Path,
    boundary_result_path: Path,
    config_path: Path,
    *,
    shard_index: int = 0,
    shard_count: int = 1,
) -> dict[str, object]:
    started = time.perf_counter()
    source_bytes = source_config_path.read_bytes()
    boundary_config_bytes = boundary_config_path.read_bytes()
    boundary_result_bytes = boundary_result_path.read_bytes()
    config_bytes = config_path.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest().upper()
    boundary_config_hash = hashlib.sha256(boundary_config_bytes).hexdigest().upper()
    boundary_result_hash = hashlib.sha256(boundary_result_bytes).hexdigest().upper()
    config_hash = hashlib.sha256(config_bytes).hexdigest().upper()
    source = tomllib.loads(source_bytes.decode("utf-8"))
    boundary_config = tomllib.loads(boundary_config_bytes.decode("utf-8"))
    boundary_result = json.loads(boundary_result_bytes)
    config = tomllib.loads(config_bytes.decode("utf-8"))
    if source_hash != config["study"]["source_flexible_configuration_sha256"]:
        raise ValueError("policy-risk study does not match the frozen flexible source")
    if boundary_config_hash != config["study"]["graded_boundary_configuration_sha256"]:
        raise ValueError("policy-risk study does not match the graded protocol")
    if boundary_result_hash != config["study"]["graded_boundary_result_sha256"]:
        raise ValueError("policy-risk study does not match the graded result")
    declared_cells = {
        (float(cell["severity"]), float(cell["insulin_error_scale"]))
        for cell in config["experiment"]["cells"]
    }
    if declared_cells != _expected_transition_cells(boundary_config, boundary_result):
        raise ValueError("policy-risk cells do not follow the frozen transition rule")
    if not config["experiment"]["reuse_random_draws_across_cells"]:
        raise ValueError("policy-risk design requires paired random draws")
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("invalid shard selection")

    true = MinimalModelParams(**source["model"])
    experiment_config = source["experiment"]
    spline_config = source["spline"]
    fit_config = source["fit"]
    physiology_config = source["bounds"]["physiology"]
    physiology_lower = np.asarray(physiology_config["lower"], dtype=float)
    physiology_upper = np.asarray(physiology_config["upper"], dtype=float)
    physiology_bounds = list(zip(physiology_lower, physiology_upper, strict=True))
    input_config = source["bounds"]["insulin"]
    input_lower = np.asarray(input_config["lower"], dtype=float)
    input_upper = np.asarray(input_config["upper"], dtype=float)
    rigid_input_bounds = list(zip(input_lower, input_upper, strict=True))
    joint_lower = np.concatenate((physiology_lower, input_lower))
    joint_upper = np.concatenate((physiology_upper, input_upper))
    joint_bounds = list(zip(joint_lower, joint_upper, strict=True))
    lambda_grid = np.logspace(
        spline_config["lambda_log10_min"],
        spline_config["lambda_log10_max"],
        spline_config["lambda_grid_count"],
    )
    spline_input_bounds = (spline_config["input_lower"], spline_config["input_upper"])
    truth = {
        "SG": true.SG,
        "p2": true.p2,
        "p3": true.p3,
        "G0": true.G0,
        "SI": true.SI,
    }
    endpoints = _make_generators(source, true.Ib)
    exact = endpoints["correct_biexponential"]
    biphasic = endpoints["matched_biphasic"]
    generators = {
        severity: ConvexMixtureInsulinInput(true.Ib, exact, biphasic, severity)
        for severity in sorted({severity for severity, _ in declared_cells})
    }
    sample_time = np.asarray(experiment_config["insulin_sample_times"], dtype=float)
    representation_checks = _exact_representation_checks(
        {f"severity={severity:.3f}": generator for severity, generator in generators.items()},
        sample_time,
        t_end=experiment_config["t_end"],
        spline_config=spline_config,
        threshold=config["numerical_gates"]["max_exact_input_relative_l2_error"],
    )
    if not all(item["within_tolerance"] for item in representation_checks.values()):
        raise RuntimeError("frozen spline basis failed a transition-cell representation check")

    challenge_config = source["challenge"]
    reference = source["reference_input"]
    challenge_time = np.arange(
        0.0,
        experiment_config["t_end"] + 0.5 * challenge_config["evaluation_dt"],
        challenge_config["evaluation_dt"],
    )
    challenge_input = two_pulse_biexponential_insulin(
        true.Ib,
        BiexponentialInputParams(
            A=reference["A"], kd=reference["kd"], kr=reference["kr"]
        ),
        second_pulse_time=challenge_config["second_pulse_time"],
        second_pulse_amplitude_fraction=challenge_config["second_pulse_amplitude_fraction"],
    )
    challenge_truth = simulate(true, challenge_time, challenge_input)
    all_seeds = list(
        range(
            config["experiment"]["seed_start"],
            config["experiment"]["seed_start"] + config["experiment"]["replicates"],
        )
    )
    selected_seeds = all_seeds[shard_index::shard_count]
    records: list[dict[str, object]] = []

    for seed in selected_seeds:
        for cell in config["experiment"]["cells"]:
            severity = float(cell["severity"])
            noise = float(cell["insulin_error_scale"])
            generator = generators[severity]
            experiment = make_measured_input_experiment(
                true,
                generator,
                t_insulin=sample_time,
                t_end=experiment_config["t_end"],
                glucose_dt=experiment_config["glucose_dt"],
                glucose_error_scale=experiment_config["glucose_error_scale"],
                insulin_error_scale=noise,
                seed=seed,
            )
            common_extra = {"severity": severity}
            plugin_input = insulin_from_samples(
                experiment.t_insulin, experiment.insulin_observed
            )
            plugin_multistart = fit_multistart(
                experiment.t_glucose,
                plugin_input,
                experiment.glucose_observed,
                Gb=true.Gb,
                Ib=true.Ib,
                bounds=physiology_bounds,
                error_model="lognormal",
                error_scale=experiment_config["glucose_error_scale"],
                n_starts=fit_config["n_starts"],
                seed=fit_config["multistart_seed_offset"] + seed,
                max_nfev=fit_config["max_nfev"],
            )
            plugin = plugin_multistart.best

            rigid_input = fit_biexponential_input_multistart(
                experiment.t_insulin,
                experiment.insulin_observed,
                Ib=true.Ib,
                bounds=rigid_input_bounds,
                error_scale=noise,
                n_starts=fit_config["n_starts"],
                seed=fit_config["multistart_seed_offset"] + seed,
                max_nfev=fit_config["max_nfev"],
            )[0]
            statistic = float(rigid_input.residuals @ rigid_input.residuals)
            degrees_of_freedom = (
                experiment.t_insulin.size - source["decision_rule"]["input_parameter_count"]
            )
            p_value = float(chi2.sf(statistic, degrees_of_freedom))
            common_extra.update(
                {
                    "rigid_input_statistic": statistic,
                    "rigid_input_degrees_of_freedom": degrees_of_freedom,
                    "rigid_input_p_value": p_value,
                }
            )
            records.append(
                _record(
                    generator=f"severity={severity:.3f}",
                    seed=seed,
                    noise=noise,
                    estimator="plugin_linear",
                    theta=plugin.theta,
                    success=plugin.success,
                    convergence_fraction=plugin_multistart.convergence_fraction,
                    near_bound=False,
                    glucose_predicted=plugin.glucose_predicted,
                    glucose_observed=experiment.glucose_observed,
                    input_function=plugin_input,
                    true_input=generator,
                    t_end=experiment_config["t_end"],
                    t_insulin=experiment.t_insulin,
                    insulin_observed=experiment.insulin_observed,
                    insulin_error_scale=noise,
                    challenge_time=challenge_time,
                    challenge_input=challenge_input,
                    challenge_truth=challenge_truth,
                    Gb=true.Gb,
                    Ib=true.Ib,
                    extra=common_extra,
                )
            )

            rigid_multistart = fit_joint_multistart(
                experiment.t_glucose,
                experiment.glucose_observed,
                experiment.t_insulin,
                experiment.insulin_observed,
                Gb=true.Gb,
                Ib=true.Ib,
                bounds=joint_bounds,
                glucose_error_scale=experiment_config["glucose_error_scale"],
                insulin_error_scale=noise,
                n_starts=fit_config["n_starts"],
                seed=fit_config["multistart_seed_offset"] + seed,
                max_nfev=fit_config["max_nfev"],
            )
            rigid = rigid_multistart.best
            rigid_input_function = biexponential_insulin(true.Ib, rigid.input_params)
            rigid_log = np.log(rigid.theta)
            rigid_distance = np.minimum(
                rigid_log - np.log(joint_lower), np.log(joint_upper) - rigid_log
            ) / (np.log(joint_upper) - np.log(joint_lower))
            rigid_extra = {
                **common_extra,
                "input_parameters": {
                    "A": float(rigid.theta[4]),
                    "kd": float(rigid.theta[5]),
                    "rate_gap": float(rigid.theta[6]),
                    "kr": float(rigid.theta[5] + rigid.theta[6]),
                },
                "optimization": {
                    "best_cost": rigid.cost,
                    "best_nfev": rigid.nfev,
                    "start_costs": [fit.cost for fit in rigid_multistart.fits],
                    "start_success": [fit.success for fit in rigid_multistart.fits],
                },
            }
            rigid_record = _record(
                generator=f"severity={severity:.3f}",
                seed=seed,
                noise=noise,
                estimator="rigid_joint",
                theta=rigid.physiology_theta,
                success=rigid.success,
                convergence_fraction=rigid_multistart.convergence_fraction,
                near_bound=bool(np.any(rigid_distance <= 0.01)),
                glucose_predicted=rigid.glucose_predicted,
                glucose_observed=experiment.glucose_observed,
                input_function=rigid_input_function,
                true_input=generator,
                t_end=experiment_config["t_end"],
                t_insulin=experiment.t_insulin,
                insulin_observed=experiment.insulin_observed,
                insulin_error_scale=noise,
                challenge_time=challenge_time,
                challenge_input=challenge_input,
                challenge_truth=challenge_truth,
                Gb=true.Gb,
                Ib=true.Ib,
                extra=rigid_extra,
            )
            records.append(rigid_record)

            flexible_multistart = fit_flexible_joint_multistart(
                experiment.t_glucose,
                experiment.glucose_observed,
                experiment.t_insulin,
                experiment.insulin_observed,
                Gb=true.Gb,
                Ib=true.Ib,
                physiology_bounds=physiology_bounds,
                input_bounds=spline_input_bounds,
                internal_knots=spline_config["internal_knots"],
                degree=spline_config["degree"],
                derivative_order=spline_config["derivative_order"],
                lambda_grid=lambda_grid,
                glucose_error_scale=experiment_config["glucose_error_scale"],
                insulin_error_scale=noise,
                n_starts=fit_config["n_starts"],
                seed=fit_config["multistart_seed_offset"] + seed,
                max_nfev=fit_config["max_nfev"],
            )
            flexible = flexible_multistart.best
            flexible_extra = {
                **common_extra,
                "smoothing_lambda": flexible_multistart.input_only.smoothing_lambda,
                "effective_degrees_of_freedom": (
                    flexible_multistart.input_only.effective_degrees_of_freedom
                ),
                "loocv_score": flexible_multistart.input_only.loocv_score,
                "lambda_at_grid_boundary": (
                    flexible_multistart.input_only.lambda_at_grid_boundary
                ),
                "input_coefficients": flexible.input_coefficients.tolist(),
                "optimization": {
                    "best_cost": flexible.cost,
                    "best_data_cost": flexible.data_cost,
                    "best_nfev": flexible.nfev,
                    "start_costs": [fit.cost for fit in flexible_multistart.fits],
                    "start_success": [fit.success for fit in flexible_multistart.fits],
                },
            }
            flexible_record = _record(
                generator=f"severity={severity:.3f}",
                seed=seed,
                noise=noise,
                estimator="flexible_joint",
                theta=flexible.physiology_theta,
                success=flexible.success,
                convergence_fraction=flexible_multistart.convergence_fraction,
                near_bound=bool(np.any(flexible.near_bound)),
                glucose_predicted=flexible.glucose_predicted,
                glucose_observed=experiment.glucose_observed,
                input_function=flexible.input_function,
                true_input=generator,
                t_end=experiment_config["t_end"],
                t_insulin=experiment.t_insulin,
                insulin_observed=experiment.insulin_observed,
                insulin_error_scale=noise,
                challenge_time=challenge_time,
                challenge_input=challenge_input,
                challenge_truth=challenge_truth,
                Gb=true.Gb,
                Ib=true.Ib,
                extra=flexible_extra,
            )
            records.append(flexible_record)

            choose_flexible = p_value < source["decision_rule"]["alpha"]
            selected_source = flexible_record if choose_flexible else rigid_record
            selected_record = json.loads(json.dumps(selected_source))
            selected_record["estimator"] = "selected_joint"
            selected_record["selected_kind"] = (
                "flexible_joint" if choose_flexible else "rigid_joint"
            )
            records.append(selected_record)

    summary = summarize(records, truth, config)
    gate_results = {
        "exact_input_representation": all(
            item["within_tolerance"] for item in representation_checks.values()
        ),
        "group_fit_success": all(
            policy["fit_success_fraction"]
            >= config["numerical_gates"]["min_group_fit_success_fraction"]
            for cell in summary["cells"].values()
            for policy in cell["policies"].values()
        ),
    }
    return {
        "study_id": config["study"]["id"],
        "scientific_status": config["study"]["scientific_status"],
        "source_configuration_sha256": source_hash,
        "boundary_configuration_sha256": boundary_config_hash,
        "boundary_result_sha256": boundary_result_hash,
        "configuration_sha256": config_hash,
        "execution": {
            "shard_index": shard_index,
            "shard_count": shard_count,
            "seeds": selected_seeds,
        },
        "truth": truth,
        "representation_checks": representation_checks,
        "summary": summary,
        "numerical_gates": gate_results,
        "passed_numerical_gates": all(gate_results.values()),
        "runtime_seconds": time.perf_counter() - started,
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, default=DEFAULT_SOURCE_CONFIG)
    parser.add_argument("--boundary-config", type=Path, default=DEFAULT_BOUNDARY_CONFIG)
    parser.add_argument("--boundary-result", type=Path, default=DEFAULT_BOUNDARY_RESULT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if args.shard_count > 1 and args.output == DEFAULT_OUTPUT:
        parser.error("sharded execution requires an explicit output path")
    result = run(
        args.source_config.resolve(),
        args.boundary_config.resolve(),
        args.boundary_result.resolve(),
        args.config.resolve(),
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))
    return 0 if result["passed_numerical_gates"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
