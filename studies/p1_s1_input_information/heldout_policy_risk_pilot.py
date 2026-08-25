"""Run downstream policy risk on frozen held-out input-shape study cells."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import tomllib
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

import numpy as np
from flexible_input_pilot import _exact_representation_checks, _record
from heldout_shape_probe import ConvexMixtureInsulinInput, _make_generators
from policy_risk_pilot import POLICIES
from policy_risk_pilot import summarize as summarize_family
from scipy.stats import chi2

from glucose_id.estimation import fit_multistart
from glucose_id.flexible_input import fit_flexible_joint_multistart
from glucose_id.input_estimation import (
    fit_biexponential_input_multistart,
    fit_joint_multistart,
)
from glucose_id.model import MinimalModelParams, simulate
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
DEFAULT_BOUNDARY_CONFIG = STUDY_ROOT / "config" / "heldout_shape_probe.toml"
DEFAULT_BOUNDARY_RESULT = PROJECT_ROOT / "results" / "p1_s1_heldout_shape_probe.json"
DEFAULT_CONFIG = STUDY_ROOT / "config" / "heldout_policy_risk_pilot.toml"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "p1_s1_heldout_policy_risk_pilot.json"


def _transition_severities(
    rates: dict[float, float], targets: list[float]
) -> set[float]:
    severities = sorted(rates)
    selected = {severities[0], severities[-1]}
    for target in targets:
        if target < min(rates.values()):
            selected.add(severities[0])
            continue
        if target > max(rates.values()):
            selected.add(severities[-1])
            continue
        crossings = [
            (left, right)
            for left, right in pairwise(severities)
            if (rates[left] - target) * (rates[right] - target) <= 0
        ]
        if crossings:
            selected.update(crossings[0])
        else:
            selected.add(min(severities, key=lambda value: abs(rates[value] - target)))
    return selected


def _expected_transition_cells(
    boundary_config: dict[str, object], boundary_result: dict[str, object]
) -> set[tuple[str, float, float]]:
    expected: set[tuple[str, float, float]] = set()
    targets = [
        float(value)
        for value in boundary_config["interpretation"]["transition_probabilities"]
    ]
    severities = [float(value) for value in boundary_config["probe"]["severity"]]
    for family in sorted(boundary_config["generators"]):
        for noise_value in boundary_config["probe"]["insulin_error_scales"]:
            noise = float(noise_value)
            rates = {
                severity: boundary_result["summary"]["groups"][
                    f"{family}|severity={severity:.3f}|noise={noise:.3f}"
                ]["flexible_fraction"]
                for severity in severities
            }
            expected.update(
                (family, severity, noise)
                for severity in _transition_severities(rates, targets)
            )
    return expected


def _expected_precision_cells() -> set[tuple[str, float, float]]:
    return {
        ("log_gaussian_unimodal", 0.0, 0.05),
        ("log_gaussian_unimodal", 0.6, 0.05),
        ("log_gaussian_unimodal", 1.0, 0.05),
        ("log_gaussian_unimodal", 0.0, 0.15),
        ("log_gaussian_unimodal", 1.0, 0.15),
        ("delayed_two_log_gaussian", 0.0, 0.05),
        ("delayed_two_log_gaussian", 1.0, 0.05),
        ("delayed_two_log_gaussian", 0.0, 0.15),
        ("delayed_two_log_gaussian", 1.0, 0.15),
    }


def _family_analysis_config(
    config: dict[str, object], family: str
) -> dict[str, object]:
    output = deepcopy(config)
    output["experiment"]["cells"] = [
        {
            "severity": float(cell["severity"]),
            "insulin_error_scale": float(cell["insulin_error_scale"]),
        }
        for cell in config["experiment"]["cells"]
        if cell["family"] == family
    ]
    return output


def summarize(
    records: list[dict[str, object]],
    truth: dict[str, float],
    config: dict[str, object],
) -> dict[str, object]:
    families = sorted({str(cell["family"]) for cell in config["experiment"]["cells"]})
    return {
        "families": {
            family: summarize_family(
                [record for record in records if record["family"] == family],
                truth,
                _family_analysis_config(config, family),
            )
            for family in families
        }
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
    study = config["study"]
    if source_hash != study["source_flexible_configuration_sha256"]:
        raise ValueError("held-out risk study does not match the flexible source")
    if boundary_config_hash != study["heldout_boundary_configuration_sha256"]:
        raise ValueError("held-out risk study does not match the held-out protocol")
    if boundary_result_hash != study["heldout_boundary_result_sha256"]:
        raise ValueError("held-out risk study does not match the held-out result")
    declared_cells = {
        (
            str(cell["family"]),
            float(cell["severity"]),
            float(cell["insulin_error_scale"]),
        )
        for cell in config["experiment"]["cells"]
    }
    study_id = study["id"]
    if study_id == "P1-S1-HELDOUT-POLICY-RISK-PILOT":
        expected_cells = _expected_transition_cells(boundary_config, boundary_result)
    elif study_id == "P1-S1-HELDOUT-PRECISION":
        expected_cells = _expected_precision_cells()
    else:
        raise ValueError("unknown held-out downstream study ID")
    if declared_cells != expected_cells:
        raise ValueError("held-out downstream cells do not match the frozen study design")
    if tuple(config["loss"]["primary_policies"]) != POLICIES:
        raise ValueError("held-out study changed the four locked policies")
    if not config["experiment"]["reuse_random_draws_across_cells"]:
        raise ValueError("held-out risk design requires paired random draws")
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
    exact, endpoints = _make_generators(source, boundary_config)
    generators = {
        (family, severity): ConvexMixtureInsulinInput(
            true.Ib, exact, endpoints[family], severity
        )
        for family, severity, _ in declared_cells
    }
    sample_time = np.asarray(experiment_config["insulin_sample_times"], dtype=float)
    representation_checks = _exact_representation_checks(
        {
            f"{family}|severity={severity:.3f}": generator
            for (family, severity), generator in generators.items()
        },
        sample_time,
        t_end=experiment_config["t_end"],
        spline_config=spline_config,
        threshold=config["numerical_gates"]["max_exact_input_relative_l2_error"],
    )
    if not all(item["within_tolerance"] for item in representation_checks.values()):
        raise RuntimeError("frozen spline basis failed a held-out cell representation check")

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
        second_pulse_amplitude_fraction=challenge_config[
            "second_pulse_amplitude_fraction"
        ],
    )
    challenge_truth = simulate(true, challenge_time, challenge_input)
    all_seeds = list(
        range(
            config["experiment"]["seed_start"],
            config["experiment"]["seed_start"]
            + config["experiment"]["replicates"],
        )
    )
    selected_seeds = all_seeds[shard_index::shard_count]
    records: list[dict[str, object]] = []

    for seed in selected_seeds:
        for cell in config["experiment"]["cells"]:
            family = str(cell["family"])
            severity = float(cell["severity"])
            noise = float(cell["insulin_error_scale"])
            generator = generators[(family, severity)]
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
            common_extra = {"family": family, "severity": severity}
            generator_name = f"{family}|severity={severity:.3f}"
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
                experiment.t_insulin.size
                - source["decision_rule"]["input_parameter_count"]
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
                    generator=generator_name,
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
                generator=generator_name,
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
                generator=generator_name,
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

    if len(selected_seeds) >= 2:
        summary = summarize(records, truth, config)
    else:
        summary = {
            "families": {},
            "provisional_single_seed_shard": True,
            "note": "paired intervals are reconstructed only after strict multi-seed combine",
        }
    group_keys = {
        (
            record["family"],
            float(record["severity"]),
            float(record["insulin_error_scale"]),
            record["estimator"],
        )
        for record in records
    }
    gate_results = {
        "exact_input_representation": all(
            item["within_tolerance"] for item in representation_checks.values()
        ),
        "group_fit_success": all(
            np.mean(
                [
                    record["success"]
                    for record in records
                    if (
                        record["family"],
                        float(record["severity"]),
                        float(record["insulin_error_scale"]),
                        record["estimator"],
                    )
                    == group_key
                ]
            )
            >= config["numerical_gates"]["min_group_fit_success_fraction"]
            for group_key in group_keys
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
