"""Run the frozen P1-S1 flexible uncertain-input method-selection pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import tomllib
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from glucose_id.estimation import fit_multistart
from glucose_id.flexible_input import (
    bspline_design_matrix,
    clamped_bspline_knots,
    fit_flexible_joint_multistart,
)
from glucose_id.input_estimation import (
    fit_biexponential_input_multistart,
    fit_joint_multistart,
)
from glucose_id.model import InsulinInput, MinimalModelParams, simulate
from glucose_id.synthetic import (
    BiexponentialInputParams,
    BiphasicGammaInsulinInput,
    GammaInsulinInput,
    biexponential_insulin,
    insulin_from_samples,
    make_measured_input_experiment,
    two_pulse_biexponential_insulin,
)

STUDY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STUDY_ROOT.parents[1]
DEFAULT_SOURCE_CONFIG = STUDY_ROOT / "config" / "misspecification_pilot.toml"
DEFAULT_CONFIG = STUDY_ROOT / "config" / "flexible_input_pilot.toml"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "p1_s1_flexible_input_pilot.json"
PARAMETER_NAMES = ("SG", "p2", "p3", "G0", "SI")


def _validate_inherited_design(
    source: dict[str, object], config: dict[str, object]
) -> None:
    source_experiment = source["experiment"]
    experiment = config["experiment"]
    comparisons = {
        "model": source["model"] == config["model"],
        "reference input": all(
            source["reference_input"][name] == config["reference_input"][name]
            for name in ("A", "kd", "kr")
        ),
        "alternative generators": source["generators"] == config["generators"],
        "duration": source_experiment["t_end"] == experiment["t_end"],
        "glucose sampling": source_experiment["glucose_dt"] == experiment["glucose_dt"],
        "glucose error": source_experiment["glucose_error_scale"]
        == experiment["glucose_error_scale"],
        "insulin schedule": source_experiment["insulin_sample_times"]
        == experiment["insulin_sample_times"],
        "insulin errors": experiment["insulin_error_scales"]
        == [value for value in source_experiment["insulin_error_scales"] if value > 0],
        "physiology bounds": source["bounds"]["physiology"]
        == config["bounds"]["physiology"],
        "rigid input bounds": source["bounds"]["insulin"] == config["bounds"]["insulin"],
        "challenge": source["challenge"] == config["challenge"],
    }
    changed = [name for name, matches in comparisons.items() if not matches]
    if changed:
        raise ValueError(f"flexible-input design silently changed: {', '.join(changed)}")


def _make_generators(config: dict[str, object], Ib: float) -> dict[str, InsulinInput]:
    reference = config["reference_input"]
    gamma = config["generators"]["matched_gamma"]
    biphasic = config["generators"]["matched_biphasic"]
    if gamma["kind"] != "gamma" or biphasic["kind"] != "biphasic_gamma":
        raise ValueError("generator names and declared kinds must match")
    return {
        "correct_biexponential": biexponential_insulin(
            Ib,
            BiexponentialInputParams(
                A=reference["A"], kd=reference["kd"], kr=reference["kr"]
            ),
        ),
        "matched_gamma": GammaInsulinInput(
            Ib=Ib,
            amplitude=gamma["amplitude"],
            t_peak=gamma["t_peak"],
            power=gamma["power"],
        ),
        "matched_biphasic": BiphasicGammaInsulinInput(
            Ib=Ib,
            amplitude=biphasic["amplitude"],
            first_t_peak=biphasic["first_t_peak"],
            second_delay=biphasic["second_delay"],
            second_t_peak=biphasic["second_t_peak"],
            second_amplitude_fraction=biphasic["second_amplitude_fraction"],
            power=biphasic["power"],
        ),
    }


def _exact_representation_checks(
    generators: dict[str, InsulinInput],
    sample_time: np.ndarray,
    *,
    t_end: float,
    spline_config: dict[str, object],
    threshold: float,
) -> dict[str, dict[str, float | bool]]:
    knots = clamped_bspline_knots(
        0.0, t_end, spline_config["internal_knots"], spline_config["degree"]
    )
    sampled_design = bspline_design_matrix(sample_time, knots, spline_config["degree"])
    dense_time = np.linspace(0.0, t_end, 2_001)
    dense_design = bspline_design_matrix(dense_time, knots, spline_config["degree"])
    output: dict[str, dict[str, float | bool]] = {}
    for name, generator in generators.items():
        sampled = np.asarray([generator(value) for value in sample_time])
        coefficients = np.linalg.lstsq(
            sampled_design, np.log(sampled), rcond=None
        )[0]
        predicted = np.exp(dense_design @ coefficients)
        exact = np.asarray([generator(value) for value in dense_time])
        relative_l2 = float(np.linalg.norm(predicted - exact) / np.linalg.norm(exact))
        output[name] = {
            "relative_l2_error": relative_l2,
            "maximum_absolute_error": float(np.max(np.abs(predicted - exact))),
            "within_tolerance": relative_l2 <= threshold,
        }
    return output


def _parameter_estimate(theta: np.ndarray) -> dict[str, float]:
    values = np.concatenate((theta, [theta[2] / theta[1]]))
    return {
        name: float(value) for name, value in zip(PARAMETER_NAMES, values, strict=True)
    }


def _record(
    *,
    generator: str,
    seed: int,
    noise: float,
    estimator: str,
    theta: np.ndarray,
    success: bool,
    convergence_fraction: float,
    near_bound: bool,
    glucose_predicted: np.ndarray,
    glucose_observed: np.ndarray,
    input_function: InsulinInput,
    true_input: InsulinInput,
    t_end: float,
    t_insulin: np.ndarray,
    insulin_observed: np.ndarray,
    insulin_error_scale: float,
    challenge_time: np.ndarray,
    challenge_input: InsulinInput,
    challenge_truth: np.ndarray,
    Gb: float,
    Ib: float,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    estimate = _parameter_estimate(theta)
    physiology = MinimalModelParams.from_vector(theta, Gb=Gb, Ib=Ib)
    challenge = simulate(physiology, challenge_time, challenge_input)
    fitted_insulin = np.asarray([input_function(value) for value in t_insulin])
    insulin_residuals = (np.log(fitted_insulin) - np.log(insulin_observed)) / (
        insulin_error_scale
    )
    dense_time = np.linspace(0.0, t_end, 1_001)
    reconstructed = np.asarray([input_function(value) for value in dense_time])
    exact = np.asarray([true_input(value) for value in dense_time])
    output: dict[str, object] = {
        "generator": generator,
        "seed": seed,
        "insulin_error_scale": noise,
        "estimator": estimator,
        "success": success,
        "start_convergence_fraction": convergence_fraction,
        "near_bound": near_bound,
        "estimate": estimate,
        "in_sample_glucose_rmse": float(
            np.sqrt(np.mean((glucose_predicted - glucose_observed) ** 2))
        ),
        "input_scaled_residual_rmse": float(np.sqrt(np.mean(insulin_residuals**2))),
        "input_relative_l2_error": float(
            np.linalg.norm(reconstructed - exact) / np.linalg.norm(exact)
        ),
        "challenge": {
            "rmse": float(np.sqrt(np.mean((challenge - challenge_truth) ** 2))),
            "integrated_absolute_error": float(
                np.trapezoid(np.abs(challenge - challenge_truth), challenge_time)
            ),
        },
    }
    if extra:
        output.update(extra)
    return output


def _group_summary(records: list[dict[str, object]], truth: dict[str, float]) -> dict[str, object]:
    output: dict[str, object] = {}
    keys = sorted(
        {
            (record["generator"], record["insulin_error_scale"], record["estimator"])
            for record in records
        }
    )
    for generator, noise, estimator in keys:
        subset = [
            record
            for record in records
            if record["generator"] == generator
            and record["insulin_error_scale"] == noise
            and record["estimator"] == estimator
        ]
        name = f"{generator}|noise={noise:.3f}|{estimator}"
        entry: dict[str, object] = {
            "replicates": len(subset),
            "fit_success_fraction": float(np.mean([record["success"] for record in subset])),
            "mean_start_convergence_fraction": float(
                np.mean([record["start_convergence_fraction"] for record in subset])
            ),
            "near_bound_fraction": float(
                np.mean([record["near_bound"] for record in subset])
            ),
            "median_in_sample_glucose_rmse": float(
                np.median([record["in_sample_glucose_rmse"] for record in subset])
            ),
            "median_input_scaled_residual_rmse": float(
                np.median([record["input_scaled_residual_rmse"] for record in subset])
            ),
            "median_input_relative_l2_error": float(
                np.median([record["input_relative_l2_error"] for record in subset])
            ),
            "median_challenge_rmse": float(
                np.median([record["challenge"]["rmse"] for record in subset])
            ),
            "parameters": {
                parameter: {
                    "median_absolute_relative_error": float(
                        np.median(
                            [
                                abs(record["estimate"][parameter] / truth[parameter] - 1.0)
                                for record in subset
                            ]
                        )
                    ),
                    "mean_log_bias": float(
                        np.mean(
                            [
                                np.log(record["estimate"][parameter] / truth[parameter])
                                for record in subset
                            ]
                        )
                    ),
                }
                for parameter in PARAMETER_NAMES
            },
        }
        if estimator == "flexible_joint":
            entry["median_smoothing_lambda"] = float(
                np.median([record["smoothing_lambda"] for record in subset])
            )
            entry["median_effective_degrees_of_freedom"] = float(
                np.median([record["effective_degrees_of_freedom"] for record in subset])
            )
            entry["lambda_grid_boundary_fraction"] = float(
                np.mean([record["lambda_at_grid_boundary"] for record in subset])
            )
        output[name] = entry
    return output


def summarize(records: list[dict[str, object]], truth: dict[str, float]) -> dict[str, object]:
    groups = _group_summary(records, truth)
    selector: dict[str, object] = {}
    paired: dict[str, object] = {}
    generators = sorted({record["generator"] for record in records})
    noises = sorted({record["insulin_error_scale"] for record in records})
    for generator in generators:
        for noise in noises:
            subset = [
                record
                for record in records
                if record["generator"] == generator
                and record["insulin_error_scale"] == noise
            ]
            selected = [record for record in subset if record["estimator"] == "selected_joint"]
            name = f"{generator}|noise={noise:.3f}"
            selector[name] = {
                "replicates": len(selected),
                "flexible_fraction": float(
                    np.mean([record["selected_kind"] == "flexible_joint" for record in selected])
                ),
                "median_rigid_input_p_value": float(
                    np.median([record["rigid_input_p_value"] for record in selected])
                ),
            }
            by_estimator = {
                estimator: {
                    record["seed"]: record
                    for record in subset
                    if record["estimator"] == estimator
                }
                for estimator in ("rigid_joint", "flexible_joint", "selected_joint")
            }
            common = sorted(set.intersection(*(set(values) for values in by_estimator.values())))
            paired[name] = {
                "replicates": len(common),
                "selected_minus_rigid_median_challenge_rmse": float(
                    np.median(
                        [
                            by_estimator["selected_joint"][seed]["challenge"]["rmse"]
                            - by_estimator["rigid_joint"][seed]["challenge"]["rmse"]
                            for seed in common
                        ]
                    )
                ),
                "flexible_minus_rigid_median_challenge_rmse": float(
                    np.median(
                        [
                            by_estimator["flexible_joint"][seed]["challenge"]["rmse"]
                            - by_estimator["rigid_joint"][seed]["challenge"]["rmse"]
                            for seed in common
                        ]
                    )
                ),
            }
    return {"groups": groups, "selector": selector, "paired_contrasts": paired}


def run(
    source_config_path: Path,
    config_path: Path,
    *,
    shard_index: int = 0,
    shard_count: int = 1,
) -> dict[str, object]:
    started = time.perf_counter()
    source_bytes = source_config_path.read_bytes()
    config_bytes = config_path.read_bytes()
    source = tomllib.loads(source_bytes.decode("utf-8"))
    config = tomllib.loads(config_bytes.decode("utf-8"))
    source_hash = hashlib.sha256(source_bytes).hexdigest().upper()
    config_hash = hashlib.sha256(config_bytes).hexdigest().upper()
    if source_hash != config["study"]["source_misspecification_configuration_sha256"]:
        raise ValueError("flexible-input configuration does not match the frozen source")
    _validate_inherited_design(source, config)
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("shard_count must be positive and shard_index must select one shard")

    true = MinimalModelParams(**config["model"])
    experiment_config = config["experiment"]
    spline_config = config["spline"]
    if spline_config["penalty"] != "integrated_squared_derivative":
        raise ValueError("the frozen flexible estimator requires a time-scale-aware penalty")
    fit_config = config["fit"]
    physiology_config = config["bounds"]["physiology"]
    physiology_lower = np.asarray(physiology_config["lower"], dtype=float)
    physiology_upper = np.asarray(physiology_config["upper"], dtype=float)
    physiology_bounds = list(zip(physiology_lower, physiology_upper, strict=True))
    rigid_input_config = config["bounds"]["insulin"]
    rigid_input_lower = np.asarray(rigid_input_config["lower"], dtype=float)
    rigid_input_upper = np.asarray(rigid_input_config["upper"], dtype=float)
    rigid_input_bounds = list(zip(rigid_input_lower, rigid_input_upper, strict=True))
    joint_lower = np.concatenate((physiology_lower, rigid_input_lower))
    joint_upper = np.concatenate((physiology_upper, rigid_input_upper))
    joint_bounds = list(zip(joint_lower, joint_upper, strict=True))
    lambda_grid = np.logspace(
        spline_config["lambda_log10_min"],
        spline_config["lambda_log10_max"],
        spline_config["lambda_grid_count"],
    )
    input_bounds = (spline_config["input_lower"], spline_config["input_upper"])
    truth = {
        "SG": true.SG,
        "p2": true.p2,
        "p3": true.p3,
        "G0": true.G0,
        "SI": true.SI,
    }
    generators = _make_generators(config, true.Ib)
    sample_time = np.asarray(experiment_config["insulin_sample_times"], dtype=float)
    representation_checks = _exact_representation_checks(
        generators,
        sample_time,
        t_end=experiment_config["t_end"],
        spline_config=spline_config,
        threshold=config["pilot_gates"]["max_exact_input_relative_l2_error"],
    )
    if not all(check["within_tolerance"] for check in representation_checks.values()):
        raise ValueError("the frozen spline basis failed its exact representation gate")

    reference = config["reference_input"]
    challenge_config = config["challenge"]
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
            experiment_config["seed_start"],
            experiment_config["seed_start"] + experiment_config["replicates"],
        )
    )
    selected_seeds = all_seeds[shard_index::shard_count]
    records: list[dict[str, object]] = []

    for seed in selected_seeds:
        for generator_name, generator in generators.items():
            for noise in experiment_config["insulin_error_scales"]:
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
                    )
                )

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
                degrees_of_freedom = (
                    experiment.t_insulin.size
                    - config["decision_rule"]["input_parameter_count"]
                )
                rigid_input_p = float(
                    chi2.sf(rigid_input.residuals @ rigid_input.residuals, degrees_of_freedom)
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
                    extra={
                        "rigid_input_p_value": rigid_input_p,
                        "input_parameters": {
                            "A": float(rigid.theta[4]),
                            "kd": float(rigid.theta[5]),
                            "rate_gap": float(rigid.theta[6]),
                            "kr": float(rigid.theta[5] + rigid.theta[6]),
                        },
                        "near_bound_parameters": [
                            name
                            for name, flag in zip(
                                rigid.free, rigid_distance <= 0.01, strict=True
                            )
                            if flag
                        ],
                        "optimization": {
                            "best_cost": rigid.cost,
                            "best_nfev": rigid.nfev,
                            "fisher_condition_number": rigid.fisher_condition_number,
                            "start_costs": [fit.cost for fit in rigid_multistart.fits],
                            "start_success": [fit.success for fit in rigid_multistart.fits],
                            "maximum_physiology_relative_spread": float(
                                np.max(
                                    [
                                        np.max(
                                            np.abs(
                                                fit.physiology_theta
                                                / rigid.physiology_theta
                                                - 1.0
                                            )
                                        )
                                        for fit in rigid_multistart.fits
                                        if fit.success
                                    ]
                                )
                            ),
                        },
                    },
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
                    input_bounds=input_bounds,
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
                    extra={
                        "smoothing_lambda": flexible_multistart.input_only.smoothing_lambda,
                        "effective_degrees_of_freedom": (
                            flexible_multistart.input_only.effective_degrees_of_freedom
                        ),
                        "loocv_score": flexible_multistart.input_only.loocv_score,
                        "lambda_at_grid_boundary": (
                            flexible_multistart.input_only.lambda_at_grid_boundary
                        ),
                        "input_coefficients": flexible.input_coefficients.tolist(),
                        "near_bound_parameters": [
                            name
                            for name, flag in zip(
                                (
                                    *PARAMETER_NAMES[:4],
                                    *(
                                        f"spline_c{index}"
                                        for index in range(flexible.input_coefficients.size)
                                    ),
                                ),
                                flexible.near_bound,
                                strict=True,
                            )
                            if flag
                        ],
                        "optimization": {
                            "best_cost": flexible.cost,
                            "best_data_cost": flexible.data_cost,
                            "best_nfev": flexible.nfev,
                            "fisher_condition_number": flexible.fisher_condition_number,
                            "start_costs": [fit.cost for fit in flexible_multistart.fits],
                            "start_success": [fit.success for fit in flexible_multistart.fits],
                            "maximum_physiology_relative_spread": float(
                                np.max(
                                    [
                                        np.max(
                                            np.abs(
                                                fit.physiology_theta
                                                / flexible.physiology_theta
                                                - 1.0
                                            )
                                        )
                                        for fit in flexible_multistart.fits
                                        if fit.success
                                    ]
                                )
                            ),
                        },
                    },
                )
                records.append(flexible_record)

                choose_flexible = rigid_input_p < config["decision_rule"]["alpha"]
                selected_source = flexible_record if choose_flexible else rigid_record
                selected_record = json.loads(json.dumps(selected_source))
                selected_record["estimator"] = "selected_joint"
                selected_record["selected_kind"] = (
                    "flexible_joint" if choose_flexible else "rigid_joint"
                )
                selected_record["rigid_input_p_value"] = rigid_input_p
                records.append(selected_record)

    summary = summarize(records, truth)
    gates = config["pilot_gates"]
    group_summaries = summary["groups"]
    selector = summary["selector"]
    biphasic_rigid = group_summaries["matched_biphasic|noise=0.050|rigid_joint"]
    biphasic_selected = group_summaries["matched_biphasic|noise=0.050|selected_joint"]
    reduction = 1.0 - (
        biphasic_selected["median_challenge_rmse"]
        / biphasic_rigid["median_challenge_rmse"]
    )
    gate_results = {
        "exact_input_representation": all(
            check["within_tolerance"] for check in representation_checks.values()
        ),
        "all_group_fit_success": all(
            group["fit_success_fraction"] >= gates["min_fit_success_fraction"]
            for group in group_summaries.values()
        ),
        "correct_5_percent_false_flexible": (
            selector["correct_biexponential|noise=0.050"]["flexible_fraction"]
            <= gates["max_correct_input_false_flexible_fraction"]
        ),
        "biphasic_5_percent_detected": (
            selector["matched_biphasic|noise=0.050"]["flexible_fraction"]
            >= gates["min_biphasic_5_percent_flexible_fraction"]
        ),
        "biphasic_5_percent_challenge_improved": (
            reduction >= gates["min_biphasic_5_percent_challenge_rmse_reduction_fraction"]
        ),
        "selected_correct_5_percent_SI_recovery": (
            group_summaries["correct_biexponential|noise=0.050|selected_joint"][
                "parameters"
            ]["SI"]["median_absolute_relative_error"]
            <= gates["max_selected_correct_5_percent_median_SI_relative_error"]
        ),
    }
    return {
        "study_id": config["study"]["id"],
        "scientific_status": config["study"]["scientific_status"],
        "source_configuration_sha256": source_hash,
        "configuration_sha256": config_hash,
        "execution": {
            "shard_index": shard_index,
            "shard_count": shard_count,
            "seeds": selected_seeds,
        },
        "truth": truth,
        "representation_checks": representation_checks,
        "summary": summary,
        "pilot_gates": gate_results,
        "pilot_passed": all(gate_results.values()),
        "runtime_seconds": time.perf_counter() - started,
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, default=DEFAULT_SOURCE_CONFIG)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    result = run(
        args.source_config,
        args.config,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    compact = {key: value for key, value in result.items() if key != "records"}
    print(json.dumps(compact, indent=2, sort_keys=True))
    return 0 if result["pilot_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
