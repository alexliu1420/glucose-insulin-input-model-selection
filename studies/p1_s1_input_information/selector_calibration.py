"""Run the input-only operating-characteristic study for the frozen selector."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import tomllib
from pathlib import Path

import numpy as np
from scipy.stats import kstest

from glucose_id.input_estimation import fit_biexponential_input_multistart
from glucose_id.model import InsulinInput
from glucose_id.selector import rigid_input_lack_of_fit, wilson_interval
from glucose_id.synthetic import (
    BiexponentialInputParams,
    BiphasicGammaInsulinInput,
    GammaInsulinInput,
    biexponential_insulin,
)

STUDY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STUDY_ROOT.parents[1]
DEFAULT_SOURCE_CONFIG = STUDY_ROOT / "config" / "flexible_input_pilot.toml"
DEFAULT_CONFIG = STUDY_ROOT / "config" / "selector_calibration.toml"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "p1_s1_selector_calibration.json"


def _make_generators(config: dict[str, object]) -> dict[str, InsulinInput]:
    ib = config["model"]["Ib"]
    reference = config["reference_input"]
    gamma = config["generators"]["matched_gamma"]
    biphasic = config["generators"]["matched_biphasic"]
    return {
        "correct_biexponential": biexponential_insulin(
            ib,
            BiexponentialInputParams(
                A=reference["A"], kd=reference["kd"], kr=reference["kr"]
            ),
        ),
        "matched_gamma": GammaInsulinInput(
            Ib=ib,
            amplitude=gamma["amplitude"],
            t_peak=gamma["t_peak"],
            power=gamma["power"],
        ),
        "matched_biphasic": BiphasicGammaInsulinInput(
            Ib=ib,
            amplitude=biphasic["amplitude"],
            first_t_peak=biphasic["first_t_peak"],
            second_delay=biphasic["second_delay"],
            second_t_peak=biphasic["second_t_peak"],
            second_amplitude_fraction=biphasic["second_amplitude_fraction"],
            power=biphasic["power"],
        ),
    }


def summarize(
    records: list[dict[str, object]],
    calibration: dict[str, object],
) -> tuple[dict[str, object], dict[str, bool]]:
    """Summarize selector rates and evaluate the frozen precision-aware gates."""

    confidence = calibration["calibration"]["interval_confidence"]
    groups: dict[str, object] = {}
    for generator in sorted({record["generator"] for record in records}):
        for noise in sorted({record["insulin_error_scale"] for record in records}):
            subset = [
                record
                for record in records
                if record["generator"] == generator
                and record["insulin_error_scale"] == noise
            ]
            selected_count = sum(record["select_flexible"] for record in subset)
            interval = wilson_interval(selected_count, len(subset), confidence=confidence)
            p_values = np.asarray([record["p_value"] for record in subset], dtype=float)
            statistics = np.asarray([record["statistic"] for record in subset], dtype=float)
            ks = kstest(p_values, "uniform")
            groups[f"{generator}|noise={noise:.3f}"] = {
                "replicates": len(subset),
                "best_fit_success_fraction": float(
                    np.mean([record["best_fit_success"] for record in subset])
                ),
                "all_starts_success_fraction": float(
                    np.mean([record["all_starts_successful"] for record in subset])
                ),
                "near_bound_fraction": float(
                    np.mean([record["near_bound"] for record in subset])
                ),
                "flexible_count": int(selected_count),
                "flexible_fraction": float(selected_count / len(subset)),
                "flexible_fraction_wilson": list(interval),
                "p_value_quantiles": {
                    f"q{quantile:.3f}": float(np.quantile(p_values, quantile))
                    for quantile in (0.001, 0.005, 0.01, 0.025, 0.05, 0.5, 0.95)
                },
                "statistic_quantiles": {
                    f"q{quantile:.3f}": float(np.quantile(statistics, quantile))
                    for quantile in (0.5, 0.95, 0.99, 0.995, 0.999)
                },
                "uniform_p_value_ks": {
                    "statistic": float(ks.statistic),
                    "p_value": float(ks.pvalue),
                    "interpret_only_for_correct_family": generator
                    == "correct_biexponential",
                },
            }

    gates = calibration["gates"]
    fit_groups = list(groups.values())
    gate_results = {
        "best_fit_success": all(
            group["best_fit_success_fraction"] >= gates["min_best_fit_success_fraction"]
            for group in fit_groups
        ),
        "correct_family_false_switch": all(
            groups[f"correct_biexponential|noise={noise:.3f}"][
                "flexible_fraction_wilson"
            ][1]
            <= gates["max_correct_family_wilson_upper"]
            for noise in calibration["calibration"]["insulin_error_scales"]
        ),
        "gamma_closure_switch": all(
            groups[f"matched_gamma|noise={noise:.3f}"]["flexible_fraction_wilson"][1]
            <= gates["max_gamma_wilson_upper"]
            for noise in calibration["calibration"]["insulin_error_scales"]
        ),
        "biphasic_detection": all(
            groups[f"matched_biphasic|noise={noise:.3f}"][
                "flexible_fraction_wilson"
            ][0]
            >= gates["min_biphasic_wilson_lower"]
            for noise in calibration["calibration"]["insulin_error_scales"]
        ),
    }
    return {"groups": groups}, gate_results


def run(
    source_config_path: Path,
    calibration_path: Path,
    *,
    shard_index: int = 0,
    shard_count: int = 1,
) -> dict[str, object]:
    started = time.perf_counter()
    source_bytes = source_config_path.read_bytes()
    calibration_bytes = calibration_path.read_bytes()
    source = tomllib.loads(source_bytes.decode("utf-8"))
    calibration = tomllib.loads(calibration_bytes.decode("utf-8"))
    source_hash = hashlib.sha256(source_bytes).hexdigest().upper()
    calibration_hash = hashlib.sha256(calibration_bytes).hexdigest().upper()
    if source_hash != calibration["study"]["source_configuration_sha256"]:
        raise ValueError("selector calibration does not match the frozen source")
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("shard_count must be positive and shard_index must select one shard")
    if not calibration["calibration"]["reuse_standard_normal_across_cells"]:
        raise ValueError("the frozen calibration requires paired standard-normal draws")
    if calibration["decision_rule"] != source["decision_rule"]:
        raise ValueError("selector calibration silently changed the decision rule")
    if calibration["calibration"]["insulin_error_scales"] != source["experiment"][
        "insulin_error_scales"
    ]:
        raise ValueError("selector calibration silently changed the noise levels")

    sample_time = np.asarray(source["experiment"]["insulin_sample_times"], dtype=float)
    generators = _make_generators(source)
    true_samples = {
        name: np.asarray([generator(value) for value in sample_time], dtype=float)
        for name, generator in generators.items()
    }
    input_bounds_config = source["bounds"]["insulin"]
    lower = np.asarray(input_bounds_config["lower"], dtype=float)
    upper = np.asarray(input_bounds_config["upper"], dtype=float)
    bounds = list(zip(lower, upper, strict=True))
    fit = calibration["fit"]
    decision = calibration["decision_rule"]
    degrees_of_freedom = sample_time.size - decision["input_parameter_count"]
    all_seeds = list(
        range(
            calibration["calibration"]["seed_start"],
            calibration["calibration"]["seed_start"]
            + calibration["calibration"]["replicates"],
        )
    )
    selected_seeds = all_seeds[shard_index::shard_count]
    records: list[dict[str, object]] = []
    for seed in selected_seeds:
        standard_normal = np.random.default_rng(seed).standard_normal(sample_time.size)
        for generator_name, insulin_true in true_samples.items():
            for noise in calibration["calibration"]["insulin_error_scales"]:
                observed = insulin_true * np.exp(noise * standard_normal)
                fits = fit_biexponential_input_multistart(
                    sample_time,
                    observed,
                    Ib=source["model"]["Ib"],
                    bounds=bounds,
                    error_scale=noise,
                    n_starts=fit["n_starts"],
                    seed=fit["multistart_seed_offset"] + seed,
                    max_nfev=fit["max_nfev"],
                )
                best = fits[0]
                lack_of_fit = rigid_input_lack_of_fit(
                    best.residuals,
                    fitted_parameter_count=decision["input_parameter_count"],
                    alpha=decision["alpha"],
                )
                if lack_of_fit.degrees_of_freedom != degrees_of_freedom:
                    raise RuntimeError("residual degrees of freedom changed unexpectedly")
                log_theta = np.log(best.theta)
                distance = np.minimum(
                    log_theta - np.log(lower), np.log(upper) - log_theta
                ) / (np.log(upper) - np.log(lower))
                successful = [candidate for candidate in fits if candidate.success]
                records.append(
                    {
                        "seed": seed,
                        "generator": generator_name,
                        "insulin_error_scale": noise,
                        "statistic": lack_of_fit.statistic,
                        "degrees_of_freedom": lack_of_fit.degrees_of_freedom,
                        "p_value": lack_of_fit.p_value,
                        "select_flexible": lack_of_fit.select_flexible,
                        "best_fit_success": best.success,
                        "all_starts_successful": all(candidate.success for candidate in fits),
                        "near_bound": bool(np.any(distance <= 0.01)),
                        "near_bound_parameters": [
                            name
                            for name, flag in zip(
                                ("A", "kd", "rate_gap"), distance <= 0.01, strict=True
                            )
                            if flag
                        ],
                        "input_parameters": {
                            "A": float(best.theta[0]),
                            "kd": float(best.theta[1]),
                            "rate_gap": float(best.theta[2]),
                            "kr": float(best.theta[1] + best.theta[2]),
                        },
                        "optimization": {
                            "best_cost": best.cost,
                            "best_nfev": best.nfev,
                            "start_costs": [candidate.cost for candidate in fits],
                            "start_success": [candidate.success for candidate in fits],
                            "maximum_parameter_relative_spread": float(
                                np.max(
                                    [
                                        np.max(np.abs(candidate.theta / best.theta - 1.0))
                                        for candidate in successful
                                    ]
                                )
                            ),
                        },
                    }
                )

    summary, gate_results = summarize(records, calibration)
    return {
        "study_id": calibration["study"]["id"],
        "scientific_status": calibration["study"]["scientific_status"],
        "source_configuration_sha256": source_hash,
        "calibration_configuration_sha256": calibration_hash,
        "execution": {
            "shard_index": shard_index,
            "shard_count": shard_count,
            "seeds": selected_seeds,
        },
        "decision_rule": decision,
        "summary": summary,
        "gate_results": gate_results,
        "passed_within_shard": all(gate_results.values()),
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
    if args.shard_count > 1 and args.output == DEFAULT_OUTPUT:
        parser.error("sharded execution requires an explicit output path")
    result = run(
        args.source_config.resolve(),
        args.config.resolve(),
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
