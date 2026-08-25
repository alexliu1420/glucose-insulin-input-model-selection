"""Map the frozen input-only diagnostic over two held-out input-shape families."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from glucose_id.flexible_input import bspline_design_matrix, clamped_bspline_knots
from glucose_id.input_estimation import fit_biexponential_input_multistart
from glucose_id.model import InsulinInput
from glucose_id.selector import rigid_input_lack_of_fit, wilson_interval
from glucose_id.synthetic import (
    BiexponentialInputParams,
    DelayedTwoLogGaussianInsulinInput,
    LogGaussianInsulinInput,
    biexponential_insulin,
)

STUDY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STUDY_ROOT.parents[1]
DEFAULT_SOURCE_CONFIG = STUDY_ROOT / "config" / "flexible_input_pilot.toml"
DEFAULT_CONFIG = STUDY_ROOT / "config" / "heldout_shape_probe.toml"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "p1_s1_heldout_shape_probe.json"


@dataclass(frozen=True)
class ConvexMixtureInsulinInput:
    """Above-basal convex path between two declared insulin inputs."""

    Ib: float
    reference: InsulinInput
    endpoint: InsulinInput
    severity: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.Ib) or self.Ib < 0:
            raise ValueError("Ib must be finite and non-negative")
        if not np.isfinite(self.severity) or not 0.0 <= self.severity <= 1.0:
            raise ValueError("severity must lie in [0, 1]")

    def __call__(self, time_value: float) -> float:
        reference_above = self.reference(time_value) - self.Ib
        endpoint_above = self.endpoint(time_value) - self.Ib
        return float(
            self.Ib
            + (1.0 - self.severity) * reference_above
            + self.severity * endpoint_above
        )


def _make_generators(
    source: dict[str, object], probe: dict[str, object]
) -> tuple[InsulinInput, dict[str, InsulinInput]]:
    ib = float(source["model"]["Ib"])
    reference_config = source["reference_input"]
    reference = biexponential_insulin(
        ib,
        BiexponentialInputParams(
            A=reference_config["A"],
            kd=reference_config["kd"],
            kr=reference_config["kr"],
        ),
    )
    unimodal = probe["generators"]["log_gaussian_unimodal"]
    delayed = probe["generators"]["delayed_two_log_gaussian"]
    if unimodal["kind"] != "log_gaussian" or delayed["kind"] != "delayed_two_log_gaussian":
        raise ValueError("held-out generator names and kinds do not match")
    endpoints: dict[str, InsulinInput] = {
        "log_gaussian_unimodal": LogGaussianInsulinInput(
            Ib=ib,
            amplitude=unimodal["amplitude"],
            t_peak=unimodal["t_peak"],
            log_width=unimodal["log_width"],
        ),
        "delayed_two_log_gaussian": DelayedTwoLogGaussianInsulinInput(
            Ib=ib,
            amplitude=delayed["amplitude"],
            time_scale=delayed["time_scale"],
            first_peak=delayed["first_peak"],
            first_log_width=delayed["first_log_width"],
            second_delay=delayed["second_delay"],
            second_peak=delayed["second_peak"],
            second_log_width=delayed["second_log_width"],
            second_amplitude_fraction=delayed["second_amplitude_fraction"],
        ),
    }
    return reference, endpoints


def _representation_error(
    generator: InsulinInput,
    sample_time: np.ndarray,
    dense_time: np.ndarray,
    source: dict[str, object],
) -> float:
    spline = source["spline"]
    knots = clamped_bspline_knots(
        float(dense_time[0]),
        float(dense_time[-1]),
        spline["internal_knots"],
        spline["degree"],
    )
    sampled_design = bspline_design_matrix(sample_time, knots, spline["degree"])
    dense_design = bspline_design_matrix(dense_time, knots, spline["degree"])
    sampled = np.asarray([generator(value) for value in sample_time])
    coefficients = np.linalg.lstsq(sampled_design, np.log(sampled), rcond=None)[0]
    predicted = np.exp(dense_design @ coefficients)
    exact = np.asarray([generator(value) for value in dense_time])
    return float(np.linalg.norm(predicted - exact) / np.linalg.norm(exact))


def _generator_audit(
    source: dict[str, object], probe: dict[str, object]
) -> dict[str, object]:
    ib = float(source["model"]["Ib"])
    t_end = float(source["experiment"]["t_end"])
    dt = float(probe["generator_audit"]["dense_dt"])
    dense_time = np.arange(0.0, t_end + 0.5 * dt, dt)
    sample_time = np.asarray(source["experiment"]["insulin_sample_times"], dtype=float)
    reference, endpoints = _make_generators(source, probe)
    reference_values = np.asarray([reference(value) for value in dense_time]) - ib
    reference_area = float(np.trapezoid(reference_values, dense_time))
    reference_peak = float(np.max(reference_values))
    cells: dict[str, object] = {}
    for family, endpoint in endpoints.items():
        for severity_value in probe["probe"]["severity"]:
            severity = float(severity_value)
            generator = ConvexMixtureInsulinInput(ib, reference, endpoint, severity)
            values = np.asarray([generator(value) for value in dense_time]) - ib
            area = float(np.trapezoid(values, dense_time))
            peak = float(np.max(values))
            key = f"{family}|severity={severity:.3f}"
            cells[key] = {
                "area": area,
                "area_relative_deviation": float(area / reference_area - 1.0),
                "peak": peak,
                "peak_relative_deviation": float(peak / reference_peak - 1.0),
                "peak_time": float(dense_time[int(np.argmax(values))]),
                "spline_representation_relative_l2_error": _representation_error(
                    generator, sample_time, dense_time, source
                ),
            }
    endpoint_cells = [
        cell
        for key, cell in cells.items()
        if key.endswith("severity=1.000")
    ]
    return {
        "reference_area": reference_area,
        "reference_peak": reference_peak,
        "cells": cells,
        "maximum_absolute_area_relative_deviation": float(
            max(abs(cell["area_relative_deviation"]) for cell in cells.values())
        ),
        "maximum_endpoint_absolute_peak_relative_deviation": float(
            max(abs(cell["peak_relative_deviation"]) for cell in endpoint_cells)
        ),
        "maximum_path_absolute_peak_relative_deviation": float(
            max(abs(cell["peak_relative_deviation"]) for cell in cells.values())
        ),
        "maximum_spline_representation_relative_l2_error": float(
            max(
                cell["spline_representation_relative_l2_error"]
                for cell in cells.values()
            )
        ),
    }


def summarize(
    records: list[dict[str, object]], probe: dict[str, object]
) -> dict[str, object]:
    confidence = float(probe["probe"]["interval_confidence"])
    groups: dict[str, object] = {}
    families = sorted({str(record["family"]) for record in records})
    for family in families:
        for noise_value in probe["probe"]["insulin_error_scales"]:
            noise = float(noise_value)
            for severity_value in probe["probe"]["severity"]:
                severity = float(severity_value)
                subset = [
                    record
                    for record in records
                    if record["family"] == family
                    and record["insulin_error_scale"] == noise
                    and record["severity"] == severity
                ]
                count = sum(bool(record["select_flexible"]) for record in subset)
                statistics = np.asarray([record["statistic"] for record in subset])
                p_values = np.asarray([record["p_value"] for record in subset])
                groups[f"{family}|severity={severity:.3f}|noise={noise:.3f}"] = {
                    "replicates": len(subset),
                    "flexible_count": int(count),
                    "flexible_fraction": float(count / len(subset)),
                    "flexible_fraction_wilson": list(
                        wilson_interval(count, len(subset), confidence=confidence)
                    ),
                    "best_fit_success_fraction": float(
                        np.mean([record["best_fit_success"] for record in subset])
                    ),
                    "all_starts_success_fraction": float(
                        np.mean([record["all_starts_successful"] for record in subset])
                    ),
                    "near_bound_fraction": float(
                        np.mean([record["near_bound"] for record in subset])
                    ),
                    "statistic_quantiles": {
                        f"q{q:.3f}": float(np.quantile(statistics, q))
                        for q in (0.1, 0.25, 0.5, 0.75, 0.9)
                    },
                    "p_value_quantiles": {
                        f"q{q:.3f}": float(np.quantile(p_values, q))
                        for q in (0.01, 0.1, 0.5, 0.9, 0.99)
                    },
                }
    return {"groups": groups}


def run(
    source_config_path: Path,
    probe_path: Path,
    *,
    shard_index: int = 0,
    shard_count: int = 1,
) -> dict[str, object]:
    started = time.perf_counter()
    source_bytes = source_config_path.read_bytes()
    probe_bytes = probe_path.read_bytes()
    source = tomllib.loads(source_bytes.decode("utf-8"))
    probe = tomllib.loads(probe_bytes.decode("utf-8"))
    source_hash = hashlib.sha256(source_bytes).hexdigest().upper()
    probe_hash = hashlib.sha256(probe_bytes).hexdigest().upper()
    if source_hash != probe["study"]["source_configuration_sha256"]:
        raise ValueError("held-out probe does not match the frozen source configuration")
    if probe["decision_rule"] != source["decision_rule"]:
        raise ValueError("held-out probe silently changed the decision rule")
    if not probe["probe"]["reuse_standard_normal_across_all_cells"]:
        raise ValueError("held-out probe requires paired standard-normal draws")
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("invalid shard selection")

    audit = _generator_audit(source, probe)
    gates = probe["numerical_gates"]
    audit_gate_results = {
        "area_control": audit["maximum_absolute_area_relative_deviation"]
        <= gates["max_area_relative_deviation"],
        "endpoint_peak_control": audit[
            "maximum_endpoint_absolute_peak_relative_deviation"
        ]
        <= gates["max_endpoint_peak_relative_deviation"],
        "path_peak_control": audit["maximum_path_absolute_peak_relative_deviation"]
        <= gates["max_path_peak_relative_deviation"],
        "spline_representation": audit[
            "maximum_spline_representation_relative_l2_error"
        ]
        <= gates["max_spline_representation_relative_l2_error"],
    }
    if not all(audit_gate_results.values()):
        raise RuntimeError("a held-out generator failed its frozen pre-outcome audit")

    sample_time = np.asarray(source["experiment"]["insulin_sample_times"], dtype=float)
    ib = float(source["model"]["Ib"])
    reference, endpoints = _make_generators(source, probe)
    generators = {
        (family, float(severity)): ConvexMixtureInsulinInput(
            ib, reference, endpoint, float(severity)
        )
        for family, endpoint in endpoints.items()
        for severity in probe["probe"]["severity"]
    }
    true_samples = {
        key: np.asarray([generator(value) for value in sample_time])
        for key, generator in generators.items()
    }
    bounds_config = source["bounds"]["insulin"]
    lower = np.asarray(bounds_config["lower"], dtype=float)
    upper = np.asarray(bounds_config["upper"], dtype=float)
    bounds = list(zip(lower, upper, strict=True))
    decision = probe["decision_rule"]
    fit = probe["fit"]
    all_seeds = list(
        range(
            probe["probe"]["seed_start"],
            probe["probe"]["seed_start"] + probe["probe"]["replicates"],
        )
    )
    selected_seeds = all_seeds[shard_index::shard_count]
    records: list[dict[str, object]] = []
    for seed in selected_seeds:
        standard_normal = np.random.default_rng(seed).standard_normal(sample_time.size)
        for (family, severity), insulin_true in true_samples.items():
            for noise_value in probe["probe"]["insulin_error_scales"]:
                noise = float(noise_value)
                observed = insulin_true * np.exp(noise * standard_normal)
                fits = fit_biexponential_input_multistart(
                    sample_time,
                    observed,
                    Ib=ib,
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
                log_theta = np.log(best.theta)
                distance = np.minimum(
                    log_theta - np.log(lower), np.log(upper) - log_theta
                ) / (np.log(upper) - np.log(lower))
                records.append(
                    {
                        "seed": seed,
                        "family": family,
                        "severity": severity,
                        "insulin_error_scale": noise,
                        "statistic": lack_of_fit.statistic,
                        "degrees_of_freedom": lack_of_fit.degrees_of_freedom,
                        "p_value": lack_of_fit.p_value,
                        "select_flexible": lack_of_fit.select_flexible,
                        "best_fit_success": best.success,
                        "all_starts_successful": all(item.success for item in fits),
                        "near_bound": bool(np.any(distance <= 0.01)),
                        "best_cost": best.cost,
                        "input_parameters": {
                            "A": float(best.theta[0]),
                            "kd": float(best.theta[1]),
                            "rate_gap": float(best.theta[2]),
                            "kr": float(best.theta[1] + best.theta[2]),
                        },
                    }
                )

    summary = summarize(records, probe)
    gate_results = {
        **audit_gate_results,
        "best_fit_success": all(
            group["best_fit_success_fraction"]
            >= gates["min_best_fit_success_fraction"]
            for group in summary["groups"].values()
        ),
    }
    return {
        "study_id": probe["study"]["id"],
        "scientific_status": probe["study"]["scientific_status"],
        "source_configuration_sha256": source_hash,
        "probe_configuration_sha256": probe_hash,
        "execution": {
            "shard_index": shard_index,
            "shard_count": shard_count,
            "seeds": selected_seeds,
        },
        "decision_rule": decision,
        "generator_audit": audit,
        "summary": summary,
        "gate_results": gate_results,
        "passed_numerical_gates": all(gate_results.values()),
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
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))
    return 0 if result["passed_numerical_gates"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

