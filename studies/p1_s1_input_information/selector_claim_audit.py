"""Independently reconstruct selector-calibration claims from stored records."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
from scipy.stats import chi2, kstest
from selector_calibration import DEFAULT_CONFIG, DEFAULT_SOURCE_CONFIG, _make_generators

from glucose_id.input_estimation import fit_biexponential_input_multistart
from glucose_id.selector import wilson_interval

STUDY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STUDY_ROOT.parents[1]
DEFAULT_RESULT = PROJECT_ROOT / "results" / "p1_s1_selector_calibration.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "p1_s1_selector_claim_audit.json"
REPLAY_SEEDS = (8000, 8079, 9418, 9999)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, default=DEFAULT_SOURCE_CONFIG)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    source_bytes = args.source_config.read_bytes()
    config_bytes = args.config.read_bytes()
    result_bytes = args.result.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest().upper()
    config_hash = hashlib.sha256(config_bytes).hexdigest().upper()
    result_hash = hashlib.sha256(result_bytes).hexdigest().upper()
    source = tomllib.loads(source_bytes.decode("utf-8"))
    config = tomllib.loads(config_bytes.decode("utf-8"))
    result = json.loads(result_bytes)
    records = result["records"]
    alpha = config["decision_rule"]["alpha"]
    fitted_count = config["decision_rule"]["input_parameter_count"]
    expected_df = len(source["experiment"]["insulin_sample_times"]) - fitted_count

    keys = [
        (record["seed"], record["generator"], record["insulin_error_scale"])
        for record in records
    ]
    expected_seeds = set(
        range(
            config["calibration"]["seed_start"],
            config["calibration"]["seed_start"]
            + config["calibration"]["replicates"],
        )
    )
    generators = sorted({record["generator"] for record in records})
    noises = sorted({record["insulin_error_scale"] for record in records})
    checks: dict[str, bool] = {
        "source_hash": result["source_configuration_sha256"] == source_hash,
        "configuration_hash": result["calibration_configuration_sha256"]
        == config_hash,
        "record_count": len(records)
        == len(expected_seeds) * len(generators) * len(noises),
        "unique_record_keys": len(keys) == len(set(keys)),
        "degrees_of_freedom": all(
            record["degrees_of_freedom"] == expected_df for record in records
        ),
        "statistic_equals_twice_cost": all(
            np.isclose(
                record["statistic"],
                2.0 * record["optimization"]["best_cost"],
                rtol=1e-12,
                atol=1e-12,
            )
            for record in records
        ),
        "p_values_recomputed": all(
            np.isclose(
                record["p_value"],
                chi2.sf(record["statistic"], expected_df),
                rtol=1e-13,
                atol=1e-15,
            )
            for record in records
        ),
        "decisions_recomputed": all(
            record["select_flexible"] == (record["p_value"] < alpha)
            for record in records
        ),
        "stored_best_is_minimum_start_cost": all(
            np.isclose(
                record["optimization"]["best_cost"],
                min(record["optimization"]["start_costs"]),
                rtol=1e-12,
                atol=1e-12,
            )
            for record in records
        ),
    }

    reconstructed: dict[str, object] = {}
    for generator in generators:
        for noise in noises:
            subset = [
                record
                for record in records
                if record["generator"] == generator
                and record["insulin_error_scale"] == noise
            ]
            name = f"{generator}|noise={noise:.3f}"
            group_seeds = {record["seed"] for record in subset}
            selected = sum(record["select_flexible"] for record in subset)
            interval = wilson_interval(
                selected,
                len(subset),
                confidence=config["calibration"]["interval_confidence"],
            )
            p_values = np.asarray([record["p_value"] for record in subset], dtype=float)
            stored = result["summary"]["groups"][name]
            group_match = (
                group_seeds == expected_seeds
                and selected == stored["flexible_count"]
                and np.isclose(selected / len(subset), stored["flexible_fraction"])
                and np.allclose(interval, stored["flexible_fraction_wilson"])
            )
            if generator == "correct_biexponential":
                ks = kstest(p_values, "uniform")
                group_match = group_match and np.isclose(
                    ks.statistic,
                    stored["uniform_p_value_ks"]["statistic"],
                )
            checks[f"summary_{name}"] = bool(group_match)
            reconstructed[name] = {
                "replicates": len(subset),
                "flexible_count": int(selected),
                "flexible_fraction": float(selected / len(subset)),
                "wilson_interval": list(interval),
            }

    sample_time = np.asarray(source["experiment"]["insulin_sample_times"], dtype=float)
    generator_functions = _make_generators(source)
    bounds_config = source["bounds"]["insulin"]
    bounds = list(zip(bounds_config["lower"], bounds_config["upper"], strict=True))
    record_lookup = {key: record for key, record in zip(keys, records, strict=True)}
    replay: list[dict[str, object]] = []
    for seed in REPLAY_SEEDS:
        normal = np.random.default_rng(seed).standard_normal(sample_time.size)
        for generator_name, generator in generator_functions.items():
            truth = np.asarray([generator(value) for value in sample_time], dtype=float)
            for noise in noises:
                observed = truth * np.exp(noise * normal)
                fits = fit_biexponential_input_multistart(
                    sample_time,
                    observed,
                    Ib=source["model"]["Ib"],
                    bounds=bounds,
                    error_scale=noise,
                    n_starts=config["fit"]["n_starts"],
                    seed=config["fit"]["multistart_seed_offset"] + seed,
                    max_nfev=config["fit"]["max_nfev"],
                )
                stored = record_lookup[(seed, generator_name, noise)]
                fit_match = np.isclose(
                    fits[0].cost,
                    stored["optimization"]["best_cost"],
                    rtol=1e-9,
                    atol=1e-9,
                ) and np.allclose(
                    fits[0].theta,
                    [
                        stored["input_parameters"]["A"],
                        stored["input_parameters"]["kd"],
                        stored["input_parameters"]["rate_gap"],
                    ],
                    rtol=1e-8,
                    atol=1e-10,
                )
                replay.append(
                    {
                        "seed": seed,
                        "generator": generator_name,
                        "insulin_error_scale": noise,
                        "fit_matches": bool(fit_match),
                    }
                )
    checks["stratified_fit_replay"] = all(item["fit_matches"] for item in replay)

    audit = {
        "scientific_status": "independent post-result claim reconstruction",
        "source_configuration_sha256": source_hash,
        "calibration_configuration_sha256": config_hash,
        "calibration_result_sha256": result_hash,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "reconstructed_groups": reconstructed,
        "stratified_replay": replay,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in audit.items() if key != "stratified_replay"}, indent=2))
    return 0 if audit["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
