"""Independently reconstruct the frozen held-out precision primary analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
from scipy.stats import skew, ttest_1samp

STUDY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STUDY_ROOT.parents[1]
DEFAULT_FIT_CONFIG = STUDY_ROOT / "config" / "heldout_precision.toml"
DEFAULT_ANALYSIS_CONFIG = STUDY_ROOT / "config" / "heldout_precision_analysis.toml"
DEFAULT_RESULT = PROJECT_ROOT / "results" / "p1_s1_heldout_precision.json"
DEFAULT_PRIMARY = PROJECT_ROOT / "results" / "p1_s1_heldout_precision_primary.json"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "results" / "p1_s1_heldout_precision_primary_audit.json"
)
PARAMETERS = ("SG", "p2", "p3", "G0", "SI")
POLICIES = ("plugin_linear", "rigid_joint", "flexible_joint", "selected_joint")


def _losses(record: dict[str, object], truth: dict[str, float]) -> dict[str, float]:
    losses = {
        name: float(np.log(record["estimate"][name] / truth[name]) ** 2)
        for name in PARAMETERS
    }
    losses["component_composite"] = float(
        np.mean([losses[name] for name in ("SG", "p2", "p3")])
    )
    losses["challenge_mse"] = float(record["challenge"]["rmse"] ** 2)
    return losses


def _holm(p_values: dict[str, float]) -> dict[str, float]:
    names = sorted(p_values, key=p_values.get)
    adjusted: dict[str, float] = {}
    previous = 0.0
    for index, name in enumerate(names):
        candidate = (len(names) - index) * p_values[name]
        previous = max(previous, candidate)
        adjusted[name] = min(previous, 1.0)
    return adjusted


def _bootstrap(
    values: np.ndarray,
    *,
    confidence: float,
    replicates: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    sample_indices = rng.integers(0, len(values), size=(replicates, len(values)))
    distribution = values[sample_indices].mean(axis=1)
    alpha = 1.0 - confidence
    return (
        float(np.quantile(distribution, alpha / 2.0)),
        float(np.quantile(distribution, 1.0 - alpha / 2.0)),
    )


def _randomization_p(
    values: np.ndarray,
    *,
    replicates: int,
    rng: np.random.Generator,
) -> float:
    observed = abs(float(values.mean()))
    exceedances = 0
    for start in range(0, replicates, 10000):
        count = min(10000, replicates - start)
        signs = rng.integers(0, 2, size=(count, len(values)), dtype=np.int8) * 2 - 1
        permuted = (signs * values).mean(axis=1)
        exceedances += int(np.sum(np.abs(permuted) >= observed))
    return (exceedances + 1.0) / (replicates + 1.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-config", type=Path, default=DEFAULT_FIT_CONFIG)
    parser.add_argument("--analysis-config", type=Path, default=DEFAULT_ANALYSIS_CONFIG)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--primary", type=Path, default=DEFAULT_PRIMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    fit_bytes = args.fit_config.read_bytes()
    analysis_bytes = args.analysis_config.read_bytes()
    result_bytes = args.result.read_bytes()
    primary_bytes = args.primary.read_bytes()
    fit_hash = hashlib.sha256(fit_bytes).hexdigest().upper()
    analysis_hash = hashlib.sha256(analysis_bytes).hexdigest().upper()
    result_hash = hashlib.sha256(result_bytes).hexdigest().upper()
    primary_hash = hashlib.sha256(primary_bytes).hexdigest().upper()
    fit_config = tomllib.loads(fit_bytes.decode("utf-8"))
    analysis_config = tomllib.loads(analysis_bytes.decode("utf-8"))
    result = json.loads(result_bytes)
    primary_result = json.loads(primary_bytes)
    records = result["records"]
    truth = result["truth"]

    expected_seeds = set(
        range(
            fit_config["experiment"]["seed_start"],
            fit_config["experiment"]["seed_start"]
            + fit_config["experiment"]["replicates"],
        )
    )
    expected_keys = {
        (
            seed,
            str(cell["family"]),
            float(cell["severity"]),
            float(cell["insulin_error_scale"]),
            policy,
        )
        for seed in expected_seeds
        for cell in fit_config["experiment"]["cells"]
        for policy in POLICIES
    }
    record_keys = [
        (
            record["seed"],
            record["family"],
            float(record["severity"]),
            float(record["insulin_error_scale"]),
            record["estimator"],
        )
        for record in records
    ]
    lookup = {key: record for key, record in zip(record_keys, records, strict=True)}
    checks: dict[str, bool] = {
        "analysis_to_fit_hash": analysis_config["study"][
            "fit_configuration_sha256"
        ]
        == fit_hash,
        "result_to_fit_hash": result["configuration_sha256"] == fit_hash,
        "primary_to_fit_hash": primary_result["fit_configuration_sha256"] == fit_hash,
        "primary_to_analysis_hash": primary_result["analysis_configuration_sha256"]
        == analysis_hash,
        "primary_to_result_hash": primary_result["precision_result_sha256"]
        == result_hash,
        "record_coverage": set(record_keys) == expected_keys
        and len(record_keys) == len(set(record_keys)),
        "numerical_gates": result["passed_numerical_gates"],
    }

    settings = analysis_config["analysis"]
    bootstrap_rng = np.random.default_rng(settings["paired_bootstrap_seed"])
    randomization_rng = np.random.default_rng(settings["sign_flip_seed"])
    reconstructed: dict[str, object] = {}
    raw_p_values: dict[str, float] = {}
    for specification in analysis_config["primary"]:
        name = specification["id"]
        prefix = (
            specification["family"],
            float(specification["severity"]),
            float(specification["insulin_error_scale"]),
        )
        first = specification["first_policy"]
        second = specification["second_policy"]
        outcome = specification["outcome"]
        differences = np.asarray(
            [
                _losses(lookup[(seed, *prefix, first)], truth)[outcome]
                - _losses(lookup[(seed, *prefix, second)], truth)[outcome]
                for seed in sorted(expected_seeds)
            ]
        )
        test = ttest_1samp(differences, popmean=0.0)
        raw_p_values[name] = float(test.pvalue)
        reconstructed[name] = {
            "mean_difference": float(differences.mean()),
            "paired_standard_deviation": float(differences.std(ddof=1)),
            "standardized_mean_difference": float(
                differences.mean() / differences.std(ddof=1)
            ),
            "percentile_interval": _bootstrap(
                differences,
                confidence=settings["confidence"],
                replicates=settings["paired_bootstrap_replicates"],
                rng=bootstrap_rng,
            ),
            "paired_t_statistic": float(test.statistic),
            "paired_t_two_sided_p_value": float(test.pvalue),
            "sign_flip_two_sided_p_value_sensitivity": _randomization_p(
                differences,
                replicates=settings["sign_flip_replicates"],
                rng=randomization_rng,
            ),
            "difference_distribution_diagnostics": {
                "minimum": float(differences.min()),
                "median": float(np.median(differences)),
                "maximum": float(differences.max()),
                "skewness": float(skew(differences, bias=False)),
            },
        }

    adjusted = _holm(raw_p_values)
    for specification in analysis_config["primary"]:
        name = specification["id"]
        values = reconstructed[name]
        direction = specification["expected_direction"]
        correct_direction = (
            direction == "greater_than_zero" and values["mean_difference"] > 0
        ) or (direction == "less_than_zero" and values["mean_difference"] < 0)
        values["holm_adjusted_p_value"] = adjusted[name]
        values["correct_frozen_direction"] = correct_direction
        values["directionally_supported"] = bool(
            correct_direction and adjusted[name] < settings["familywise_alpha"]
        )
        stored = primary_result["primary"][name]
        scalar_keys = {
            "mean_difference",
            "paired_standard_deviation",
            "standardized_mean_difference",
            "paired_t_statistic",
            "paired_t_two_sided_p_value",
            "sign_flip_two_sided_p_value_sensitivity",
            "holm_adjusted_p_value",
        }
        scalar_match = all(np.isclose(values[key], stored[key]) for key in scalar_keys)
        interval_match = np.allclose(
            values["percentile_interval"], stored["percentile_interval"]
        )
        diagnostic_match = all(
            np.isclose(value, stored["difference_distribution_diagnostics"][key])
            for key, value in values["difference_distribution_diagnostics"].items()
        )
        status_match = all(
            values[key] == stored[key]
            for key in ("correct_frozen_direction", "directionally_supported")
        )
        checks[f"primary_{name}"] = bool(
            scalar_match and interval_match and diagnostic_match and status_match
        )

    checks["all_primary_status"] = primary_result[
        "all_primary_directionally_supported"
    ] == all(values["directionally_supported"] for values in reconstructed.values())
    audit = {
        "scientific_status": "independent precision primary-claim reconstruction",
        "fit_configuration_sha256": fit_hash,
        "analysis_configuration_sha256": analysis_hash,
        "precision_result_sha256": result_hash,
        "primary_result_sha256": primary_hash,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "reconstructed_primary": reconstructed,
    }
    args.output.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in audit.items() if key != "reconstructed_primary"},
            indent=2,
        )
    )
    return 0 if audit["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
