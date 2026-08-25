"""Run the frozen primary analysis for the held-out-family precision study."""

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
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "p1_s1_heldout_precision_primary.json"
PARAMETERS = ("SG", "p2", "p3", "G0", "SI")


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


def _holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(ordered):
        running = max(running, (count - rank) * p_values[name])
        adjusted[name] = min(1.0, running)
    return adjusted


def _bootstrap_interval(
    values: np.ndarray,
    *,
    confidence: float,
    replicates: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    indices = rng.integers(0, values.size, size=(replicates, values.size))
    means = np.mean(values[indices], axis=1)
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(means, tail)), float(np.quantile(means, 1.0 - tail))


def _sign_flip_p_value(
    values: np.ndarray,
    *,
    replicates: int,
    rng: np.random.Generator,
    chunk_size: int = 10000,
) -> float:
    observed = abs(float(np.mean(values)))
    exceedances = 0
    completed = 0
    while completed < replicates:
        size = min(chunk_size, replicates - completed)
        signs = rng.integers(0, 2, size=(size, values.size), dtype=np.int8) * 2 - 1
        means = np.mean(signs * values, axis=1)
        exceedances += int(np.count_nonzero(np.abs(means) >= observed))
        completed += size
    return (exceedances + 1.0) / (replicates + 1.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-config", type=Path, default=DEFAULT_FIT_CONFIG)
    parser.add_argument("--analysis-config", type=Path, default=DEFAULT_ANALYSIS_CONFIG)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    fit_bytes = args.fit_config.read_bytes()
    analysis_bytes = args.analysis_config.read_bytes()
    result_bytes = args.result.read_bytes()
    fit_hash = hashlib.sha256(fit_bytes).hexdigest().upper()
    analysis_hash = hashlib.sha256(analysis_bytes).hexdigest().upper()
    result_hash = hashlib.sha256(result_bytes).hexdigest().upper()
    analysis_config = tomllib.loads(analysis_bytes.decode("utf-8"))
    result = json.loads(result_bytes)
    if analysis_config["study"]["fit_configuration_sha256"] != fit_hash:
        raise ValueError("analysis configuration does not match fit configuration")
    if result["configuration_sha256"] != fit_hash:
        raise ValueError("precision result does not match fit configuration")
    if not result["passed_numerical_gates"]:
        raise ValueError("precision result failed numerical gates")

    records = result["records"]
    truth = result["truth"]
    lookup = {
        (
            record["seed"],
            record["family"],
            float(record["severity"]),
            float(record["insulin_error_scale"]),
            record["estimator"],
        ): record
        for record in records
    }
    seeds = sorted({record["seed"] for record in records})
    analysis = analysis_config["analysis"]
    bootstrap_rng = np.random.default_rng(analysis["paired_bootstrap_seed"])
    sign_flip_rng = np.random.default_rng(analysis["sign_flip_seed"])
    primary: dict[str, object] = {}
    raw_p_values: dict[str, float] = {}
    for specification in analysis_config["primary"]:
        name = specification["id"]
        key_prefix = (
            specification["family"],
            float(specification["severity"]),
            float(specification["insulin_error_scale"]),
        )
        outcome = specification["outcome"]
        first_policy = specification["first_policy"]
        second_policy = specification["second_policy"]
        differences = np.asarray(
            [
                _losses(lookup[(seed, *key_prefix, first_policy)], truth)[outcome]
                - _losses(lookup[(seed, *key_prefix, second_policy)], truth)[outcome]
                for seed in seeds
            ]
        )
        t_result = ttest_1samp(differences, popmean=0.0)
        p_value = float(t_result.pvalue)
        raw_p_values[name] = p_value
        interval = _bootstrap_interval(
            differences,
            confidence=analysis["confidence"],
            replicates=analysis["paired_bootstrap_replicates"],
            rng=bootstrap_rng,
        )
        sign_flip_p_value = _sign_flip_p_value(
            differences,
            replicates=analysis["sign_flip_replicates"],
            rng=sign_flip_rng,
        )
        primary[name] = {
            "specification": specification,
            "replicates": len(differences),
            "mean_difference": float(np.mean(differences)),
            "paired_standard_deviation": float(np.std(differences, ddof=1)),
            "standardized_mean_difference": float(
                np.mean(differences) / np.std(differences, ddof=1)
            ),
            "percentile_interval": interval,
            "paired_t_statistic": float(t_result.statistic),
            "paired_t_two_sided_p_value": p_value,
            "sign_flip_two_sided_p_value_sensitivity": sign_flip_p_value,
            "difference_distribution_diagnostics": {
                "minimum": float(np.min(differences)),
                "median": float(np.median(differences)),
                "maximum": float(np.max(differences)),
                "skewness": float(skew(differences, bias=False)),
            },
        }

    adjusted = _holm_adjust(raw_p_values)
    alpha = analysis["familywise_alpha"]
    for name, values in primary.items():
        mean = values["mean_difference"]
        direction = values["specification"]["expected_direction"]
        correct_direction = (direction == "greater_than_zero" and mean > 0) or (
            direction == "less_than_zero" and mean < 0
        )
        values["holm_adjusted_p_value"] = adjusted[name]
        values["correct_frozen_direction"] = correct_direction
        values["directionally_supported"] = bool(
            correct_direction and adjusted[name] < alpha
        )

    output = {
        "scientific_status": "frozen primary analysis of fresh-seed precision result",
        "fit_configuration_sha256": fit_hash,
        "analysis_configuration_sha256": analysis_hash,
        "precision_result_sha256": result_hash,
        "primary": primary,
        "all_primary_directionally_supported": all(
            values["directionally_supported"] for values in primary.values()
        ),
    }
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
