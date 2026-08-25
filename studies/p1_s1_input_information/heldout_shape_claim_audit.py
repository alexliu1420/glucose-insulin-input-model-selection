"""Independently reconstruct held-out-shape input-only claims from raw records."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.stats import chi2

STUDY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STUDY_ROOT.parents[1]
DEFAULT_CONFIG = STUDY_ROOT / "config" / "heldout_shape_probe.toml"
DEFAULT_RESULT = PROJECT_ROOT / "results" / "p1_s1_heldout_shape_probe.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "p1_s1_heldout_shape_claim_audit.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _transition_cells(
    rates: dict[float, float], targets: list[float]
) -> list[float]:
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
            selected.add(min(severities, key=lambda severity: abs(rates[severity] - target)))
    return sorted(selected)


def audit(config_path: Path, result_path: Path) -> dict[str, object]:
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    records = result["records"]
    seeds = list(
        range(
            config["probe"]["seed_start"],
            config["probe"]["seed_start"] + config["probe"]["replicates"],
        )
    )
    families = sorted(config["generators"])
    severities = [float(value) for value in config["probe"]["severity"]]
    noises = [float(value) for value in config["probe"]["insulin_error_scales"]]
    expected_keys = {
        (seed, family, severity, noise)
        for seed in seeds
        for family in families
        for severity in severities
        for noise in noises
    }
    keys = {
        (
            int(record["seed"]),
            str(record["family"]),
            float(record["severity"]),
            float(record["insulin_error_scale"]),
        )
        for record in records
    }
    checks: dict[str, bool] = {
        "configuration_hash": result["probe_configuration_sha256"]
        == _sha256(config_path),
        "record_count": len(records) == len(expected_keys),
        "unique_complete_keys": keys == expected_keys and len(records) == len(keys),
        "all_numerical_gates": bool(result["passed_numerical_gates"]),
        "stored_common_null_check": bool(
            result["gate_results"]["common_null_identity"]
        ),
    }

    alpha = float(config["decision_rule"]["alpha"])
    degrees_of_freedom: int | None = None
    reconstructed_decisions = []
    reconstructed_statistics = []
    reconstructed_p_values = []
    for record in records:
        record_degrees_of_freedom = int(record["degrees_of_freedom"])
        statistic = 2.0 * float(record["best_cost"])
        p_value = float(chi2.sf(statistic, record_degrees_of_freedom))
        degrees_of_freedom = record_degrees_of_freedom
        reconstructed_statistics.append(
            np.isclose(statistic, float(record["statistic"]), rtol=1e-12, atol=1e-12)
        )
        reconstructed_p_values.append(
            np.isclose(p_value, float(record["p_value"]), rtol=1e-12, atol=1e-14)
        )
        reconstructed_decisions.append(
            bool(record["select_flexible"]) == bool(p_value < alpha)
        )
    checks["statistics_from_cost"] = all(reconstructed_statistics)
    checks["p_values_from_reference"] = all(reconstructed_p_values)
    checks["decisions_from_frozen_alpha"] = all(reconstructed_decisions)
    checks["constant_degrees_of_freedom"] = degrees_of_freedom is not None and {
        int(record["degrees_of_freedom"]) for record in records
    } == {degrees_of_freedom}

    lookup = {
        (
            int(record["seed"]),
            str(record["family"]),
            float(record["severity"]),
            float(record["insulin_error_scale"]),
        ): record
        for record in records
    }
    first_family, second_family = families
    common_null_pairs = []
    for seed in seeds:
        for noise in noises:
            first = dict(lookup[(seed, first_family, 0.0, noise)])
            second = dict(lookup[(seed, second_family, 0.0, noise)])
            first.pop("family")
            second.pop("family")
            common_null_pairs.append(first == second)
    checks["reconstructed_common_null_identity"] = all(common_null_pairs)

    counts: defaultdict[tuple[str, float, float], int] = defaultdict(int)
    totals: defaultdict[tuple[str, float, float], int] = defaultdict(int)
    for record in records:
        key = (
            str(record["family"]),
            float(record["severity"]),
            float(record["insulin_error_scale"]),
        )
        totals[key] += 1
        counts[key] += int(bool(record["select_flexible"]))
    selection_rates: dict[str, dict[str, float]] = {}
    downstream_cells: dict[str, list[float]] = {}
    targets = [float(value) for value in config["interpretation"]["transition_probabilities"]]
    for family in families:
        for noise in noises:
            name = f"{family}|noise={noise:.3f}"
            rates = {
                severity: counts[(family, severity, noise)]
                / totals[(family, severity, noise)]
                for severity in severities
            }
            selection_rates[name] = {
                f"severity={severity:.3f}": rate
                for severity, rate in rates.items()
            }
            downstream_cells[name] = _transition_cells(rates, targets)

    near_bound_fractions = [
        sum(bool(record["near_bound"]) for record in records if (
            str(record["family"]),
            float(record["severity"]),
            float(record["insulin_error_scale"]),
        ) == key) / total
        for key, total in totals.items()
    ]
    fit_summary = {
        "all_best_fits_successful": all(
            bool(record["best_fit_success"]) for record in records
        ),
        "all_starts_successful": all(
            bool(record["all_starts_successful"]) for record in records
        ),
        "maximum_cell_near_bound_fraction": max(near_bound_fractions),
    }

    return {
        "study_id": result["study_id"],
        "configuration_sha256": _sha256(config_path),
        "source_result_sha256": _sha256(result_path),
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "record_count": len(records),
        "degrees_of_freedom": degrees_of_freedom,
        "fit_summary": fit_summary,
        "selection_rates": selection_rates,
        "downstream_cells_from_frozen_rule": downstream_cells,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = audit(args.config.resolve(), args.result.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0 if output["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
