"""Strictly combine held-out-family downstream policy-risk shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from pathlib import Path

from heldout_policy_risk_pilot import (
    DEFAULT_BOUNDARY_CONFIG,
    DEFAULT_BOUNDARY_RESULT,
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT,
    DEFAULT_SOURCE_CONFIG,
    POLICIES,
    summarize,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("shards", nargs="+", type=Path)
    parser.add_argument("--source-config", type=Path, default=DEFAULT_SOURCE_CONFIG)
    parser.add_argument("--boundary-config", type=Path, default=DEFAULT_BOUNDARY_CONFIG)
    parser.add_argument("--boundary-result", type=Path, default=DEFAULT_BOUNDARY_RESULT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    source_bytes = args.source_config.resolve().read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest().upper()
    source_config = tomllib.loads(source_bytes.decode("utf-8"))
    boundary_config_hash = hashlib.sha256(
        args.boundary_config.resolve().read_bytes()
    ).hexdigest().upper()
    boundary_result_hash = hashlib.sha256(
        args.boundary_result.resolve().read_bytes()
    ).hexdigest().upper()
    config_bytes = args.config.resolve().read_bytes()
    config_hash = hashlib.sha256(config_bytes).hexdigest().upper()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    parts = [json.loads(path.read_text(encoding="utf-8")) for path in args.shards]
    if any(
        part["source_configuration_sha256"] != source_hash
        or part["boundary_configuration_sha256"] != boundary_config_hash
        or part["boundary_result_sha256"] != boundary_result_hash
        or part["configuration_sha256"] != config_hash
        for part in parts
    ):
        raise ValueError("all shards must use the selected frozen sources")
    shard_counts = {part["execution"]["shard_count"] for part in parts}
    shard_indices = {part["execution"]["shard_index"] for part in parts}
    if len(shard_counts) != 1 or shard_indices != set(range(shard_counts.pop())):
        raise ValueError("shards must contain every unique index for one shard count")
    seeds = [seed for part in parts for seed in part["execution"]["seeds"]]
    expected_seeds = list(
        range(
            config["experiment"]["seed_start"],
            config["experiment"]["seed_start"]
            + config["experiment"]["replicates"],
        )
    )
    if sorted(seeds) != expected_seeds or len(seeds) != len(set(seeds)):
        raise ValueError("combined shards must cover every frozen seed exactly once")
    if any(
        part["representation_checks"] != parts[0]["representation_checks"]
        for part in parts[1:]
    ):
        raise ValueError("representation checks differ across shards")

    records = [record for part in parts for record in part["records"]]
    expected_keys = {
        (
            seed,
            str(cell["family"]),
            float(cell["severity"]),
            float(cell["insulin_error_scale"]),
            policy,
        )
        for seed in expected_seeds
        for cell in config["experiment"]["cells"]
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
    if set(record_keys) != expected_keys or len(record_keys) != len(set(record_keys)):
        raise ValueError("combined records must contain every frozen fit exactly once")
    lookup = {key: record for key, record in zip(record_keys, records, strict=True)}
    alpha = source_config["decision_rule"]["alpha"]
    for seed, family, severity, noise in {
        (seed, family, severity, noise)
        for seed, family, severity, noise, _ in expected_keys
    }:
        selected = lookup[(seed, family, severity, noise, "selected_joint")]
        expected_kind = (
            "flexible_joint"
            if selected["rigid_input_p_value"] < alpha
            else "rigid_joint"
        )
        source = lookup[(seed, family, severity, noise, expected_kind)]
        if selected["selected_kind"] != expected_kind:
            raise ValueError("stored selected policy does not match the frozen rule")
        for field in ("estimate", "challenge", "success", "in_sample_glucose_rmse"):
            if selected[field] != source[field]:
                raise ValueError("selected record does not copy its chosen estimator")

    families = sorted({str(cell["family"]) for cell in config["experiment"]["cells"]})
    first_family, second_family = families
    common_null_identity = True
    for seed in expected_seeds:
        for noise in sorted(
            {float(cell["insulin_error_scale"]) for cell in config["experiment"]["cells"]}
        ):
            for policy in POLICIES:
                first = dict(lookup[(seed, first_family, 0.0, noise, policy)])
                second = dict(lookup[(seed, second_family, 0.0, noise, policy)])
                for record in (first, second):
                    record.pop("family")
                    record.pop("generator")
                common_null_identity &= first == second

    truth = parts[0]["truth"]
    summary = summarize(records, truth, config)
    gate_results = {
        "exact_input_representation": all(
            item["within_tolerance"]
            for item in parts[0]["representation_checks"].values()
        ),
        "group_fit_success": all(
            policy["fit_success_fraction"]
            >= config["numerical_gates"]["min_group_fit_success_fraction"]
            for family_summary in summary["families"].values()
            for cell in family_summary["cells"].values()
            for policy in cell["policies"].values()
        ),
        "common_null_identity": common_null_identity,
    }
    result = {
        "study_id": config["study"]["id"],
        "scientific_status": config["study"]["scientific_status"],
        "source_configuration_sha256": source_hash,
        "boundary_configuration_sha256": boundary_config_hash,
        "boundary_result_sha256": boundary_result_hash,
        "configuration_sha256": config_hash,
        "execution": {
            "combined_shards": len(parts),
            "seeds": expected_seeds,
            "summed_runtime_seconds": sum(part["runtime_seconds"] for part in parts),
        },
        "truth": truth,
        "representation_checks": parts[0]["representation_checks"],
        "summary": summary,
        "numerical_gates": gate_results,
        "passed_numerical_gates": all(gate_results.values()),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))
    return 0 if result["passed_numerical_gates"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
