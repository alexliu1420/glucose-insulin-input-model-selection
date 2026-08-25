"""Independently reconstruct held-out-family downstream policy-risk claims."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.stats import chi2, spearmanr

STUDY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STUDY_ROOT.parents[1]
DEFAULT_SOURCE = STUDY_ROOT / "config" / "flexible_input_pilot.toml"
DEFAULT_CONFIG = STUDY_ROOT / "config" / "heldout_policy_risk_pilot.toml"
DEFAULT_RESULT = PROJECT_ROOT / "results" / "p1_s1_heldout_policy_risk_pilot.json"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "results" / "p1_s1_heldout_policy_risk_claim_audit.json"
)
PARAMETERS = ("SG", "p2", "p3", "G0", "SI")
POLICIES = ("plugin_linear", "rigid_joint", "flexible_joint", "selected_joint")
PRIMARY = ("component_composite", "SI", "challenge_mse")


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


def _without_family_labels(record: dict[str, object]) -> dict[str, object]:
    copy = deepcopy(record)
    copy.pop("family", None)
    copy.pop("generator", None)
    return copy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, default=DEFAULT_SOURCE)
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
    truth = result["truth"]
    expected_seeds = set(
        range(
            config["experiment"]["seed_start"],
            config["experiment"]["seed_start"]
            + config["experiment"]["replicates"],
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
    lookup = {key: record for key, record in zip(record_keys, records, strict=True)}
    checks: dict[str, bool] = {
        "source_hash": result["source_configuration_sha256"] == source_hash
        and config["study"]["source_flexible_configuration_sha256"] == source_hash,
        "configuration_hash": result["configuration_sha256"] == config_hash,
        "record_keys": set(record_keys) == expected_keys
        and len(record_keys) == len(set(record_keys)),
        "all_finite_estimates": all(
            all(np.isfinite(record["estimate"][name]) for name in PARAMETERS)
            for record in records
        ),
        "all_challenge_losses_finite": all(
            np.isfinite(record["challenge"]["rmse"]) for record in records
        ),
    }
    alpha = source["decision_rule"]["alpha"]
    degrees_of_freedom = (
        len(source["experiment"]["insulin_sample_times"])
        - source["decision_rule"]["input_parameter_count"]
    )
    unique_cells = {
        (seed, family, severity, noise)
        for seed, family, severity, noise, _ in expected_keys
    }
    selector_checks = []
    optimization_checks = []
    for seed, family, severity, noise in unique_cells:
        policy_records = [
            lookup[(seed, family, severity, noise, policy)] for policy in POLICIES
        ]
        statistics = {record["rigid_input_statistic"] for record in policy_records}
        p_values = {record["rigid_input_p_value"] for record in policy_records}
        if len(statistics) != 1 or len(p_values) != 1:
            selector_checks.append(False)
            continue
        statistic = statistics.pop()
        p_value = p_values.pop()
        selected = lookup[(seed, family, severity, noise, "selected_joint")]
        expected_kind = "flexible_joint" if p_value < alpha else "rigid_joint"
        chosen = lookup[(seed, family, severity, noise, expected_kind)]
        selector_checks.append(
            np.isclose(p_value, chi2.sf(statistic, degrees_of_freedom))
            and selected["selected_kind"] == expected_kind
            and selected["estimate"] == chosen["estimate"]
            and selected["challenge"] == chosen["challenge"]
        )
        for policy in ("rigid_joint", "flexible_joint"):
            optimization = lookup[(seed, family, severity, noise, policy)][
                "optimization"
            ]
            optimization_checks.append(
                np.isclose(optimization["best_cost"], min(optimization["start_costs"]))
                and all(optimization["start_success"])
            )
    checks["selector_and_selected_copy"] = all(selector_checks)
    checks["stored_best_and_start_success"] = all(optimization_checks)

    families = sorted({str(cell["family"]) for cell in config["experiment"]["cells"]})
    null_records = {
        (seed, family, noise, policy): lookup[(seed, family, 0.0, noise, policy)]
        for seed in expected_seeds
        for family in families
        for noise in (0.05, 0.15)
        for policy in POLICIES
    }
    checks["common_null_identity"] = all(
        _without_family_labels(null_records[(seed, families[0], noise, policy)])
        == _without_family_labels(null_records[(seed, families[1], noise, policy)])
        for seed in expected_seeds
        for noise in (0.05, 0.15)
        for policy in POLICIES
    )

    reconstructed: dict[str, object] = {}
    for family in families:
        rng = np.random.default_rng(config["analysis"]["paired_bootstrap_seed"])
        family_cells = [
            cell for cell in config["experiment"]["cells"] if cell["family"] == family
        ]
        risks_by_cell: dict[tuple[float, float], dict[str, dict[str, float]]] = {}
        family_reconstruction: dict[str, object] = {}
        for cell in family_cells:
            severity = float(cell["severity"])
            noise = float(cell["insulin_error_scale"])
            name = f"severity={severity:.3f}|noise={noise:.3f}"
            seeds = sorted(expected_seeds)
            loss_names = list(
                _losses(lookup[(seeds[0], family, severity, noise, POLICIES[0])], truth)
            )
            arrays = {
                policy: np.asarray(
                    [
                        list(
                            _losses(
                                lookup[(seed, family, severity, noise, policy)], truth
                            ).values()
                        )
                        for seed in seeds
                    ]
                )
                for policy in POLICIES
            }
            risks = {
                policy: {
                    outcome: float(np.mean(arrays[policy][:, index]))
                    for index, outcome in enumerate(loss_names)
                }
                for policy in POLICIES
            }
            risks_by_cell[(severity, noise)] = risks
            stored = result["summary"]["families"][family]["cells"][name]
            risk_match = all(
                np.isclose(
                    risks[policy][outcome], stored["policies"][policy]["risk"][outcome]
                )
                for policy in POLICIES
                for outcome in loss_names
            )
            selection_fraction = np.mean(
                [
                    lookup[(seed, family, severity, noise, "selected_joint")][
                        "selected_kind"
                    ]
                    == "flexible_joint"
                    for seed in seeds
                ]
            )
            selection_match = np.isclose(
                selection_fraction, stored["flexible_selection_fraction"]
            )
            regret_match = True
            for outcome in PRIMARY:
                best_policy = min(POLICIES, key=lambda policy: risks[policy][outcome])
                best_risk = risks[best_policy][outcome]
                stored_regret = stored["empirical_regret"][outcome]
                regret_match = regret_match and stored_regret["best_policy"] == best_policy
                regret_match = regret_match and all(
                    np.isclose(
                        risks[policy][outcome] - best_risk,
                        stored_regret["by_policy"][policy],
                    )
                    for policy in POLICIES
                )
            paired_match = True
            for comparator in ("rigid_joint", "flexible_joint", "plugin_linear"):
                for outcome in PRIMARY:
                    index = loss_names.index(outcome)
                    differences = (
                        arrays["selected_joint"][:, index]
                        - arrays[comparator][:, index]
                    )
                    interval = _bootstrap_interval(
                        differences,
                        confidence=config["analysis"]["confidence"],
                        replicates=config["analysis"]["paired_bootstrap_replicates"],
                        rng=rng,
                    )
                    stored_contrast = stored["paired_selected_contrasts"][
                        f"selected_minus_{comparator}"
                    ][outcome]
                    paired_match = paired_match and np.isclose(
                        np.mean(differences), stored_contrast["mean_difference"]
                    )
                    paired_match = paired_match and np.allclose(
                        interval, stored_contrast["percentile_interval"]
                    )
            checks[f"cell_{family}_{name}"] = bool(
                risk_match and selection_match and regret_match and paired_match
            )
            family_reconstruction[name] = {
                "flexible_selection_fraction": float(selection_fraction),
                "primary_risk": {
                    policy: {outcome: risks[policy][outcome] for outcome in PRIMARY}
                    for policy in POLICIES
                },
            }

        relationship_match = True
        for noise in sorted({cell_noise for _, cell_noise in risks_by_cell}):
            cells = [cell for cell in risks_by_cell if cell[1] == noise]
            statistics = []
            outcomes = {
                "rigid_component_loss": [],
                "rigid_SI_loss": [],
                "rigid_challenge_mse": [],
                "flexible_advantage_component": [],
                "flexible_advantage_challenge": [],
            }
            for severity, _ in cells:
                for seed in sorted(expected_seeds):
                    rigid = lookup[(seed, family, severity, noise, "rigid_joint")]
                    flexible = lookup[(seed, family, severity, noise, "flexible_joint")]
                    rigid_loss = _losses(rigid, truth)
                    flexible_loss = _losses(flexible, truth)
                    statistics.append(rigid["rigid_input_statistic"])
                    outcomes["rigid_component_loss"].append(
                        rigid_loss["component_composite"]
                    )
                    outcomes["rigid_SI_loss"].append(rigid_loss["SI"])
                    outcomes["rigid_challenge_mse"].append(
                        rigid_loss["challenge_mse"]
                    )
                    outcomes["flexible_advantage_component"].append(
                        rigid_loss["component_composite"]
                        - flexible_loss["component_composite"]
                    )
                    outcomes["flexible_advantage_challenge"].append(
                        rigid_loss["challenge_mse"] - flexible_loss["challenge_mse"]
                    )
            stored_relationship = result["summary"]["families"][family][
                "diagnostic_relationships"
            ][f"noise={noise:.3f}"]
            relationship_match = relationship_match and all(
                np.isclose(
                    spearmanr(statistics, values).statistic,
                    stored_relationship[name]["spearman_rho"],
                )
                for name, values in outcomes.items()
            )
        checks[f"diagnostic_relationships_{family}"] = bool(relationship_match)
        stored_aggregate = result["summary"]["families"][family][
            "equal_cell_aggregate_risk_descriptive"
        ]
        checks[f"equal_cell_aggregate_{family}"] = all(
            np.isclose(
                np.mean([risks[policy][outcome] for risks in risks_by_cell.values()]),
                stored_aggregate[policy][outcome],
            )
            for policy in POLICIES
            for outcome in PRIMARY
        )
        reconstructed[family] = family_reconstruction

    audit = {
        "scientific_status": "independent post-result claim reconstruction",
        "source_configuration_sha256": source_hash,
        "configuration_sha256": config_hash,
        "heldout_policy_risk_result_sha256": result_hash,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "reconstructed_families": reconstructed,
    }
    args.output.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in audit.items() if key != "reconstructed_families"},
            indent=2,
        )
    )
    return 0 if audit["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
