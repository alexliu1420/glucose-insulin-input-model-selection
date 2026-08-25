"""Derive the held-out precision-run size from the frozen downstream pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

STUDY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STUDY_ROOT.parents[1]
DEFAULT_PILOT = PROJECT_ROOT / "results" / "p1_s1_heldout_policy_risk_pilot.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "p1_s1_heldout_precision_design.json"
PARAMETERS = ("SG", "p2", "p3", "G0", "SI")
OUTCOMES = ("component_composite", "SI", "challenge_mse")

CONTRASTS = (
    ("log_gaussian_unimodal", 0.6, 0.05, "selected_joint", "flexible_joint"),
    ("log_gaussian_unimodal", 1.0, 0.05, "flexible_joint", "rigid_joint"),
    ("delayed_two_log_gaussian", 1.0, 0.05, "flexible_joint", "rigid_joint"),
    ("log_gaussian_unimodal", 1.0, 0.15, "rigid_joint", "plugin_linear"),
    ("log_gaussian_unimodal", 1.0, 0.15, "flexible_joint", "rigid_joint"),
    ("delayed_two_log_gaussian", 1.0, 0.15, "selected_joint", "rigid_joint"),
    ("delayed_two_log_gaussian", 1.0, 0.15, "selected_joint", "flexible_joint"),
)
PRIMARY = (
    (*CONTRASTS[0], "component_composite", "greater_than_zero"),
    (*CONTRASTS[1], "component_composite", "less_than_zero"),
    (*CONTRASTS[2], "challenge_mse", "less_than_zero"),
    (*CONTRASTS[3], "component_composite", "greater_than_zero"),
    (*CONTRASTS[4], "challenge_mse", "greater_than_zero"),
    (*CONTRASTS[5], "challenge_mse", "less_than_zero"),
)
HALF_WIDTH_TARGETS = {
    0.05: {"component_composite": 0.006, "SI": 0.001, "challenge_mse": 0.5},
    0.15: {"component_composite": 0.05, "SI": 0.005, "challenge_mse": 4.0},
}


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


def _contrast_name(spec: tuple[object, ...], outcome: str) -> str:
    family, severity, noise, first, second = spec
    return (
        f"{family}|severity={severity:.3f}|noise={noise:.3f}|"
        f"{first}_minus_{second}|{outcome}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, default=DEFAULT_PILOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    pilot_bytes = args.pilot.read_bytes()
    pilot_hash = hashlib.sha256(pilot_bytes).hexdigest().upper()
    pilot = json.loads(pilot_bytes)
    truth = pilot["truth"]
    lookup = {
        (
            record["seed"],
            record["family"],
            float(record["severity"]),
            float(record["insulin_error_scale"]),
            record["estimator"],
        ): record
        for record in pilot["records"]
    }
    seeds = sorted({record["seed"] for record in pilot["records"]})
    z_value = float(norm.ppf(0.975))
    calculations: dict[str, object] = {}
    required_sizes = []
    paired_values: dict[str, np.ndarray] = {}
    for spec in CONTRASTS:
        family, severity, noise, first, second = spec
        for outcome in OUTCOMES:
            values = np.asarray(
                [
                    _losses(lookup[(seed, family, severity, noise, first)], truth)[
                        outcome
                    ]
                    - _losses(lookup[(seed, family, severity, noise, second)], truth)[
                        outcome
                    ]
                    for seed in seeds
                ]
            )
            standard_deviation = float(np.std(values, ddof=1))
            target = HALF_WIDTH_TARGETS[noise][outcome]
            required = max(2, math.ceil((z_value * standard_deviation / target) ** 2))
            name = _contrast_name(spec, outcome)
            paired_values[name] = values
            required_sizes.append(required)
            calculations[name] = {
                "pilot_mean_difference": float(np.mean(values)),
                "pilot_paired_standard_deviation": standard_deviation,
                "target_95_percent_normal_half_width": target,
                "required_replicates_normal_approximation": required,
            }

    maximum_required = max(required_sizes)
    shard_multiple = 12
    selected_replicates = math.ceil(maximum_required / shard_multiple) * shard_multiple
    familywise_alpha = 0.05
    bonferroni_alpha = familywise_alpha / len(PRIMARY)
    critical = float(norm.ppf(1.0 - bonferroni_alpha / 2.0))
    primary_power = {}
    for family, severity, noise, first, second, outcome, direction in PRIMARY:
        spec = (family, severity, noise, first, second)
        name = _contrast_name(spec, outcome)
        values = paired_values[name]
        standardized_effect = abs(float(np.mean(values) / np.std(values, ddof=1)))
        noncentrality = standardized_effect * math.sqrt(selected_replicates)
        approximate_power = float(
            norm.sf(critical - noncentrality) + norm.cdf(-critical - noncentrality)
        )
        primary_power[name] = {
            "direction": direction,
            "pilot_standardized_effect_magnitude": standardized_effect,
            "bonferroni_two_sided_alpha": bonferroni_alpha,
            "approximate_normal_power_at_selected_n": approximate_power,
        }

    design = {
        "scientific_status": "prospective design calculation from held-out pilot",
        "pilot_result_sha256": pilot_hash,
        "pilot_replicates": len(seeds),
        "precision_rule": {
            "confidence": 0.95,
            "normal_approximation": True,
            "half_width_targets_by_noise": HALF_WIDTH_TARGETS,
            "maximum_calculated_replicates": maximum_required,
            "rounding_multiple": shard_multiple,
            "selected_replicates": selected_replicates,
            "primary_familywise_alpha": familywise_alpha,
            "primary_multiplicity_method": "Holm; Bonferroni used only for power audit",
        },
        "calculations": calculations,
        "primary_power_audit": primary_power,
    }
    args.output.write_text(
        json.dumps(design, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(design["precision_rule"], indent=2))
    print(
        json.dumps(
            {
                name: values["approximate_normal_power_at_selected_n"]
                for name, values in primary_power.items()
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
