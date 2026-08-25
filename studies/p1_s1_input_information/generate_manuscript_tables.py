"""Generate manuscript tables and focused secondary diagnostics from frozen P1-S1 results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

STUDY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STUDY_ROOT.parents[1]
DEFAULT_PRECISION = PROJECT_ROOT / "results" / "p1_s1_heldout_precision.json"
DEFAULT_PRIMARY = PROJECT_ROOT / "results" / "p1_s1_heldout_precision_primary.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "manuscript" / "tables"
DEFAULT_AUDIT = PROJECT_ROOT / "results" / "p1_s1_manuscript_secondary_audit.json"

POLICIES = ("plugin_linear", "rigid_joint", "flexible_joint", "selected_joint")
POLICY_LABELS = {
    "plugin_linear": "Plug-in",
    "rigid_joint": "Rigid joint",
    "flexible_joint": "Flexible joint",
    "selected_joint": "Pretest selected",
}
OUTCOMES = (
    ("component_composite", "Component"),
    ("SI", "Derived SI"),
    ("challenge_mse", "Challenge MSE"),
)
CELLS = (
    ("Rigid truth, 5%", "log_gaussian_unimodal", 0.0, 0.05),
    ("Unimodal transition, 5%", "log_gaussian_unimodal", 0.6, 0.05),
    ("Unimodal endpoint, 5%", "log_gaussian_unimodal", 1.0, 0.05),
    ("Delayed endpoint, 5%", "delayed_two_log_gaussian", 1.0, 0.05),
    ("Rigid truth, 15%", "log_gaussian_unimodal", 0.0, 0.15),
    ("Unimodal endpoint, 15%", "log_gaussian_unimodal", 1.0, 0.15),
    ("Delayed endpoint, 15%", "delayed_two_log_gaussian", 1.0, 0.15),
)
CONTRAST_LABELS = {
    "P1": "Selected - flexible",
    "P2": "Flexible - rigid",
    "P3": "Flexible - rigid",
    "P4": "Rigid - plug-in",
    "P5": "Flexible - rigid",
    "P6": "Selected - rigid",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _loss(record: dict[str, object], truth: dict[str, float], outcome: str) -> float:
    if outcome == "challenge_mse":
        return float(record["challenge"]["rmse"] ** 2)
    errors = {
        name: float(np.log(record["estimate"][name] / truth[name]) ** 2)
        for name in ("SG", "p2", "p3", "G0", "SI")
    }
    if outcome == "component_composite":
        return float(np.mean([errors[name] for name in ("SG", "p2", "p3")]))
    return errors[outcome]


def _cell_records(
    records: list[dict[str, object]],
    family: str,
    severity: float,
    noise: float,
    policy: str,
) -> list[dict[str, object]]:
    selected = [
        record
        for record in records
        if record["family"] == family
        and float(record["severity"]) == severity
        and float(record["insulin_error_scale"]) == noise
        and record["estimator"] == policy
    ]
    return sorted(selected, key=lambda record: int(record["seed"]))


def _bootstrap_mean_interval(
    values: np.ndarray, key: str, replicates: int = 10_000
) -> tuple[float, float]:
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(replicates, values.size))
    means = np.mean(values[indices], axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _wilson(successes: int, total: int) -> tuple[float, float]:
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z**2 / total
    center = (proportion + z**2 / (2.0 * total)) / denominator
    half_width = (
        z
        * np.sqrt(proportion * (1.0 - proportion) / total + z**2 / (4.0 * total**2))
        / denominator
    )
    return float(center - half_width), float(center + half_width)


def _format_estimate(mean: float, low: float, high: float) -> str:
    return f"{mean:.4g} [{low:.4g}, {high:.4g}]"


def _write_table_1(
    output: Path,
    records: list[dict[str, object]],
    truth: dict[str, float],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for cell_label, family, severity, noise in CELLS:
        for outcome, outcome_label in OUTCOMES:
            row: dict[str, object] = {
                "cell": cell_label,
                "family": family,
                "severity": severity,
                "insulin_error_scale": noise,
                "outcome": outcome,
                "outcome_label": outcome_label,
            }
            for policy in POLICIES:
                selected = _cell_records(records, family, severity, noise, policy)
                if len(selected) != 96:
                    raise ValueError(f"expected 96 records for {cell_label}, {policy}")
                values = np.asarray(
                    [_loss(record, truth, outcome) for record in selected], dtype=float
                )
                low, high = _bootstrap_mean_interval(
                    values, f"{family}|{severity}|{noise}|{policy}|{outcome}"
                )
                row[f"{policy}_mean"] = float(np.mean(values))
                row[f"{policy}_low"] = low
                row[f"{policy}_high"] = high
            rows.append(row)

    csv_fields = list(rows[0])
    with (output / "table_1_precision_risks.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Table 1. Precision-study risk by cell, task, and estimator policy",
        "",
        "Values are mean loss [pointwise 95% percentile-bootstrap interval] over 96 paired seeds.",
        "The two rigid-truth rows collapse duplicated family labels that were record-identical.",
        "",
        "| Cell | Loss | Plug-in | Rigid joint | Flexible joint | Pretest selected |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        values = []
        for policy in POLICIES:
            values.append(
                _format_estimate(
                    float(row[f"{policy}_mean"]),
                    float(row[f"{policy}_low"]),
                    float(row[f"{policy}_high"]),
                )
            )
        lines.append(f"| {row['cell']} | {row['outcome_label']} | " + " | ".join(values) + " |")
    (output / "table_1_precision_risks.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return rows


def _write_table_2(output: Path, primary: dict[str, object]) -> None:
    rows: list[dict[str, object]] = []
    for claim_id, claim in primary["primary"].items():
        specification = claim["specification"]
        supported = bool(claim["directionally_supported"])
        if supported:
            status = "Supported"
        elif claim["correct_frozen_direction"]:
            status = "Expected sign; not supported"
        else:
            status = "Opposite sign; not supported"
        rows.append(
            {
                "id": claim_id,
                "comparison": CONTRAST_LABELS[claim_id],
                "family": specification["family"],
                "severity": specification["severity"],
                "insulin_error_scale": specification["insulin_error_scale"],
                "outcome": specification["outcome"],
                "n": claim["replicates"],
                "mean_difference": claim["mean_difference"],
                "paired_standard_deviation": claim["paired_standard_deviation"],
                "bootstrap_low": claim["percentile_interval"][0],
                "bootstrap_high": claim["percentile_interval"][1],
                "raw_two_sided_p": claim["paired_t_two_sided_p_value"],
                "holm_p": claim["holm_adjusted_p_value"],
                "expected_direction": specification["expected_direction"],
                "status": status,
            }
        )
    with (output / "table_2_primary_contrasts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Table 2. Prespecified precision-study contrasts",
        "",
        "Differences are first policy minus second. P values are from two-sided paired t tests;",
        "directional support additionally required the prespecified sign and Holm p < 0.05.",
        "",
        "| ID | Comparison | Cell; loss | Mean (SD) | 95% bootstrap interval | Raw p | Holm p | Decision |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        family = "Unimodal" if row["family"] == "log_gaussian_unimodal" else "Delayed"
        cell = f"{family}, {float(row['insulin_error_scale']):.0%}, s={row['severity']}; {row['outcome']}"
        lines.append(
            f"| {row['id']} | {row['comparison']} | {cell} | "
            f"{float(row['mean_difference']):.5g} ({float(row['paired_standard_deviation']):.5g}) | "
            f"[{float(row['bootstrap_low']):.5g}, {float(row['bootstrap_high']):.5g}] | "
            f"{float(row['raw_two_sided_p']):.3g} | {float(row['holm_p']):.3g} | {row['status']} |"
        )
    (output / "table_2_primary_contrasts.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _write_table_s1(
    output: Path,
    records: list[dict[str, object]],
    truth: dict[str, float],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for cell_label, family, severity, noise in CELLS:
        for outcome, outcome_label in OUTCOMES:
            row: dict[str, object] = {
                "cell": cell_label,
                "family": family,
                "severity": severity,
                "insulin_error_scale": noise,
                "outcome": outcome,
                "outcome_label": outcome_label,
            }
            for policy in POLICIES:
                selected = _cell_records(records, family, severity, noise, policy)
                values = np.asarray(
                    [_loss(record, truth, outcome) for record in selected], dtype=float
                )
                row[f"{policy}_median"] = float(np.median(values))
            rows.append(row)

    with (output / "table_s1_median_risks.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Table S1. Median precision-study risk by cell, task, and estimator policy",
        "",
        "Medians are descriptive robustness summaries over the same 96 paired seeds. The declared",
        "decision-theoretic estimand and all primary tests remain based on mean risk.",
        "",
        "| Cell | Loss | Plug-in | Rigid joint | Flexible joint | Pretest selected |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        medians = [f"{float(row[f'{policy}_median']):.5g}" for policy in POLICIES]
        lines.append(f"| {row['cell']} | {row['outcome_label']} | " + " | ".join(medians) + " |")
    (output / "table_s1_median_risks.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return rows


def _secondary_audit(
    precision_path: Path,
    primary_path: Path,
    records: list[dict[str, object]],
    truth: dict[str, float],
    primary: dict[str, object],
    mean_rows: list[dict[str, object]],
    median_rows: list[dict[str, object]],
) -> dict[str, object]:
    selected = _cell_records(
        records, "log_gaussian_unimodal", 0.6, 0.05, "selected_joint"
    )
    flexible = _cell_records(
        records, "log_gaussian_unimodal", 0.6, 0.05, "flexible_joint"
    )
    differences = np.asarray(
        [
            _loss(first, truth, "component_composite")
            - _loss(second, truth, "component_composite")
            for first, second in zip(selected, flexible, strict=True)
        ]
    )
    seeds = np.asarray([int(record["seed"]) for record in selected])
    maximum_index = int(np.argmax(differences))
    positives = int(np.count_nonzero(differences > 0.0))
    negatives = int(np.count_nonzero(differences < 0.0))
    nonzero = positives + negatives

    selection: dict[str, object] = {}
    for label, family in (
        ("unimodal_high_noise_endpoint", "log_gaussian_unimodal"),
        ("delayed_high_noise_endpoint", "delayed_two_log_gaussian"),
    ):
        cell = _cell_records(records, family, 1.0, 0.15, "selected_joint")
        count = sum(record["selected_kind"] == "flexible_joint" for record in cell)
        selection[label] = {
            "flexible_count": count,
            "replicates": len(cell),
            "fraction": count / len(cell),
            "wilson_95": _wilson(count, len(cell)),
        }

    sign_counts: dict[str, object] = {}
    for claim_id, claim in primary["primary"].items():
        specification = claim["specification"]
        first = _cell_records(
            records,
            specification["family"],
            float(specification["severity"]),
            float(specification["insulin_error_scale"]),
            specification["first_policy"],
        )
        second = _cell_records(
            records,
            specification["family"],
            float(specification["severity"]),
            float(specification["insulin_error_scale"]),
            specification["second_policy"],
        )
        claim_differences = np.asarray(
            [
                _loss(first_record, truth, specification["outcome"])
                - _loss(second_record, truth, specification["outcome"])
                for first_record, second_record in zip(first, second, strict=True)
            ]
        )
        sign_counts[claim_id] = {
            "median_difference": float(np.median(claim_differences)),
            "negative": int(np.count_nonzero(claim_differences < 0.0)),
            "positive": int(np.count_nonzero(claim_differences > 0.0)),
            "zero": int(np.count_nonzero(claim_differences == 0.0)),
            "nonzero_mean_difference": float(
                np.mean(claim_differences[claim_differences != 0.0])
            ),
        }

    disagreements = []
    for mean_row, median_row in zip(mean_rows, median_rows, strict=True):
        mean_best = min(POLICIES, key=lambda policy: mean_row[f"{policy}_mean"])
        median_best = min(POLICIES, key=lambda policy: median_row[f"{policy}_median"])
        if mean_best != median_best:
            disagreements.append(
                {
                    "cell": mean_row["cell"],
                    "outcome": mean_row["outcome"],
                    "mean_best": mean_best,
                    "median_best": median_best,
                }
            )

    null_rigid = _cell_records(
        records, "log_gaussian_unimodal", 0.0, 0.05, "rigid_joint"
    )
    null_rigid_values = np.asarray(
        [_loss(record, truth, "component_composite") for record in null_rigid]
    )
    null_maximum_index = int(np.argmax(null_rigid_values))

    return {
        "study_id": "P1-S1-MANUSCRIPT-SECONDARY-AUDIT",
        "scientific_status": "post-result descriptive audit; not a frozen primary analysis",
        "precision_result_sha256": _sha256(precision_path),
        "primary_result_sha256": _sha256(primary_path),
        "p1_influence": {
            "mean": float(np.mean(differences)),
            "median": float(np.median(differences)),
            "positive": positives,
            "negative": negatives,
            "zero": int(differences.size - nonzero),
            "largest_difference": float(differences[maximum_index]),
            "largest_difference_seed": int(seeds[maximum_index]),
            "largest_share_of_signed_sum": float(
                differences[maximum_index] / np.sum(differences)
            ),
            "leave_largest_out_mean": float(np.delete(differences, maximum_index).mean()),
            "post_hoc_two_sided_exact_sign_p": float(
                binomtest(positives, nonzero, 0.5, alternative="two-sided").pvalue
            ),
        },
        "precision_selection": selection,
        "primary_sign_counts": sign_counts,
        "mean_median_best_policy_disagreement": {
            "changed": len(disagreements),
            "total_cell_outcome_combinations": len(mean_rows),
            "details": disagreements,
        },
        "rigid_truth_5_percent_component_influence": {
            "mean": float(np.mean(null_rigid_values)),
            "median": float(np.median(null_rigid_values)),
            "maximum": float(null_rigid_values[null_maximum_index]),
            "maximum_seed": int(null_rigid[null_maximum_index]["seed"]),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", type=Path, default=DEFAULT_PRECISION)
    parser.add_argument("--primary", type=Path, default=DEFAULT_PRIMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args()

    precision = json.loads(args.precision.read_text(encoding="utf-8"))
    primary = json.loads(args.primary.read_text(encoding="utf-8"))
    if primary["precision_result_sha256"] != _sha256(args.precision):
        raise ValueError("primary analysis does not match the selected precision result")
    if len(precision["records"]) != 3_456 or not precision["passed_numerical_gates"]:
        raise ValueError("precision result coverage or numerical gate failed")

    args.output.mkdir(parents=True, exist_ok=True)
    mean_rows = _write_table_1(args.output, precision["records"], precision["truth"])
    _write_table_2(args.output, primary)
    median_rows = _write_table_s1(
        args.output, precision["records"], precision["truth"]
    )
    audit = _secondary_audit(
        args.precision,
        args.primary,
        precision["records"],
        precision["truth"],
        primary,
        mean_rows,
        median_rows,
    )
    args.audit.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote six table files to {args.output.resolve()} and {args.audit.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
