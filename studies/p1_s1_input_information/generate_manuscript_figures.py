"""Generate deterministic manuscript figures from frozen P1-S1 result artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from generate_manuscript_tables import (
    CELLS,
    _bootstrap_mean_interval,
    _cell_records,
    _loss,
)

STUDY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STUDY_ROOT.parents[1]
DEFAULT_SHAPE = PROJECT_ROOT / "results" / "p1_s1_heldout_shape_probe.json"
DEFAULT_PRECISION = PROJECT_ROOT / "results" / "p1_s1_heldout_precision.json"
DEFAULT_PRIMARY = PROJECT_ROOT / "results" / "p1_s1_heldout_precision_primary.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "manuscript" / "figures"

POLICIES = ("plugin_linear", "rigid_joint", "flexible_joint", "selected_joint")
POLICY_LABELS = {
    "plugin_linear": "Plug-in",
    "rigid_joint": "Rigid joint",
    "flexible_joint": "Flexible joint",
    "selected_joint": "Pretest selected",
}
POLICY_COLORS = {
    "plugin_linear": "#7A7A7A",
    "rigid_joint": "#D55E00",
    "flexible_joint": "#0072B2",
    "selected_joint": "#009E73",
}


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "p1-s1-2026-08-23",
        }
    )


def _save(figure: plt.Figure, output: Path, stem: str) -> None:
    figure.savefig(
        output / f"{stem}.svg",
        bbox_inches="tight",
        metadata={"Date": None, "Creator": "P1-S1 reproducible figure script"},
    )
    figure.savefig(
        output / f"{stem}.png",
        dpi=300,
        bbox_inches="tight",
        metadata={"Software": "P1-S1 reproducible figure script"},
    )
    plt.close(figure)


def _diagnostic_boundary(shape: dict[str, object], output: Path) -> None:
    groups = shape["summary"]["groups"]
    families = {
        "log_gaussian_unimodal": ("Unimodal", "#D55E00", "o"),
        "delayed_two_log_gaussian": ("Delayed two-pulse", "#0072B2", "s"),
    }
    precision_severities = {
        (0.05, "log_gaussian_unimodal"): (0.0, 0.6, 1.0),
        (0.05, "delayed_two_log_gaussian"): (0.0, 1.0),
        (0.15, "log_gaussian_unimodal"): (0.0, 1.0),
        (0.15, "delayed_two_log_gaussian"): (0.0, 1.0),
    }
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for axis, noise in zip(axes, (0.05, 0.15), strict=True):
        for family, (label, color, marker) in families.items():
            values = []
            for name, summary in groups.items():
                prefix = f"{family}|severity="
                suffix = f"|noise={noise:.3f}"
                if name.startswith(prefix) and name.endswith(suffix):
                    severity = float(name.removeprefix(prefix).removesuffix(suffix))
                    values.append(
                        (
                            severity,
                            float(summary["flexible_fraction"]),
                            *map(float, summary["flexible_fraction_wilson"]),
                        )
                    )
            values.sort()
            array = np.asarray(values)
            axis.plot(
                array[:, 0],
                array[:, 1],
                color=color,
                marker=marker,
                linewidth=1.8,
                markersize=4,
                label=label,
            )
            axis.fill_between(
                array[:, 0], array[:, 2], array[:, 3], color=color, alpha=0.14
            )
            precision_mask = np.asarray(
                [
                    any(
                        np.isclose(severity, target)
                        for target in precision_severities[(noise, family)]
                    )
                    for severity in array[:, 0]
                ]
            )
            axis.scatter(
                array[precision_mask, 0],
                array[precision_mask, 1],
                s=45,
                facecolors="none",
                edgecolors="#111111",
                linewidths=1.0,
                zorder=4,
                label=(
                    "Risk-study cell"
                    if noise == 0.05 and family == "log_gaussian_unimodal"
                    else "_nolegend_"
                ),
            )
        axis.axhline(0.5, color="#555555", linestyle="--", linewidth=0.8)
        axis.set(
            title=f"Insulin measurement error: {noise:.0%}",
            xlabel="Mismatch severity",
            xlim=(-0.02, 1.02),
            ylim=(-0.03, 1.03),
        )
        axis.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    axes[0].set_ylabel("Probability of selecting flexibility")
    axes[0].legend(frameon=False, loc="upper left")
    figure.suptitle("Input-only diagnostic transition depends on shape and noise", y=1.01)
    figure.tight_layout()
    _save(figure, output, "figure_1_diagnostic_boundary")


def _precision_risk(precision: dict[str, object], output: Path) -> None:
    cell_labels = (
        "R0\n5%",
        "U0.6\n5%",
        "U1\n5%",
        "D1\n5%",
        "R0\n15%",
        "U1\n15%",
        "D1\n15%",
    )
    outcomes = (
        ("component_composite", "Component composite risk"),
        ("SI", r"Derived $S_I$ risk"),
        ("challenge_mse", "Held-out challenge MSE"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(11.3, 4.0))
    x_positions = np.arange(len(CELLS))
    width = 0.14
    for axis, (outcome, title) in zip(axes, outcomes, strict=True):
        for index, policy in enumerate(POLICIES):
            risks = []
            intervals = []
            for _, family, severity, noise in CELLS:
                selected = _cell_records(
                    precision["records"], family, severity, noise, policy
                )
                values = np.asarray(
                    [_loss(record, precision["truth"], outcome) for record in selected]
                )
                risks.append(float(np.mean(values)))
                intervals.append(
                    _bootstrap_mean_interval(
                        values, f"{family}|{severity}|{noise}|{policy}|{outcome}"
                    )
                )
            risk_array = np.asarray(risks)
            interval_array = np.asarray(intervals)
            axis.errorbar(
                x_positions + (index - 1.5) * width,
                risk_array,
                yerr=np.vstack(
                    (risk_array - interval_array[:, 0], interval_array[:, 1] - risk_array)
                ),
                fmt="o",
                color=POLICY_COLORS[policy],
                ecolor=POLICY_COLORS[policy],
                capsize=2,
                markersize=4,
                linewidth=1,
                label=POLICY_LABELS[policy],
            )
        axis.set_yscale("log")
        axis.set_title(title)
        axis.set_xticks(x_positions, cell_labels)
        axis.grid(axis="y", which="both", color="#E2E2E2", linewidth=0.6)
    axes[0].set_ylabel("Mean loss (log scale)")
    handles, labels = axes[-1].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
    )
    figure.suptitle(
        "Estimator risk changes with input family, noise, and task",
        y=0.99,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.79))
    _save(figure, output, "figure_2_precision_task_risk")


def _primary_forest(primary: dict[str, object], output: Path) -> None:
    records = primary["primary"]
    names = list(records)
    labels = {
        "P1": "P1  Selected - flexible\nU, 5%, s=0.6; component",
        "P2": "P2  Flexible - rigid\nU, 5%, s=1.0; component",
        "P3": "P3  Flexible - rigid\nD, 5%, s=1.0; challenge",
        "P4": "P4  Rigid - plug-in\nU, 15%, s=1.0; component",
        "P5": "P5  Flexible - rigid\nU, 15%, s=1.0; challenge",
        "P6": "P6  Selected - rigid\nD, 15%, s=1.0; challenge",
    }
    effects = []
    intervals = []
    colors = []
    annotations = []
    for name in names:
        values = records[name]
        direction = values["specification"]["expected_direction"]
        orientation = 1.0 if direction == "greater_than_zero" else -1.0
        scale = values["paired_standard_deviation"]
        effects.append(orientation * values["mean_difference"] / scale)
        interval = np.asarray(values["percentile_interval"], dtype=float)
        oriented = np.sort(orientation * interval / scale)
        intervals.append(oriented)
        if values["directionally_supported"]:
            colors.append("#009E73")
        elif values["correct_frozen_direction"]:
            colors.append("#E69F00")
        else:
            colors.append("#CC3311")
        annotations.append(f"Holm p = {values['holm_adjusted_p_value']:.3g}")

    y_positions = np.arange(len(names))[::-1]
    figure, axis = plt.subplots(figsize=(9.2, 4.2))
    for y, effect, interval, color, annotation in zip(
        y_positions, effects, intervals, colors, annotations, strict=True
    ):
        axis.errorbar(
            effect,
            y,
            xerr=np.asarray([[effect - interval[0]], [interval[1] - effect]]),
            fmt="o",
            color=color,
            ecolor=color,
            capsize=3,
            markersize=5,
        )
        axis.text(max(interval[1] + 0.04, 0.35), y, annotation, va="center", fontsize=8)
    axis.axvline(0, color="#333333", linewidth=0.9)
    axis.set_yticks(y_positions, [labels[name] for name in names])
    axis.set_xlabel("Direction-aligned paired mean difference / paired SD")
    axis.set_title("Prespecified precision contrasts: support and directional disagreement")
    axis.grid(axis="x", color="#E2E2E2", linewidth=0.6)
    figure.tight_layout()
    _save(figure, output, "figure_3_primary_contrasts")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", type=Path, default=DEFAULT_SHAPE)
    parser.add_argument("--precision", type=Path, default=DEFAULT_PRECISION)
    parser.add_argument("--primary", type=Path, default=DEFAULT_PRIMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    _style()
    args.output.mkdir(parents=True, exist_ok=True)
    shape = json.loads(args.shape.read_text(encoding="utf-8"))
    precision = json.loads(args.precision.read_text(encoding="utf-8"))
    primary = json.loads(args.primary.read_text(encoding="utf-8"))
    _diagnostic_boundary(shape, args.output)
    _precision_risk(precision, args.output)
    _primary_forest(primary, args.output)
    print(f"wrote six figure files to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
