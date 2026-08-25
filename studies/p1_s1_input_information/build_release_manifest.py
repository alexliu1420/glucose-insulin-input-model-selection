"""Build the public release inventory and SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_ROOT.parents[1]
OUTPUT = REPOSITORY_ROOT / "results" / "release_manifest.json"

ROOT_FILES = (
    REPOSITORY_ROOT / ".gitattributes",
    REPOSITORY_ROOT / ".gitignore",
    REPOSITORY_ROOT / ".zenodo.json",
    REPOSITORY_ROOT / "CHANGELOG.md",
    REPOSITORY_ROOT / "CITATION.cff",
    REPOSITORY_ROOT / "LICENSE",
    REPOSITORY_ROOT / "README.md",
    REPOSITORY_ROOT / "pyproject.toml",
    REPOSITORY_ROOT / "requirements-lock.txt",
)

INCLUDED_DIRECTORIES = (
    REPOSITORY_ROOT / ".github" / "workflows",
    REPOSITORY_ROOT / "LICENSES",
    REPOSITORY_ROOT / "manuscript",
    REPOSITORY_ROOT / "src" / "glucose_id",
    REPOSITORY_ROOT / "studies" / "p1_s1_input_information",
    REPOSITORY_ROOT / "tests",
)

RESULT_FILES = (
    "p1_s1_selector_calibration.json",
    "p1_s1_selector_claim_audit.json",
    "p1_s1_heldout_shape_probe.json",
    "p1_s1_heldout_shape_claim_audit.json",
    "p1_s1_heldout_policy_risk_pilot.json",
    "p1_s1_heldout_policy_risk_claim_audit.json",
    "p1_s1_heldout_precision_design.json",
    "p1_s1_heldout_precision.json",
    "p1_s1_heldout_precision_claim_audit.json",
    "p1_s1_heldout_precision_primary.json",
    "p1_s1_heldout_precision_primary_audit.json",
    "p1_s1_manuscript_secondary_audit.json",
)

EXCLUDED_SUFFIXES = {
    ".aux",
    ".bbl",
    ".bcf",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".log",
    ".out",
    ".pyc",
    ".run.xml",
    ".synctex.gz",
    ".toc",
}


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPOSITORY_ROOT.resolve()).as_posix()


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _included_files() -> list[Path]:
    files = list(ROOT_FILES)
    for directory in INCLUDED_DIRECTORIES:
        files.extend(
            path
            for path in directory.rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and not any(path.name.endswith(suffix) for suffix in EXCLUDED_SUFFIXES)
        )
    files.extend(REPOSITORY_ROOT / "results" / name for name in RESULT_FILES)
    unique = {path.resolve(): path for path in files if path.resolve() != OUTPUT.resolve()}
    return sorted(unique.values(), key=_relative)


def main() -> int:
    files = _included_files()
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"release files missing: {missing}")
    manifest = {
        "generated_at": "2026-08-25",
        "study_id": "P1-S1",
        "version": "0.1.0",
        "status": "public_release_candidate",
        "scientific_claim": (
            "A calibrated upstream insulin-input adequacy diagnostic is informative but "
            "insufficient as a task-agnostic estimator-selection policy."
        ),
        "licenses": {
            "code_and_configurations": "MIT",
            "manuscript_documentation_figures_tables_and_results": "CC-BY-4.0",
        },
        "data": "synthetic only; no clinical, personal, restricted, or identity-bearing data",
        "reproduction_commands": {
            "calibrate_input_selector": (
                "python studies/p1_s1_input_information/selector_calibration.py"
            ),
            "audit_input_selector": (
                "python studies/p1_s1_input_information/selector_claim_audit.py"
            ),
            "map_heldout_input_shapes": (
                "python studies/p1_s1_input_information/heldout_shape_probe.py"
            ),
            "audit_heldout_input_shapes": (
                "python studies/p1_s1_input_information/heldout_shape_claim_audit.py"
            ),
            "run_planning_pilot": (
                "python studies/p1_s1_input_information/heldout_policy_risk_pilot.py"
            ),
            "audit_planning_pilot": (
                "python studies/p1_s1_input_information/heldout_policy_risk_claim_audit.py"
            ),
            "generate_precision_design": (
                "python studies/p1_s1_input_information/heldout_precision_design.py"
            ),
            "generate_precision_shard_template": (
                "python studies/p1_s1_input_information/heldout_policy_risk_pilot.py "
                "--config studies/p1_s1_input_information/config/heldout_precision.toml "
                "--shard-count 12 --shard-index <0-11> --output "
                "results/p1_s1_heldout_precision_shard_<index>.json"
            ),
            "combine_precision_shards": (
                "python studies/p1_s1_input_information/"
                "combine_heldout_policy_risk_shards.py "
                + " ".join(
                    f"results/p1_s1_heldout_precision_shard_{index}.json"
                    for index in range(12)
                )
                + " --config studies/p1_s1_input_information/config/"
                "heldout_precision.toml --output results/p1_s1_heldout_precision.json"
            ),
            "audit_precision_records": (
                "python studies/p1_s1_input_information/"
                "heldout_policy_risk_claim_audit.py --config studies/"
                "p1_s1_input_information/config/heldout_precision.toml --result "
                "results/p1_s1_heldout_precision.json --output "
                "results/p1_s1_heldout_precision_claim_audit.json"
            ),
            "analyze_frozen_primary_claims": (
                "python studies/p1_s1_input_information/heldout_precision_analysis.py"
            ),
            "audit_frozen_primary_claims": (
                "python studies/p1_s1_input_information/"
                "heldout_precision_primary_audit.py"
            ),
            "generate_tables_and_secondary_audit": (
                "python studies/p1_s1_input_information/generate_manuscript_tables.py"
            ),
            "generate_figures": (
                "python studies/p1_s1_input_information/generate_manuscript_figures.py"
            ),
            "run_tests": "python -m pytest",
            "build_release_manifest": (
                "python studies/p1_s1_input_information/build_release_manifest.py"
            ),
        },
        "files": {
            _relative(path): {"bytes": path.stat().st_size, "sha256": _hash(path)}
            for path in files
        },
    }
    OUTPUT.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {_relative(OUTPUT)} with {len(files)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
