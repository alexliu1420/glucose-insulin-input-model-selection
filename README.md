# Glucose–insulin input-model selection

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22103146.svg)](https://doi.org/10.5281/zenodo.22103146)

Reproducible code, synthetic results, and manuscript examining whether a calibrated insulin-input
adequacy diagnostic can safely choose an estimator in the Bergman glucose minimal model.

The central result is a boundary, not a new universal estimator: the input-only diagnostic is
calibrated under its stated oracle-noise model and is scientifically informative, but its decision
does not provide a task-agnostic estimator policy. Diagnostic sensitivity changes with input shape
and noise, while downstream risk also changes with the target—component recovery, derived insulin
sensitivity, or held-out intervention response.

All data are synthetic. This repository contains no clinical, personal, restricted, or
identity-bearing data.

## Main findings

- Under exact rigid truth, the rule selected flexibility in 22/2,000 simulations at 5% insulin
  error and 21/2,000 at 15% error.
- In the 400-seed shape map at 15% error, endpoint switching was 315/400 for the delayed two-pulse
  family but 22/400 for the unimodal family.
- In an independent 96-seed risk study, four of six prespecified directional contrasts were
  supported after Holm correction.
- At the high-noise unimodal endpoint, the diagnostic selected flexibility in only 2/96
  realizations even though rigid component risk exceeded plug-in risk.
- At the high-noise delayed endpoint, switching improved challenge loss relative to always-rigid
  estimation, but retained avoidable risk relative to always-flexible estimation.
- Mean and median best-policy labels differed in 10/21 cell-by-task combinations. Individual policy
  rankings are therefore distribution-sensitive and are not interpreted as universal.

These are conditional synthetic-methods findings. The study does not establish clinical validity,
population transport, or calibration when assay-error scales must be estimated or are
misspecified.

## Manuscript

- [Manuscript PDF](manuscript/manuscript.pdf)
- [Manuscript source](manuscript/manuscript.tex)
- [Readable Markdown copy](manuscript/manuscript.md)
- [Supplement PDF](manuscript/supplement.pdf)
- [Supplementary methods](manuscript/supplement.tex)
- [Figures](manuscript/figures/)
- [Machine-readable tables](manuscript/tables/)

The checked-in LaTeX files are the authoritative, directly maintained submission sources, and
built PDFs are included. They originated from Pandoc conversion, but now contain
release-specific table and layout edits; do not overwrite them by reconverting the Markdown. The
Markdown files are synchronized reading copies, not inputs to the PDF build. The manuscript and
repository citation metadata identify Alex Liu as the human author.

To build the included preprint PDFs with XeLaTeX:

```bash
cd manuscript
xelatex -interaction=nonstopmode -halt-on-error manuscript.tex
xelatex -interaction=nonstopmode -halt-on-error manuscript.tex
xelatex -interaction=nonstopmode -halt-on-error supplement.tex
xelatex -interaction=nonstopmode -halt-on-error supplement.tex
```

## Quick reproduction from deposited results

The following regenerates every manuscript table and figure without rerunning the simulation study:

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python studies/p1_s1_input_information/generate_manuscript_tables.py
python studies/p1_s1_input_information/generate_manuscript_figures.py
python -m pytest
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`; on POSIX shells,
use `source .venv/bin/activate`.

The table and figure commands read the deposited JSON under `results/`. They do not refit models.
The complete 96-seed fit used 59,756.6 summed compute-seconds; regenerating that evidence from
scratch is intentionally separate from the fast verification path.

## Evidence map

| Manuscript role | Deposited result | Independent check |
|---|---|---|
| 2,000-seed selector calibration | `p1_s1_selector_calibration.json` | `p1_s1_selector_claim_audit.json` |
| 400-seed held-out shape map | `p1_s1_heldout_shape_probe.json` | `p1_s1_heldout_shape_claim_audit.json` |
| 12-seed planning study | `p1_s1_heldout_policy_risk_pilot.json` | `p1_s1_heldout_policy_risk_claim_audit.json` |
| 96-seed risk study | `p1_s1_heldout_precision.json` | `p1_s1_heldout_precision_claim_audit.json` |
| Six primary contrasts | `p1_s1_heldout_precision_primary.json` | `p1_s1_heldout_precision_primary_audit.json` |
| Median and influence descriptions | `p1_s1_manuscript_secondary_audit.json` | Deterministically regenerated with the tables |

The cryptographic inventory in `results/release_manifest.json` records every released file, byte
count, and SHA-256 digest.

## Repository layout

```text
manuscript/                     LaTeX and Markdown manuscript sources, figures, and tables
results/                        selected manuscript evidence and independent reconstructions
src/glucose_id/                 glucose model, input models, estimators, and diagnostics
studies/p1_s1_input_information/
  config/                       frozen machine-readable study configurations
  *.py                          simulation, analysis, audit, table, and figure programs
tests/                          unit and integration tests
```

Only artifacts needed to reproduce or independently verify the manuscript are included.
Intermediate execution shards and generated caches are excluded.

## Full analysis entry points

Run commands from the repository root. Long simulations can be divided into shards using the
scripts' `--shard-count` and `--shard-index` options.

```bash
# Selector calibration and independent reconstruction
python studies/p1_s1_input_information/selector_calibration.py
python studies/p1_s1_input_information/selector_claim_audit.py

# Held-out diagnostic shape map
python studies/p1_s1_input_information/heldout_shape_probe.py
python studies/p1_s1_input_information/heldout_shape_claim_audit.py

# Primary inference from the deposited 96-seed result
python studies/p1_s1_input_information/heldout_precision_analysis.py
python studies/p1_s1_input_information/heldout_precision_primary_audit.py
```

The release manifest contains the exact precision-shard and combination command templates.

## Reproducibility and scope

- Qualified Python environment: 3.13.
- Dependencies are pinned in `requirements-lock.txt`.
- Random seeds, observation schedules, bounds, diagnostic threshold, primary contrasts, and
  resampling seeds are stored in the configurations and results.
- The selected estimator is an exact copy of the rigid or flexible fit prescribed by the input-only
  rule; there is no hidden post-selection refit.
- The true generating log-error scales are supplied to the analysis. Results do not establish
  calibration under estimated, heteroscedastic, correlated, censored, or misspecified assay error.

## Licensing

Software source, tests, and machine-readable configurations are licensed under the MIT License.
The manuscript, supplementary text, figures, tables, documentation, and deposited result data are
licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). See [LICENSE](LICENSE).

## Citation and archival release

Machine-readable citation metadata are provided in [`CITATION.cff`](CITATION.cff), and Zenodo
deposit metadata are provided in [`.zenodo.json`](.zenodo.json). Version 0.1.0 is archived at the
version-specific DOI [10.5281/zenodo.22103147](https://doi.org/10.5281/zenodo.22103147). Cite that
record when exact computational provenance matters. The concept DOI
[10.5281/zenodo.22103146](https://doi.org/10.5281/zenodo.22103146) represents the repository across
all Zenodo versions.

Suggested citation:

> Liu, A. (2026). *A calibrated input-model diagnostic is not a task-agnostic estimator policy in
> a nonlinear glucose-insulin inverse problem* (Version 0.1.0) [Computer software]. Zenodo.
> https://doi.org/10.5281/zenodo.22103147

## AI-assisted tools

OpenAI Codex and Anthropic Claude assisted, under human direction, with literature discovery,
software and analysis development, figures and tables, manuscript drafting and editing, and
reproducibility audits. Outputs were treated as provisional and checked against source literature,
executable code, stored results, or independent recomputation as applicable. The human author made
the final scientific and editorial decisions and assumes responsibility for the released work. AI
systems are not authors.
