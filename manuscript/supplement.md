# Supplementary methods and reproducibility for P1-S1

**Author:** Alex Liu  
**Status:** Preprint supplement, version 0.1.0, 25 August 2026  
**License:** CC BY 4.0

This supplement provides numerical specifications, analysis separation, complete tables, and
reproduction information supporting the scientific argument in the main manuscript. It does not
introduce additional confirmatory claims.

## S1. Analysis design and separation

The input-only diagnostic was calibrated under its rigid reference family using 2,000 seeds per
cell, then evaluated across graded mismatch and two distinct endpoint families using 400 seeds per
family/severity/noise cell. Downstream policy risk was evaluated separately with 96 paired seeds
(17000--17095). Six contrasts, their expected directions, and Holm multiplicity control were set
before those 96 seeds were analyzed. A separate 12-seed dataset from the same endpoint families
provided variance and sample-size planning values; it supplies no confirmatory evidence.

Every stage treated the generating log-error scales as known rather than estimating them from the
observations. The glucose scale normalized physiological residuals; the insulin scale normalized
the input diagnostic, flexible-input smoothing selection, and both joint estimators. Calibration
under estimated or misspecified measurement-error scales was not evaluated.

The fit configuration hash was
`9170F33720D5EF6795E4C9C174F2FA1082DCC9828BFEA49288C92DDB4156FD15`; the primary-analysis
configuration hash was
`B0EB8A18C1DE5AB7479069FF960C468D67C466F8ACBD8F4577527B5B09AE787E`.

## S2. Precision cells and pairing

Five scientific cells were retained: unimodal severity 0.6 at 5% insulin error; unimodal and delayed
endpoints at 5%; and unimodal and delayed endpoints at 15%. Exact rigid truth was also evaluated at
both noise levels. Exact-null records carried both family labels as an implementation check but were
identical after removing the labels and are one scientific control, not replicated evidence.

Within each seed, the same glucose and insulin standard-normal draws were reused across cells. Each
policy therefore saw the same realization, and every contrast was paired by seed. The selected
policy copied either the rigid or flexible record without refitting.

## S3. Computation and validity checks

The 96 seeds were split deterministically across 12 shards. Strict combination required every shard
index, exact seed coverage, matching source/configuration hashes, identical representation checks,
and one record for every seed, labeled cell, and policy. The combined artifact contains 3,456
records and 59,756.6 summed compute-seconds.

All exact input-representation checks, grouped fit-success thresholds, multistart checks, finite-loss
checks, selected-policy copy checks, record-coverage checks, and duplicated-null identity checks
passed. An independent full-record program reconstructed the cell summaries, and a second program
reconstructed the six primary contrasts, bootstrap intervals, t tests, Holm adjustment, sign-flip
sensitivities, and decisions.

## S4. Complete tables and sensitivity analysis

Machine-generated versions of the manuscript tables are available as both Markdown and CSV:

- [Table 1: cell/task/policy risks](tables/table_1_precision_risks.md)
- [Table 2: prespecified contrasts](tables/table_2_primary_contrasts.md)
- [Table S1: median cell/task/policy risks](tables/table_s1_median_risks.md)

The P1 influence and exact-sign calculations were not prespecified. They are explicitly descriptive
and do not replace the declared mean-risk test. The corresponding machine-readable artifact is
[`../results/p1_s1_manuscript_secondary_audit.json`](../results/p1_s1_manuscript_secondary_audit.json).

## S5. Reproduction

The file inventory, hashes, and producing command templates are in
[`../results/release_manifest.json`](../results/release_manifest.json). Routine execution
shards are excluded because the strict combined result and its independent reconstructions are
retained; commands for regenerating all 12 shards are included.
