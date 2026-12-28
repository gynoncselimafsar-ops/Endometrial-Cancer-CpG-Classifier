# Revision analyses and reproducibility instructions

The extended TCGA comparison and CPTAC re-scoring audit are both complete. The historical frozen classifier remains unchanged. All uploaded results are aggregate; no patient-level inputs or predictions are distributed.

## Environment

The completed comparison used Python with the versions recorded in `results/revision_benchmark_protocol.json`. Install the exact verified package versions in a new environment:

```sh
python -m venv .venv
```

Activate the environment (e.g. `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on Linux/macOS), then run `python -m pip install -r revision/requirements-verified.txt`. Original launcher and general package ranges are retained as historical artifacts, not the exact verified environment.

## TCGA extended benchmark

Requires the unmodified original study archives (author-held, available for authorized reproducibility review), network access to the GDC, and at least 8 GiB of free storage; 15–20 GiB is preferable.

```sh
python revision/prepare_tcga.py --pilot PATH_TO_PILOT_ZIP --advanced PATH_TO_ADVANCED_ZIP --data revision/tcga_data
python revision/benchmark.py --data revision/tcga_data --output revision/benchmark_results
```

The recovery script enforces the archived archive hashes, 370-case eligibility, 431,531 ordered CpGs, historical per-file checksums and missingness. The benchmark uses three fixed seeds (20261002, 20261003, 20261004), five pre-existing stratified outer folds, three stratified inner folds, fold-only feature selection and preprocessing, compact-panel correlation pruning, class weights within training folds, and macro F1 for inner selection. Each new boosting learner evaluates two prespecified complexity levels, two feature selectors and four panel sizes. The three historical comparator rows are obtained from the archived identical-fold evaluations, not refitted by this revision script. No CPTAC data participate in selection.

## CPTAC numerical reproducibility audit

Requires the verified advanced archive and access to GDC source files. The audit script included here differs from the executed audit solely in its relative path to the public frozen-model parameter directory; it performs no fitting.

```sh
python revision/verify_cptac.py --archive PATH_TO_ADVANCED_ZIP --out revision/cptac_verification
```

The script verifies the frozen artifact digest and exact source measurements, reconstructs the eligibility rules and portable scoring, checks class assignments, reconstructs original batch probabilities from frozen coefficients, and regenerates aggregate metrics and original bootstrap intervals. Local patient-level CSVs and download caches are not release artifacts. Use the published static-probe quality criteria in addition to the frozen-panel threshold.

To reproduce the revised AUC confidence intervals from the locally generated scores, run `python revision/calculate_auc_intervals.py revision/cptac_verification/reproduced_predictions_local.csv revision/cptac_verification/reproduced_auc_intervals.json`. The result includes 1,000 patient-level class-stratified bootstrap resamples, using the fixed model.

## Included aggregate outputs

| File in results/ | Description |
| --- | --- |
| six_algorithm_summary.csv | Six algorithms, mean and observed repeat range of balanced accuracy, mean macro F1, POLE sensitivity and PPV. |
| six_algorithm_by_repeat.csv | All 18 algorithm-repeat rows with provenance. Blank historical fields were not available in the archived baseline summary; no values have been imputed. |
| aggregate_inner_scores.csv | Mean inner-fold macro F1 across the 48 candidate configurations, for 15 outer-fold runs; no patient identifiers. |
| revision_benchmark_protocol.json | Exact run versions, seeds, parameter grid and verification hashes. |
| reproduced_metrics.json | Aggregate historical CPTAC re-scoring verification and numerical deviation, including original bootstrap intervals. |
| reproduced_class_metrics.csv | Aggregate class-specific performance. |
| reproduced_confusion.csv | Original class-by-class counts reproduced by the audit. |
| reproduced_auc_intervals.json | Recalculated macro and class-specific AUC estimates and intervals. |

The uploaded result files are not new independent validation estimates. The additional benchmark is TCGA-only, and the numerical audit reuses CPTAC. End-to-end execution requires the separately retained historical inputs; the repository alone is not a self-contained reproduction of the original cohort construction. Only the research software, frozen parameters and aggregate outputs are distributed.
