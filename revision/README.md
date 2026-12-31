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

Requires the verified advanced archive and access to GDC source files. The audit script included here uses a relative path to the public frozen-model parameter directory and pins the corrected metadata checksum; it performs no fitting.

```sh
python revision/verify_cptac.py --archive PATH_TO_ADVANCED_ZIP --out revision/cptac_verification
```

The script verifies the frozen artifact digest and exact source measurements, reconstructs the eligibility rules and portable scoring, checks class assignments, reconstructs original batch probabilities from frozen coefficients, and regenerates aggregate metrics and original bootstrap intervals. Local patient-level CSVs and download caches are not release artifacts. Use the published static-probe quality criteria in addition to the frozen-panel threshold.

To reproduce the revised AUC confidence intervals from the locally generated scores, run `python revision/calculate_auc_intervals.py revision/cptac_verification/reproduced_predictions_local.csv revision/cptac_verification/reproduced_auc_intervals.json`. The result includes 1,000 patient-level class-stratified bootstrap resamples, using the fixed model.

### Required author-held inputs and access

The audit requires the original, unmodified `Endometrial_CpG_Advanced_External_Validation.zip` (SHA-256: `75458d8c78d841afd44765711d34aefb525e805b4dace22b3920274abff39379`). Within its `Endometrial_CpG_Advanced/` directory, the following files are used:

| Relative path | Purpose |
| --- | --- |
| `advanced_results/20261002/frozen_tcga_model.joblib` | Original fitted TCGA classifier and frozen preprocessing. |
| `probe_ids.npy` | Ordered static CpG identifiers. |
| `external_probe_presence.npy` | Platform-represented static-probe mask. |
| `cptac_eligible.csv` | Matched CPTAC sample/file/patient mapping and molecular labels. |
| `model_patients.csv` | TCGA patient identifiers for overlap verification. |
| `external_results/external_download_integrity.csv` | Original GDC methylation file IDs, checksums, sizes and probe/missingness summaries. |
| `external_results/external_sample_qc.csv` | Historical patient-level eligibility decisions. |
| `external_results/external_predictions.csv` | Historical eligible-case class assignments and predicted probabilities. |
| `external_results/external_metrics.json` | Historical aggregate metrics for comparison. |
| `cptac_cbio_samples.json` | Source sample-quality annotations. |

The 96 processed CPTAC methylation beta-value files are retrieved separately from the NCI GDC using the archived file manifest and verified against the recorded checksums. The separate TCGA pilot archive is not required for this CPTAC audit. The audit matches all 95 eligibility decisions and all 86 historical class assignments (73 of 86 correctly classified against the reference labels); these are reproduction results, not a new independent validation.

To request the author-held materials for reproducibility review, email the corresponding author, Selim Afşar, at **selim.afsar@balikesir.edu.tr**, with manuscript identifier **cancers-4804053**, the intended research/reproducibility purpose, and the required files. Provision of the archive or its constituent files is subject to applicable source-repository access and data-sharing conditions. If redistribution is restricted, coordinate authorized access with the corresponding author. Patient-level files are not included in the public GitHub or Zenodo archive.

For a metadata-only integrity check (no GDC downloads), add `--metadata-only` to the audit command. The metadata correction in version 1.0.1 also updates the expected metadata checksum in the verification script; the fitted model and frozen scoring parameters are unchanged.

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
