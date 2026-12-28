# Endometrial cancer CpG classifier

Research code and model parameters for DNA methylation-based molecular classification of endometrial cancer. This is a private, draft reproducibility repository under revision. It is not a clinical diagnostic tool.

## Repository contents

- `frozen_model/`: original frozen multinomial logistic regression coefficients, intercepts, imputation/scaling parameters, ordered 1,000-CpG panel, model metadata and a portable NumPy scoring implementation.
- `original_pipeline/`: historical pilot, TCGA development and CPTAC external validation source scripts, selected aggregate quality-control and performance metadata.
- `revision/`: prespecified extended TCGA nested comparison of XGBoost, LightGBM and CatBoost with the original three comparator algorithms. Training is still in progress; no new results are claimed here.

## Frozen model and scoring

The original fitted model used scikit-learn 1.8.0. The four output classes are UCEC_CN_HIGH, UCEC_CN_LOW, UCEC_MSI and UCEC_POLE in that order. The archived fitted artifact SHA-256 is 1a4e5d3ceb141cc89254e969c0dedb709999e297d9fc10fa61cffa2a81c534f2, matching the digest recorded in the archived CPTAC evaluation. The portable scorer reconstructs the archived parameterization without retraining.

Install NumPy (the historical environment used NumPy 2.3.5). For an authorized CSV of beta values with a unique sample_id column and CpG columns, run:

    python frozen_model/score_frozen.py input_beta.csv output_scores.csv

The scorer enforces the frozen-panel missingness threshold (at most 10%). Published sample-quality requirements and assay-represented static-probe missingness must be assessed separately before scoring. The scorer has passed synthetic tests and parameter round-trip verification; independent patient-level rescoring from original CPTAC beta values has not yet been performed with this implementation.

## Historical validation

The archived CPTAC validation involved 86 eligible cases. The original frozen model achieved balanced accuracy 0.8041, macro F1 0.8210 and macro one-vs-rest AUC 0.9428. These are archived aggregate results, not a newly performed validation. Original external performance and the frozen coefficients have not been changed by the revision benchmark.

## Reproducing training and validation

The archived original pipeline expects its study-specific metadata, authorized beta measurements, static probe lists and original prerequisite files. The revision runner checks the identity of the original study archives, verifies each TCGA source file against historical length and MD5, and uses the archived outer-fold assignments. See revision/README.md for the exact runner requirements and limitations.

This private draft does not contain individual patient-level datasets, raw methylation matrices, prediction records, reviewer correspondence or internal audit reports. Original study-specific inputs are not redistributed here; therefore the full historical pipeline cannot be executed from this repository alone. No public license or release is established until author review and data-sharing checks are complete.
