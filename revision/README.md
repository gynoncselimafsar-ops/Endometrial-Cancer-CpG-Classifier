# Cancers 4804053 - expanded TCGA machine-learning comparison

This is an internal, research-only revision runner. It implements Reviewer 1's additional XGBoost, LightGBM and CatBoost experiments under the original repeated nested TCGA model-development framework, leaving the frozen CPTAC validation unchanged.

## Windows: how to start

1. Keep the two original ZIP files in your Downloads folder with their original names: Endometrial_CpG_Pilot_Results.zip and Endometrial_CpG_Advanced_External_Validation.zip.
2. Extract this ZIP to a new, normal writable folder, such as Documents/Cancers_ML_Revision. Do not run it from inside the ZIP.
3. Double-click run_revision.cmd, review the message, and type YES. The launcher uses Python 3.12 from the existing ChatGPT runtime (if present) or the installed Windows Python launcher. It installs required packages into a local .venv, not globally, then downloads public GDC source files.
4. Allow several hours or potentially longer for data recovery and model fitting. Keep your laptop powered, connected and awake. The underlying transfer is ~4.87 GB, plus Python dependencies. At least 8 GiB free disk before downloading is required; 15-20 GiB free is preferable.
5. If interrupted, rerun the launcher. Verified per-patient rows and completed outer folds are cached/checkpointed; the original archives remain read-only. If an error appears, send the exact message rather than editing the code or altering the archived data.
6. At completion, send benchmark_results/six_algorithm_summary.csv and six_algorithm_by_repeat.csv. For full statistical review, provide the complete benchmark_results directory (ZIP it).

Alternative: use a terminal with Python 3.12 and run the scripts manually. Both scripts accept --help. prepare_tcga.py supports --pilot, --advanced and --data paths; benchmark.py supports the same --data and an --output path.

## Data integrity

The two source archives are checked against the SHA-256 fingerprints obtained during our original audit. We use only the 370 originally eligible TCGA samples and the exact 431,531 archived static CpG IDs. Each GDC file must match its historical byte count and MD5 checksum, unique probe count, and archived included-sample missingness. The matrix is reconstructed in the original patient/probe order. No additional QC selection is performed. A different or unavailable historical source file triggers a failure, not silent substitution.

## Prespecified revision comparison

Original outer folds are used for the three seeds 20261002, 20261003 and 20261004. The inner splits are generated just as in the original script: 3 stratified folds, shuffle=True, random_state=seed+outer_fold. Outer-fold identity is checked against the archived assignments. Within each training partition, original training-only mean imputation, nonzero variance, <=5% probe missingness, multiclass ANOVA and round-robin one-vs-rest ANOVA selectors are reproduced. Compact panels of 6, 10 and 100 CpGs are greedily correlation-pruned at |r| >=0.90; the 1,000-CpG panel is unpruned. Scaling is training-fitted only. Class-balanced sample weights are computed in each training partition. No CPTAC data are used for model selection.

Each new boosting learner has two fixed complexity settings (XGBoost depth 3/5, LightGBM leaves 7/31, CatBoost depth 3/5), 200 boosting iterations, learning rate 0.05. The grid is fixed before any new results are evaluated. Each algorithm independently selects selector, panel size and complexity by inner mean macro F1, then fits on the outer training set and evaluates the untouched outer fold. This matches the original algorithm-restricted comparison structure. The original three baseline model results are taken from the archived identical-fold analysis, with provenance explicitly identified; they are not newly fitted by this runner.

Output includes 3 repetitions � 6 algorithms, macro F1, balanced accuracy, POLE sensitivity and PPV, plus fold-level selected settings and individual out-of-fold probabilities for new learners. Report repeat ranges descriptively, not as independent-patient confidence intervals. The revision algorithms cannot replace the previously frozen logistic model based on CPTAC.

## Verification and limitations

Syntax compilation, archive-hash checks, metadata, exact archived file IDs, archived baseline metrics, and outer-fold inventories were tested successfully in the available local session. The actual GDC network requests, package installation, reconstructed full matrix, and new model fits could not be run here because the local session cannot resolve external GDC servers and lacks model libraries. Therefore no new algorithm scores are available yet. This runner is not an end-to-end tested prediction pipeline until the complete run succeeds. Use its output only after checking source integrity, folds and result completeness.
