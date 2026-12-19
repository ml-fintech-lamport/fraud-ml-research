# ML Engineering / Data Science / DevOps handoff

## Responsibilities

### ML Engineer

- Maintain dataset preparation, five-model benchmark, tuning, calibration and inference code.
- Deliver the feature schema (`V1`–`V28`, `Amount`), target (`Class`, training only), preprocessing, dependency versions and model signatures.
- Preserve per-model/per-repeat/per-fold metrics and configuration metadata.
- Supply calibrated candidate artifacts, JSON examples and the uncertainty definition.
- Update candidates after statistical review or integration requirements.

### Data Scientist

- Own the statistical comparison, multiple-comparison handling, confidence intervals, effect sizes and interpretation of repeated-fold dependence.
- Own MLflow experiment organization, logging of parameters/metrics/artifacts and Model Registry records.
- Return the accepted evaluation criteria, conclusions, and the model version/alias approved for deployment.
- Avoid promotion until the team agrees on validation criteria and independent final evaluation.

### DevOps

- Host the shared MLflow tracking service and persistent artifact storage, manage team access/secrets, and include it in the deployment environment.

## ML Engineer deliverables

| Deliverable | Path |
|---|---|
| Per-fold benchmark scores for five required candidates | `reports/benchmarks/final/benchmark_metrics_long.csv` |
| Summary statistics | `reports/benchmarks/final/benchmark_summary.csv` |
| Dataset/split/model protocol | `reports/benchmarks/final/benchmark_metadata.json` |
| XGBoost tuning and validation artifacts | `reports/benchmarks/final/xgboost_tuning_*.json`, `xgboost_tuning_results.csv`, `xgboost_tuned_cv_*.csv/json` |
| RF and XGBoost calibration/uncertainty diagnostics | `reports/calibration/` |
| Local calibrated candidates | **champion** `models/fraud_xgboost_equal_budget_sigmoid_calibrated.joblib`, **challenger** `models/fraud_random_forest_equal_budget_sigmoid_calibrated.joblib` (the November `fraud_*_sigmoid_calibrated.joblib` pair is superseded and is **not** the champion) |
| Reproducible benchmark | `src/benchmarking/benchmark_models.py` |
| Corrected pairwise statistical analysis | `src/statistics/analyze_benchmark.py` |
| Statistical report and full comparison table | `reports/statistics/benchmark_statistical_analysis.md`, `benchmark_pairwise_tests.csv` |
| MLflow import script for the five benchmark runs | `src/statistics/log_benchmark_to_mlflow.py` |
| Threshold / review sensitivity analysis | ⚠️ **superseded** — `reports/threshold_analysis/threshold_review_analysis.md` (November configurations, disagreement-score queue) |
| Review routing, current | `reports/uncertainty/conformal_review_routing_findings.md` — champion out-of-fold predictions, conformal routing |
| MLflow logger for threshold scenarios | `src/statistics/log_threshold_sensitivity_mlflow.py` |
| Candidate model versions in local registry | `src/statistics/register_champion_candidate.py` (⚠️ the superseded `register_candidate_models.py`, which registered the November artefacts, has been removed) |
| Service contract and examples | `contracts/ml/`, `docs/inference-service.md` |

## Fields to log in MLflow

- Dataset identity/hash, deduplication policy and feature schema version.
- Model family, hyperparameters, Python/library versions and code revision.
- Repeat, fold, seed and split identifier.
- Per-fold Average Precision, ROC-AUC, precision, recall, F1, MCC, accuracy and fit time.
- Threshold rule for class metrics; Linear SVM uses a decision margin rather than a probability.
- Calibration method/data and Brier/ECE diagnostics where applicable.
- Uncertainty formula and its interpretation limits.
- CSVs, summary, plots, model signature and JSON examples as artifacts.

## Evaluation cautions

1. The fixed reference partition was already consulted for baseline diagnostics; keep a genuinely untouched final evaluation set for final claims.
2. The current tuned-candidate checks use limited folds and should be treated as preliminary.
3. Holdout-derived review coverage is illustrative and must not be used as a production threshold.
4. Current disagreement-based uncertainty is not a guaranteed probability of error.

## Data Scientist return items

- Selected statistical protocol and corrected pairwise results.
- Confidence intervals, effect sizes and limitations of inference.
- Recommended metric/acceptance criteria and cautious model comparison.
- MLflow experiment/run links and candidate registry version/alias after the gate is satisfied.

## Analysis currently produced

The repeated-CV report uses a corrected paired t-test for the shared folds, Holm adjustment across the 10 candidate pairs per metric, and Bonferroni simultaneous confidence intervals. The primary metric is PR-AUC. The RF–XGBoost PR-AUC difference is not significant after correction (difference +0.0067, Holm-adjusted p=1.00; corrected interval includes zero), so neither should be declared statistically superior from this run. The report and full CSV contain the assumptions and secondary exploratory metrics.

The local MLflow experiment contains five initial benchmark runs and two additional threshold-sensitivity runs. Two model names are registered locally, each with two versions. **Version 1 of both is the November registration, carries no metrics and is not the champion.** The current state is `FinTech-Fraud-Xgboost-Candidate` **v2** under the alias `champion-candidate` and `FinTech-Fraud-Random-Forest-Candidate` **v2** under `challenger`, both from the equal-budget calibrated artefacts. No version carries a production stage, and the aliases authorise integration and load testing only — not production.

The repeated 5-fold × 3-repeat threshold sensitivity is exploratory. At probability threshold 0.5 and no review, mean missed frauds are 70.3 for XGBoost versus 111.0 for RF. At 1% review they are 46.0 versus 49.3; at 5% they are 45.0 versus 44.0. Thus XGBoost has a small-recall advantage at low review capacity, while results are close or slightly favor RF at higher capacity. A paired repeated-CV comparison with Nadeau–Bengio correction and Holm adjustment is in `reports/threshold_analysis/threshold_scenario_statistical_analysis.md` (**⚠️ superseded**, same reason). At 0% review, XGBoost has 8.1 fewer missed frauds per fold on average than RF (Holm p=0.0008), alongside 7.9 more automatic false flags per 100k (Holm p=0.0116). At 1–10% review, missed-fraud differences are not significant after correction. These exploratory scenarios do not establish a production champion; review capacities are illustrative and the final independent evaluation remains outstanding.

## Additional requested analyses completed

- Added Friedman omnibus tests for all seven benchmark metrics and paired Wilcoxon post-hoc tests for all 10 model pairs per metric, with Holm correction. The full output is in `reports/statistics/benchmark_friedman_results.csv` and `benchmark_wilcoxon_pairwise.csv`; the main report now includes the PR-AUC interpretation. Because the 15 folds come from repeated CV on one dataset, these rank-test p-values are labeled nominal; the dependence-corrected paired t-test, corrected confidence intervals and Cohen dz remain available as the primary dependence-aware comparison. MLflow run: `benchmark-friedman-wilcoxon-supplement-5x3`.
- Built a 2,210-row threshold/review grid, a 662-row Pareto frontier and nearest 90%/95%/99% capture scenarios from existing calibrated out-of-fold predictions. These are exploratory, and human review is assumed to catch reviewed fraud only for the simulated upper-bound capture metric. Report: `reports/threshold_analysis/threshold_policy_tradeoff_report.md`. MLflow run: `threshold-review-policy-tradeoff-grid`. **⚠️ Superseded (18 December):** computed with the November configurations rather than the equal-budget champion, and the queue is filled by the disagreement score. Current analysis: `reports/uncertainty/conformal_review_routing_findings.md`, MLflow run `conformal-review-routing`.
- No production policy, review limit, model champion or registry alias was selected. A fresh independent final evaluation remains outstanding.
