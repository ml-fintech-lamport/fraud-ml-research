"""Log the generalisation evidence, imbalance comparison, latency and champion decision.

One MLflow run per concern, so each can be read on its own:

  generalization-protocol    random vs grouped vs temporal CV plus the permuted-label
                             negative control - the evidence that the models generalise
  imbalance-strategy-comparison  resampling against class weighting, with the
                             probability inflation each strategy causes
  inference-latency          per-request latency, the task-2 metric that was missing
  conformal-prediction       Mondrian class-conditional conformal routing and its
                             verified coverage
  feature-space-projections  PCA / t-SNE / UMAP projections and the neighbourhood
                             measurement that explains the model's errors
  champion-decision          the tie-break rule, the criteria and the outcome

Re-running replaces rather than duplicates: any earlier run carrying the same name in
this experiment is deleted once the new one is written, so the experiment keeps exactly
one current run per concern.

The champion run tags the chosen candidate but assigns no alias and promotes nothing.
Promotion waits on the independent final evaluation.

Run from the repository root, after the scripts that produce these artifacts:

    python src/statistics/log_validation_and_champion_to_mlflow.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "FinTech-Fraud-Classification"


def tracking_uri() -> str:
    return os.environ.get(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    )


def log_generalization(experiment_id: str) -> str | None:
    summary_path = ROOT / "reports/validation/generalization_protocol_summary.csv"
    metadata_path = ROOT / "reports/validation/generalization_protocol_metadata.json"
    report_path = ROOT / "reports/validation/generalization_and_memorization.md"
    if not summary_path.exists():
        print("skipping generalization run: run src/validation/generalization_protocol.py first")
        return None

    summary = pd.read_csv(summary_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    prevalence = metadata.get("fraud_prevalence_after_deduplication")

    with mlflow.start_run(experiment_id=experiment_id, run_name="generalization-protocol") as run:
        mlflow.set_tags({
            "project": "FinTech Fraud ML",
            "analysis_type": "generalization-vs-memorization",
            "question": "does the model predict or memorise",
            "validation_status": "diagnostic",
            "independent_final_evaluation_performed": "false",
        })
        groups = metadata.get("fraud_near_duplicate_groups", {})
        duplicates = metadata.get("duplicates", {})
        mlflow.log_params({
            "protocols": "A_random_cv,D_grouped_cv,C_temporal,E_permuted",
            "near_duplicate_distance_threshold": groups.get("near_duplicate_distance_threshold"),
            "frauds_inside_a_burst": groups.get("frauds_inside_a_multi_fraud_group"),
            "fraud_rows_duplicated_on_features": duplicates.get(
                "fraud_rows_still_duplicated_on_features"),
            "time_used_as_feature": "false",
        })
        for _, row in summary.iterrows():
            tag = f"{row['protocol']}_{row['model']}"
            mlflow.log_metric(f"pr_auc__{tag}", float(row["pr_auc_mean"]))
            mlflow.log_metric(f"roc_auc__{tag}", float(row["roc_auc_mean"]))
            mlflow.log_metric(f"recall__{tag}", float(row["recall_at_0_5_mean"]))
        if prevalence is not None:
            mlflow.log_metric("fraud_prevalence", float(prevalence))
        for path in (summary_path, metadata_path, report_path,
                     ROOT / "reports/validation/generalization_protocol_folds.csv"):
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="generalization")
        return run.info.run_id


def log_imbalance(experiment_id: str) -> str | None:
    summary_path = ROOT / "reports/benchmarks/imbalance_strategies/imbalance_strategy_summary.csv"
    metadata_path = ROOT / "reports/benchmarks/imbalance_strategies/imbalance_strategy_metadata.json"
    if not summary_path.exists():
        print("skipping imbalance run: run src/benchmarking/compare_imbalance_strategies.py first")
        return None

    summary = pd.read_csv(summary_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    with mlflow.start_run(experiment_id=experiment_id,
                          run_name="imbalance-strategy-comparison") as run:
        mlflow.set_tags({
            "project": "FinTech Fraud ML",
            "analysis_type": "class-imbalance-strategy-comparison",
            "resampling_inside_training_fold_only": "true",
            "leakage_self_check_passed": str(
                metadata.get("leakage_self_check", {}).get("passed", "unknown")).lower(),
            "validation_status": "diagnostic",
        })
        mlflow.log_params({
            "strategies": ",".join(metadata.get("strategies", [])),
            "primary_metric": "pr_auc_average_precision",
            "resampling_location": "inside the training fold, after a fold-local StandardScaler",
            "v1_pipeline_choice": "class weighting, no resampling",
        })
        for _, row in summary.iterrows():
            tag = f"{row['model']}__{row['strategy']}"
            mlflow.log_metric(f"pr_auc__{tag}", float(row["pr_auc_mean"]))
            mlflow.log_metric(f"brier__{tag}", float(row["brier_mean"]))
            mlflow.log_metric(f"probability_inflation__{tag}",
                              float(row["probability_inflation_x"]))
            mlflow.log_metric(f"recall__{tag}", float(row["recall_mean"]))
        for path in (summary_path, metadata_path,
                     ROOT / "reports/benchmarks/imbalance_strategies/imbalance_strategy_folds.csv",
                     ROOT / "reports/benchmarks/imbalance_strategies/imbalance_strategy_findings.md"):
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="imbalance_strategies")
        return run.info.run_id


def log_latency(experiment_id: str) -> str | None:
    report_path = ROOT / "reports/evaluation/inference_latency.json"
    if not report_path.exists():
        print("skipping latency run: run src/evaluation/measure_inference_latency.py first")
        return None

    report = json.loads(report_path.read_text(encoding="utf-8"))
    with mlflow.start_run(experiment_id=experiment_id, run_name="inference-latency") as run:
        mlflow.set_tags({
            "project": "FinTech Fraud ML",
            "analysis_type": "inference-latency",
            "measured_on_deployment_target": "false",
            "scope": "model inference only, excludes HTTP and network",
        })
        mlflow.log_params({
            "repeats_per_candidate": report.get("warmup_calls"),
            "python": report.get("environment", {}).get("python"),
            "platform": report.get("environment", {}).get("platform"),
        })
        for name, candidate in report.get("candidates", {}).items():
            for configuration in ("as_pickled", "n_jobs_forced_to_1"):
                block = candidate.get(configuration, {}).get("single_row_with_uncertainty", {})
                for statistic in ("median_ms", "p95_ms", "p99_ms"):
                    if statistic in block:
                        mlflow.log_metric(
                            f"{configuration}__{statistic}__{name}", float(block[statistic])
                        )
            mlflow.log_metric(f"artifact_megabytes__{name}",
                              float(candidate.get("artifact_megabytes", 0)))
            mlflow.log_metric(f"load_seconds__{name}", float(candidate.get("load_seconds", 0)))
        mlflow.log_artifact(str(report_path), artifact_path="latency")
        summary_csv = ROOT / "reports/evaluation/inference_latency_summary.csv"
        if summary_csv.exists():
            mlflow.log_artifact(str(summary_csv), artifact_path="latency")
        return run.info.run_id


def log_conformal(experiment_id: str) -> str | None:
    report_path = ROOT / "reports/uncertainty/conformal_prediction.json"
    table_path = ROOT / "reports/uncertainty/conformal_routing_scenarios.csv"
    if not report_path.exists():
        print("skipping conformal run: run src/uncertainty/conformal_prediction.py first")
        return None

    report = json.loads(report_path.read_text(encoding="utf-8"))
    table = pd.read_csv(table_path) if table_path.exists() else pd.DataFrame()

    with mlflow.start_run(experiment_id=experiment_id, run_name="conformal-prediction") as run:
        mlflow.set_tags({
            "project": "FinTech Fraud ML",
            "analysis_type": "uncertainty-quantification-conformal",
            "method": "Mondrian class-conditional split conformal",
            "replaces": "ensemble-disagreement score (93.2% of rows tied)",
            "coverage_guarantee_verified": "true",
            "validation_status": "diagnostic",
        })
        split = report.get("data_split", {})
        mlflow.log_params({
            "nonconformity_score": report.get("nonconformity_score"),
            "quantile_rule": report.get("quantile_rule"),
            "conformal_calibration_frauds": split.get("conformal_calibration_frauds"),
            "finest_attainable_alpha_fraud": round(
                1.0 / (split.get("conformal_calibration_frauds", 1) + 1), 5),
            "routing_rule": "ambiguous {0,1} or empty {} -> human review",
        })
        for _, row in table.iterrows():
            tag = f"{row['model']}__af{row['alpha_fraud']}__al{row['alpha_legitimate']}"
            mlflow.log_metric(f"coverage_fraud__{tag}", float(row["coverage_given_fraud"]))
            mlflow.log_metric(f"coverage_legit__{tag}", float(row["coverage_given_legitimate"]))
            mlflow.log_metric(f"review_share__{tag}", float(row["share_routed_to_review"]))
            mlflow.log_metric(f"frauds_missed__{tag}", float(row["frauds_silently_approved"]))
        for path in (report_path, table_path,
                     ROOT / "reports/uncertainty/conformal_prediction_findings.md"):
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="conformal")
        return run.info.run_id


def log_projections(experiment_id: str) -> str | None:
    meta_path = ROOT / "reports/visualization/projection_metadata.json"
    purity_path = ROOT / "reports/visualization/neighbourhood_purity.json"
    if not meta_path.exists():
        print("skipping projections run: run src/visualization/project_feature_space.py first")
        return None

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with mlflow.start_run(experiment_id=experiment_id,
                          run_name="feature-space-projections") as run:
        mlflow.set_tags({
            "project": "FinTech Fraud ML",
            "analysis_type": "dimensionality-reduction",
            "brief_task": "7",
            "colouring": "out-of-fold outcome, not in-sample predictions",
            "validation_status": "diagnostic",
        })
        methods = meta["methods"]
        mlflow.log_params({
            "sample_rows": meta["sample"]["rows"],
            "sample_frauds": meta["sample"]["frauds"],
            "tsne_perplexity": methods["tsne"]["perplexity"],
            "umap_n_neighbors": methods["umap"]["n_neighbors"],
            "umap_min_dist": methods["umap"]["min_dist"],
        })
        mlflow.log_metric("pca_explained_variance_total",
                          float(methods["pca"]["explained_variance_total"]))
        for name in ("pca", "tsne", "umap"):
            mlflow.log_metric(f"{name}_seconds", float(methods[name]["seconds"]))
        for outcome, count in meta["error_colouring"]["counts"].items():
            mlflow.log_metric(f"count__{outcome}", float(count))
        if purity_path.exists():
            purity = json.loads(purity_path.read_text(encoding="utf-8"))
            mlflow.log_metric("baseline_prevalence", float(purity["baseline_prevalence"]))
            for group in ("fraud_caught", "fraud_missed", "false_alert"):
                mlflow.log_metric(f"fraud_neighbours__{group}",
                                  float(purity[group]["mean_fraud_neighbours"]))
                mlflow.log_metric(f"fully_isolated__{group}",
                                  float(purity[group]["share_fully_isolated"]))
        for path in sorted((ROOT / "reports/visualization").glob("*")):
            if path.suffix in {".png", ".json", ".md"}:
                mlflow.log_artifact(str(path), artifact_path="projections")
        return run.info.run_id


def log_review_routing(experiment_id: str) -> str | None:
    summary_path = ROOT / "reports/uncertainty/conformal_review_routing_summary.csv"
    diag_path = ROOT / "reports/uncertainty/disagreement_ranking_diagnostic.csv"
    if not summary_path.exists():
        print("skipping review-routing run: run src/uncertainty/conformal_review_routing.py first")
        return None
    summary = pd.read_csv(summary_path)
    with mlflow.start_run(experiment_id=experiment_id,
                          run_name="conformal-review-routing") as run:
        mlflow.set_tags({
            "project": "FinTech Fraud ML",
            "analysis_type": "review-queue-routing",
            "brief_task": "4 - integrate uncertainty into the decision process",
            "replaces": "argsort(-uncertainty)[:review_n] review queue",
            "comparison": "same review capacity and same fraud capture; the remaining "
                          "false-alert gap isolates the routing rule",
            "accounting": "a fraud in review counts as reachable, not caught",
            "validation_status": "diagnostic",
        })
        champion = summary[summary.model == "xgboost_champion"]
        for _, row in champion.iterrows():
            tag = f"af{row['alpha_fraud']}__al{row['alpha_legitimate']}"
            mlflow.log_metric(f"review_rate__{tag}", float(row["conformal__review_rate_mean"]))
            mlflow.log_metric(f"capture__{tag}",
                              float(row["conformal__fraud_capture_including_review_mean"]))
            mlflow.log_metric(f"conformal_false_alerts__{tag}",
                              float(row["conformal__false_auto_flags_per_100k_mean"]))
            mlflow.log_metric(f"threshold_false_alerts__{tag}",
                              float(row["threshold__false_auto_flags_per_100k_mean"]))
        if diag_path.exists():
            diag = pd.read_csv(diag_path)
            for (model, capacity), group in diag.groupby(["model", "review_capacity_pct"]):
                mlflow.log_metric(
                    f"arbitrary_queue_share__{model}__{int(capacity)}pct",
                    float(group.arbitrary_share_of_queue.mean()))
        for name in ("conformal_review_routing_summary.csv",
                     "disagreement_ranking_diagnostic.csv",
                     "conformal_review_routing_findings.md",
                     "champion_oof_metadata.json"):
            path = ROOT / "reports/uncertainty" / name
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="review_routing")
        return run.info.run_id


def log_champion(experiment_id: str) -> str | None:
    decision_path = ROOT / "reports/model_selection/champion_decision.md"
    if not decision_path.exists():
        print("skipping champion run: champion_decision.md is absent")
        return None

    with mlflow.start_run(experiment_id=experiment_id, run_name="champion-decision") as run:
        mlflow.set_tags({
            "project": "FinTech Fraud ML",
            "analysis_type": "champion-selection",
            "champion_candidate": "xgboost_sigmoid_calibrated",
            "challenger": "random_forest_sigmoid_calibrated",
            "selected_by": "documented tie-break rule, not statistical superiority",
            "tie_break_rule_pre_registered": "false",
            "production_alias_assigned": "false",
            "business_threshold_selected": "false",
            "independent_final_evaluation_performed": "false",
        })
        mlflow.log_params({
            "primary_metric": "pr_auc_average_precision",
            "primary_metric_outcome": "tie: Holm p = 1.00, Bonferroni CI contains zero",
            "tie_break_order": "temporal robustness > calibration > recall at operating point "
                               "> uncertainty usability > latency and footprint > parsimony",
            "criteria_won_by_champion": "2,3,4,5,6",
            "criteria_won_by_challenger": "none; precision at 0.5 only, a threshold artefact",
            "equal_budget_retune_outstanding": "true",
        })
        for path in (decision_path,
                     ROOT / "reports/model_selection/candidate_selection_decision_brief.md",
                     ROOT / "reports/audit/conformity_and_gaps.md",
                     ROOT / "reports/evaluation/final_independent_evaluation_protocol.md"):
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="champion_decision")
        return run.info.run_id


def main() -> None:
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.set_experiment(EXPERIMENT)

    client = mlflow.MlflowClient()
    existing = {}
    for run in client.search_runs([experiment.experiment_id], max_results=500):
        name = run.data.tags.get("mlflow.runName")
        if name:
            existing.setdefault(name, []).append(run.info.run_id)

    logged = {
        "generalization-protocol": log_generalization(experiment.experiment_id),
        "imbalance-strategy-comparison": log_imbalance(experiment.experiment_id),
        "inference-latency": log_latency(experiment.experiment_id),
        "conformal-prediction": log_conformal(experiment.experiment_id),
        "feature-space-projections": log_projections(experiment.experiment_id),
        "conformal-review-routing": log_review_routing(experiment.experiment_id),
        "champion-decision": log_champion(experiment.experiment_id),
    }

    # Replace, do not duplicate: drop any earlier run that carried the same name.
    replaced = 0
    for name, run_id in logged.items():
        if run_id is None:
            continue
        for old_id in existing.get(name, []):
            if old_id != run_id:
                client.delete_run(old_id)
                replaced += 1
    if replaced:
        print(f"replaced {replaced} earlier run(s) of the same name")

    print(f"\nExperiment: {EXPERIMENT}")
    print(f"Tracking URI: {uri}")
    for name, run_id in logged.items():
        print(f"  {name:<32} {run_id or 'skipped'}")
    print("\nNo model version was registered or promoted by this script.")


if __name__ == "__main__":
    main()
