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

Re-running adds a new run per concern; it does NOT delete anything by default.

Deleting runs is opt-in, because this script also runs against the team's shared MLflow
server, where other people log into the same experiment and a run of theirs can carry the
same name. Pass --prune-duplicates to drop superseded runs, and see the "Deletion safety"
block below for the five rules that constrain it.

The champion run tags the chosen candidate but assigns no alias and promotes nothing.
Promotion waits on the independent final evaluation.

Run from the repository root, after the scripts that produce these artifacts:

    python src/statistics/log_validation_and_champion_to_mlflow.py
    python src/statistics/log_validation_and_champion_to_mlflow.py --prune-duplicates --dry-run
    python src/statistics/log_validation_and_champion_to_mlflow.py --prune-duplicates
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "FinTech-Fraud-Classification"
LOCAL_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", LOCAL_TRACKING_URI)


# --- Deletion safety -------------------------------------------------------
# This script runs against the team's shared MLflow server, where other people log
# runs into the same experiment. "Delete the older run with this name" is therefore
# not local housekeeping: a colleague's run can carry the same name and would be
# destroyed. Five rules constrain every deletion below.
#
#   1. Nothing is deleted unless --prune-duplicates is passed.
#   2. --dry-run lists what would be deleted (run_id, name, start time) and deletes
#      nothing.
#   3. Only runs tagged as created by THIS script for THIS user are candidates. A
#      run without both tags is never touched, whoever owns it - including the runs
#      written before this safeguard existed.
#   4. A tracking URI that is not the local SQLite file requires a typed
#      confirmation, or an explicit --yes.
#   5. Only individual runs are ever deleted. Never an experiment, never a
#      registered model, never a model version.
OWNER_TAG = "registered_by"
SCRIPT_TAG = "registered_by_script"
PROVENANCE_SCRIPT = "src/statistics/log_validation_and_champion_to_mlflow.py"

# The only run names this script writes, and so the only ones it may ever prune.
RUN_NAMES = frozenset({
    "generalization-protocol", "imbalance-strategy-comparison", "inference-latency",
    "conformal-prediction", "feature-space-projections", "conformal-review-routing",
    "champion-decision",
})


def provenance_tags() -> dict[str, str]:
    """Tags marking a run as written by this script, for the current user.

    The identity is the MLflow account where one is configured, so runs stay
    attributable per person on the shared server, and the OS user locally.
    """
    owner = os.environ.get("MLFLOW_TRACKING_USERNAME") or getpass.getuser()
    return {OWNER_TAG: owner, SCRIPT_TAG: PROVENANCE_SCRIPT}


def own_runs(client, experiment_id: str) -> list:
    """Runs this script wrote for this user, and nobody else's.

    The server-side filter uses only the constant script tag, never the user name,
    so a user name cannot widen or break the query. Ownership is then checked here.
    """
    owner = provenance_tags()[OWNER_TAG]
    runs = client.search_runs(
        [experiment_id],
        filter_string=f"tags.{SCRIPT_TAG} = '{PROVENANCE_SCRIPT}'",
        max_results=1000,
    )
    return [r for r in runs if r.data.tags.get(OWNER_TAG) == owner]


def describe_run(run) -> str:
    started = datetime.fromtimestamp(run.info.start_time / 1000, tz=timezone.utc)
    name = run.data.tags.get("mlflow.runName", "?")
    return f"{run.info.run_id}  {name:<32}  {started:%Y-%m-%d %H:%M:%S} UTC"


def confirm_shared_server(uri: str, count: int, assume_yes: bool) -> bool:
    """Require an explicit confirmation before deleting on a non-local server."""
    if uri == LOCAL_TRACKING_URI:
        return True
    print(f"\n  The tracking URI is NOT the local file: {uri}")
    print(f"  {count} run(s) would be permanently deleted on a shared server.")
    if assume_yes:
        print("  --yes was given: proceeding.")
        return True
    if not sys.stdin.isatty():
        print("  Refusing: no terminal to confirm on. Re-run with --yes if this is "
              "intended.")
        return False
    return input("  Type DELETE to confirm, anything else to skip: ").strip() == "DELETE"


def prune_duplicates(client, experiment_id: str, uri: str, keep: set[str],
                     dry_run: bool, assume_yes: bool) -> int:
    """Delete this script's own superseded runs. See the five rules above."""
    stale = [r for r in own_runs(client, experiment_id)
             if r.info.run_id not in keep
             and r.data.tags.get("mlflow.runName") in RUN_NAMES]
    if not stale:
        print("  nothing to prune: no superseded run of this script, for this user")
        return 0
    print(f"  {len(stale)} superseded run(s) of this script, for this user:")
    for run in sorted(stale, key=lambda r: r.info.start_time):
        print(f"    {describe_run(run)}")
    if dry_run:
        print("  --dry-run: nothing was deleted.")
        return 0
    if not confirm_shared_server(uri, len(stale), assume_yes):
        print("  not confirmed: nothing was deleted.")
        return 0
    for run in stale:
        client.delete_run(run.info.run_id)
    print(f"  deleted {len(stale)} run(s)")
    return len(stale)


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
        mlflow.set_tags(provenance_tags())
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
        mlflow.set_tags(provenance_tags())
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
        mlflow.set_tags(provenance_tags())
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
        mlflow.set_tags(provenance_tags())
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
        mlflow.set_tags(provenance_tags())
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
        mlflow.set_tags(provenance_tags())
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
        mlflow.set_tags(provenance_tags())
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


def main(prune_duplicates_flag: bool = False, dry_run: bool = False,
         assume_yes: bool = False) -> None:
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.set_experiment(EXPERIMENT)
    client = mlflow.MlflowClient()

    logged = {
        "generalization-protocol": log_generalization(experiment.experiment_id),
        "imbalance-strategy-comparison": log_imbalance(experiment.experiment_id),
        "inference-latency": log_latency(experiment.experiment_id),
        "conformal-prediction": log_conformal(experiment.experiment_id),
        "feature-space-projections": log_projections(experiment.experiment_id),
        "conformal-review-routing": log_review_routing(experiment.experiment_id),
        "champion-decision": log_champion(experiment.experiment_id),
    }

    print("\nSuperseded runs:")
    if prune_duplicates_flag:
        prune_duplicates(
            client, experiment.experiment_id, uri,
            keep={run_id for run_id in logged.values() if run_id},
            dry_run=dry_run, assume_yes=assume_yes,
        )
    else:
        print("  kept. Nothing is deleted without --prune-duplicates; earlier runs of "
              "the same name stay in the experiment.")

    print(f"\nExperiment: {EXPERIMENT}")
    print(f"Tracking URI: {uri}")
    for name, run_id in logged.items():
        print(f"  {name:<32} {run_id or 'skipped'}")
    print("\nNo model version was registered or promoted by this script.")
    print("No experiment and no registered model is ever deleted by this script.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--prune-duplicates", dest="prune_duplicates_flag", action="store_true",
        help="delete this script's own superseded runs for this user; off by default")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="with --prune-duplicates, list what would be deleted and delete nothing")
    parser.add_argument(
        "--yes", dest="assume_yes", action="store_true",
        help="skip the typed confirmation required on a non-local tracking URI")
    main(**vars(parser.parse_args()))
