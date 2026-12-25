"""Log the threshold/review trade-off grid and Pareto analysis to MLflow."""
from __future__ import annotations
import os
from pathlib import Path
import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/threshold_analysis"
EXPERIMENT = "FinTech-Fraud-Classification"


def main() -> None:
    artifacts = [
        OUT / "threshold_policy_tradeoff_report.md",
        OUT / "threshold_policy_tradeoff_grid.csv",
        OUT / "threshold_policy_pareto_front.csv",
        OUT / "threshold_policy_recall_target_scenarios.csv",
    ]
    if not all(p.exists() for p in artifacts):
        raise FileNotFoundError("Trade-off analysis files are incomplete")
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(uri)
    exp = mlflow.set_experiment(EXPERIMENT)
    grid = pd.read_csv(artifacts[1])
    targets = pd.read_csv(artifacts[3])
    with mlflow.start_run(experiment_id=exp.experiment_id, run_name="threshold-review-policy-tradeoff-grid"):
        mlflow.set_tags({
            "project": "FinTech Fraud ML",
            "analysis_type": "threshold-review-capacity-tradeoff-and-pareto",
            "models": "random_forest,xgboost",
            "validation_status": "exploratory-no-policy-selected",
            "independent_final_test": "false",
        })
        mlflow.log_params({
            "outer_cv": "RepeatedStratifiedKFold-5x3",
            "threshold_rows": len(grid),
            "review_capacities": "0,1,2,5,10 percent",
            "pareto_objectives": "missed_frauds,false_auto_flags_per_100k,legitimate_reviews",
            "illustrative_capture_targets": "90,95,99 percent",
            "reviewed_fraud_assumption": "potentially-caught-not-human-performance",
        })
        for target in (0.90, 0.95, 0.99):
            subset = targets[targets.illustrative_capture_target == target]
            mlflow.log_metric(f"target_{int(target*100)}_pct_mean_missed_frauds", float(subset.missed_frauds_mean.mean()))
            mlflow.log_metric(f"target_{int(target*100)}_pct_mean_false_flags_per_100k", float(subset.false_auto_flags_per_100k.mean()))
            mlflow.log_metric(f"target_{int(target*100)}_pct_mean_review_queue", float(subset.review_queue_mean.mean()))
        for artifact in artifacts:
            mlflow.log_artifact(str(artifact), artifact_path="threshold_policy_tradeoffs")
        run_id = mlflow.active_run().info.run_id
    print(f"Logged trade-off analysis run {run_id}")
    print(f"Experiment: {EXPERIMENT}")
    print(f"Tracking URI: {uri}")

if __name__ == "__main__":
    main()
