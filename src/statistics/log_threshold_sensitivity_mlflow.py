"""Log RF/XGBoost threshold-sensitivity results to the local MLflow experiment."""
from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "threshold_analysis"
EXPERIMENT = "FinTech-Fraud-Classification"


def metric_key(base: str, capacity: float) -> str:
    suffix = "0" if capacity == 0 else str(int(capacity * 100))
    return f"{base}_review_pct_{suffix}"


def main() -> None:
    curve_path = OUT / "threshold_review_tradeoffs.csv"
    summary_path = OUT / "threshold_review_tradeoffs_summary.csv"
    oof_path = OUT / "calibrated_oof_predictions.csv.gz"
    metadata_path = OUT / "threshold_analysis_metadata.json"
    report_path = OUT / "threshold_review_analysis.md"
    if not all(p.exists() for p in (curve_path, summary_path, oof_path, metadata_path, report_path)):
        raise FileNotFoundError("Threshold-sensitivity outputs are incomplete")

    default_uri = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", default_uri)
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(EXPERIMENT)
    summary = pd.read_csv(summary_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    for model_name in ("random_forest", "xgboost"):
        subset = summary[(summary.model == model_name) & (summary.threshold == 0.5)]
        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name=f"threshold-sensitivity-{model_name}-5x3",
        ):
            mlflow.set_tags({
                "project": "FinTech Fraud ML",
                "model_name": model_name,
                "validation_status": "exploratory-not-promoted",
                "analysis_type": "recall-false-alert-review-capacity-sensitivity",
            })
            mlflow.log_params({
                "outer_cv": metadata["outer_cv"],
                "inner_calibration": metadata["inner_calibration"],
                "probability_threshold_for_logged_scenarios": 0.5,
                "objective": metadata["objective"],
                "review_strategy": metadata["review_strategy"],
                "selection_status": metadata["selection_status"],
            })
            for _, row in subset.iterrows():
                capacity = float(row.review_capacity_requested)
                for metric in (
                    "fraud_capture_recall_including_review", "missed_frauds_approved",
                    "false_auto_flags_per_100k", "legitimate_transactions_in_review",
                    "frauds_in_review", "auto_flag_precision",
                ):
                    mean = row.get(f"{metric}_mean")
                    sd = row.get(f"{metric}_std")
                    if pd.notna(mean):
                        mlflow.log_metric(metric_key(f"{metric}_mean", capacity), float(mean))
                    if pd.notna(sd):
                        mlflow.log_metric(metric_key(f"{metric}_std", capacity), float(sd))
            for artifact in (curve_path, summary_path, oof_path, metadata_path, report_path):
                mlflow.log_artifact(str(artifact), artifact_path="threshold_sensitivity")
            run_id = mlflow.active_run().info.run_id
        print(f"Logged {model_name}: run {run_id}")

    print(f"Experiment: {EXPERIMENT}")
    print(f"Tracking URI: {tracking_uri}")
    print("Threshold scenarios logged as exploratory candidates; no threshold or model promoted.")


if __name__ == "__main__":
    main()
