"""Import existing CV benchmark results into MLflow as five candidate runs.

This script logs evidence and artifacts only. It does not register or promote a
model; that requires a chosen candidate and an agreed final-evaluation gate.
"""
from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reports" / "benchmarks" / "final"
STATS = ROOT / "reports" / "statistics"
DATASET = ROOT / "datasets" / "creditcard.csv"
EXPERIMENT_NAME = "FinTech-Fraud-Classification"
METRICS = [
    "accuracy", "precision", "recall", "f1", "roc_auc",
    "pr_auc_average_precision", "mcc", "brier_score_uncalibrated",
]


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    metrics_path = RESULTS / "benchmark_metrics_long.csv"
    summary_path = RESULTS / "benchmark_summary.csv"
    metadata_path = RESULTS / "benchmark_metadata.json"
    if not all(path.exists() for path in (metrics_path, summary_path, metadata_path, DATASET)):
        raise FileNotFoundError("Benchmark CSV/metadata or local dataset is missing")

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}",
    )
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)
    all_results = pd.read_csv(metrics_path)
    summary = pd.read_csv(summary_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    dataset_hash = sha256(DATASET)

    for model_name, frame in all_results.groupby("model", sort=True):
        run_summary = summary.loc[summary.model == model_name]
        run_metrics = frame.pivot(index=["repeat", "fold"], columns="metric", values="value")
        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name=f"initial-cv-{model_name}",
        ):
            mlflow.set_tags({
                "project": "FinTech Fraud ML",
                "model_name": model_name,
                "validation_status": "candidate-not-promoted",
                "evaluation_protocol": "RepeatedStratifiedKFold-5x3",
                "data_role": "80-percent-training-partition-cv",
            })
            mlflow.log_params({
                "dataset": DATASET.name,
                "dataset_sha256": dataset_hash,
                "target": "Class",
                "features": "V1-V28,Amount",
                "excluded_feature": "Time",
                "rows_after_exact_deduplication": metadata["rows_after_deduplication"],
                "cv_splitter": "RepeatedStratifiedKFold",
                "cv_folds": 5,
                "cv_repeats": 3,
                "cv_random_state": 42,
                "threshold_probability_models": 0.5,
                "threshold_linear_svm_margin": 0.0,
                "scikit_learn_version": package_version("scikit-learn"),
                "xgboost_version": package_version("xgboost"),
                "mlflow_version": mlflow.__version__,
                "model_configuration": metadata["model_configurations"][model_name],
            })
            for _, row in run_summary.iterrows():
                mlflow.log_metric(f"{row.metric}_mean", float(row["mean"]))
                mlflow.log_metric(f"{row.metric}_std", float(row["std"]))
                mlflow.log_metric(f"{row.metric}_median", float(row["median"]))
            for metric in run_metrics.columns:
                for step, value in enumerate(run_metrics[metric].tolist()):
                    mlflow.log_metric(f"fold_{metric}", float(value), step=step)

            model_csv = RESULTS / f"{model_name}_fold_metrics.csv"
            frame.to_csv(model_csv, index=False)
            mlflow.log_artifact(str(model_csv), artifact_path="fold_metrics")
            for path in (metrics_path, summary_path, metadata_path):
                mlflow.log_artifact(str(path), artifact_path="benchmark")
            for path in (
                STATS / "benchmark_statistical_analysis.md",
                STATS / "benchmark_pairwise_tests.csv",
            ):
                if path.exists():
                    mlflow.log_artifact(str(path), artifact_path="statistical_analysis")
            run_id = mlflow.active_run().info.run_id
        model_csv.unlink(missing_ok=True)
        print(f"Logged {model_name}: run {run_id}")

    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Tracking URI: {tracking_uri}")
    print("Five candidate runs logged. No model was registered or promoted.")


if __name__ == "__main__":
    main()
