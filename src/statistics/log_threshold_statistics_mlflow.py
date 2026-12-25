"""Log corrected RF-vs-XGBoost review-scenario comparisons to MLflow."""
from __future__ import annotations

import os
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "threshold_analysis"
EXPERIMENT = "FinTech-Fraud-Classification"


def main() -> None:
    tests = OUT / "threshold_scenario_statistical_tests.csv"
    folds = OUT / "threshold_scenario_fold_metrics.csv"
    report = OUT / "threshold_scenario_statistical_analysis.md"
    if not all(path.exists() for path in (tests, folds, report)):
        raise FileNotFoundError("Corrected threshold comparison outputs are incomplete")

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(EXPERIMENT)
    results = pd.read_csv(tests)
    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name="paired-threshold-scenario-tests-rf-vs-xgb-5x3",
    ):
        mlflow.set_tags({
            "project": "FinTech Fraud ML",
            "analysis_type": "paired-repeated-cv-review-scenario-comparison",
            "models": "random_forest,xgboost",
            "validation_status": "exploratory-not-promoted",
            "correction": "Nadeau-Bengio; Holm within metric family; Bonferroni CIs",
        })
        mlflow.log_params({
            "outer_cv": "RepeatedStratifiedKFold 5x3",
            "probability_threshold": 0.5,
            "review_capacities": "0,0.01,0.02,0.05,0.10",
            "primary_metric": "missed_frauds",
            "independent_final_test": False,
        })
        for _, row in results.iterrows():
            metric = row.metric
            cap = int(round(float(row.review_capacity) * 100))
            prefix = "missed_frauds" if metric == "missed_frauds" else "false_flags_per_100k"
            mlflow.log_metric(f"{prefix}_diff_xgb_minus_rf_review_pct_{cap}", float(row.mean_difference_xgb_minus_rf))
            mlflow.log_metric(f"{prefix}_holm_p_review_pct_{cap}", float(row.p_holm_within_metric_family))
            mlflow.log_metric(f"{prefix}_ci_low_review_pct_{cap}", float(row.ci95_bonferroni_low))
            mlflow.log_metric(f"{prefix}_ci_high_review_pct_{cap}", float(row.ci95_bonferroni_high))
        for path in (tests, folds, report):
            mlflow.log_artifact(str(path), artifact_path="threshold_scenario_statistics")
        run_id = mlflow.active_run().info.run_id
    print(f"Logged exploratory statistical comparison: run {run_id}")
    print(f"Experiment: {EXPERIMENT}")
    print(f"Tracking URI: {tracking_uri}")


if __name__ == "__main__":
    main()
