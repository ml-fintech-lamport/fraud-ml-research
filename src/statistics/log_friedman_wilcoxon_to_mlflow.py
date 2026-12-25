"""Log the supplementary Friedman/Wilcoxon benchmark analysis to MLflow."""
from __future__ import annotations

import os
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STATS = ROOT / "reports/statistics"
EXPERIMENT = "FinTech-Fraud-Classification"


def main() -> None:
    files = [
        STATS / "benchmark_statistical_analysis.md",
        STATS / "benchmark_friedman_results.csv",
        STATS / "benchmark_wilcoxon_pairwise.csv",
        STATS / "benchmark_pairwise_tests.csv",
    ]
    if not all(p.exists() for p in files):
        raise FileNotFoundError("Statistical report files are incomplete")
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(tracking_uri)
    exp = mlflow.set_experiment(EXPERIMENT)
    omnibus = pd.read_csv(STATS / "benchmark_friedman_results.csv")
    pairs = pd.read_csv(STATS / "benchmark_wilcoxon_pairwise.csv")
    primary = omnibus.loc[omnibus.metric == "pr_auc_average_precision"].iloc[0]
    with mlflow.start_run(experiment_id=exp.experiment_id, run_name="benchmark-friedman-wilcoxon-supplement-5x3"):
        mlflow.set_tags({
            "project": "FinTech Fraud ML",
            "analysis_type": "supplementary-friedman-wilcoxon-repeated-cv",
            "models": "five-required-classifiers",
            "validation_status": "exploratory-not-promoted",
            "dependence_caveat": "repeated-cv-folds-overlap; nominal-rank-test-p-values",
            "holm": "10 Wilcoxon pairs per metric; 7 Friedman metrics",
        })
        mlflow.log_params({
            "cv": "RepeatedStratifiedKFold-5x3",
            "paired_blocks": 15,
            "primary_metric": "pr_auc_average_precision",
            "posthoc_test": "paired Wilcoxon signed-rank",
            "omnibus_test": "Friedman",
        })
        mlflow.log_metric("friedman_pr_auc_statistic", float(primary.friedman_statistic))
        mlflow.log_metric("friedman_pr_auc_p_nominal", float(primary.p_value_nominal))
        mlflow.log_metric("friedman_pr_auc_p_holm", float(primary.p_holm_across_metrics))
        mlflow.log_metric("friedman_pr_auc_kendalls_w", float(primary.kendalls_w_effect_size))
        rf_xgb = pairs[(pairs.metric == "pr_auc_average_precision") & (pairs.model_a == "random_forest") & (pairs.model_b == "xgboost")]
        if len(rf_xgb) == 1:
            row = rf_xgb.iloc[0]
            mlflow.log_metric("wilcoxon_pr_auc_rf_minus_xgb_median", float(row.median_difference_a_minus_b))
            mlflow.log_metric("wilcoxon_pr_auc_rf_xgb_p_holm", float(row.p_holm_within_metric))
            mlflow.log_metric("wilcoxon_pr_auc_rf_xgb_rank_biserial", float(row.rank_biserial_effect_a_minus_b))
        for path in files:
            mlflow.log_artifact(str(path), artifact_path="benchmark_statistical_analysis")
        run_id = mlflow.active_run().info.run_id
    print(f"Logged statistical analysis run {run_id}")
    print(f"Experiment: {EXPERIMENT}")
    print(f"Tracking URI: {tracking_uri}")


if __name__ == "__main__":
    main()
