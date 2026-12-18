"""Compare five fraud-classification models on shared repeated stratified folds."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
import xgboost
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
REPORT_DIR = ROOT / "reports" / "benchmarks" / "final"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
N_REPEATS = 3
PROBABILITY_THRESHOLD = 0.50


def build_models(fold_seed: int, imbalance_ratio: float) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced", max_iter=2000, random_state=fold_seed
            )),
        ]),
        "random_forest": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=40,
                max_depth=14,
                min_samples_leaf=3,
                max_samples=0.35,
                class_weight="balanced_subsample",
                n_jobs=4,
                random_state=fold_seed,
            )),
        ]),
        "xgboost": Pipeline([
            ("model", XGBClassifier(
                objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                n_estimators=200, learning_rate=0.05, max_depth=4,
                min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=1.0, scale_pos_weight=imbalance_ratio,
                n_jobs=4, random_state=fold_seed, verbosity=0,
            )),
        ]),
        "linear_svm": Pipeline([
            ("scale", StandardScaler()),
            ("model", LinearSVC(
                class_weight="balanced", dual="auto", max_iter=5000,
                random_state=fold_seed,
            )),
        ]),
        "mlp": Pipeline([
            ("scale", StandardScaler()),
            ("model", MLPClassifier(
                hidden_layer_sizes=(32,),
                batch_size=2048,
                learning_rate_init=0.001,
                alpha=0.0001,
                max_iter=60,
                early_stopping=True,
                n_iter_no_change=8,
                random_state=fold_seed,
            )),
        ]),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    rows_before = len(data)
    data = data.drop_duplicates().copy()
    X = data[FEATURES]
    y = data[TARGET].astype(int)

    # Recreate the fixed reference holdout from the baseline and keep it out of CV.
    X_train, _X_reference_test, y_train, _y_reference_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)

    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
    )
    split_indices = list(splitter.split(X_train, y_train))
    records: list[dict] = []

    for split_number, (fit_idx, valid_idx) in enumerate(split_indices):
        repeat_number = split_number // N_SPLITS + 1
        fold_number = split_number % N_SPLITS + 1
        X_fit, X_valid = X_train.iloc[fit_idx], X_train.iloc[valid_idx]
        y_fit, y_valid = y_train.iloc[fit_idx], y_train.iloc[valid_idx]
        seed = RANDOM_STATE + split_number
        imbalance_ratio = float((y_fit == 0).sum() / (y_fit == 1).sum())

        for model_name, model in build_models(seed, imbalance_ratio).items():
            fit_started = time.perf_counter()
            if model_name == "mlp":
                sample_weights = compute_sample_weight("balanced", y_fit)
                model.fit(X_fit, y_fit, model__sample_weight=sample_weights)
            else:
                model.fit(X_fit, y_fit)
            fit_seconds = time.perf_counter() - fit_started

            if hasattr(model, "predict_proba"):
                scores = model.predict_proba(X_valid)[:, 1]
                predictions = (scores >= PROBABILITY_THRESHOLD).astype(int)
                threshold_rule = "probability >= 0.50"
                brier = float(brier_score_loss(y_valid, scores))
                probability_output = True
            else:
                scores = model.decision_function(X_valid)
                predictions = (scores >= 0.0).astype(int)
                threshold_rule = "linear decision margin >= 0"
                brier = None
                probability_output = False

            metrics = {
                "accuracy": float(accuracy_score(y_valid, predictions)),
                "precision": float(precision_score(y_valid, predictions, zero_division=0)),
                "recall": float(recall_score(y_valid, predictions, zero_division=0)),
                "f1": float(f1_score(y_valid, predictions, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_valid, scores)),
                "pr_auc_average_precision": float(average_precision_score(y_valid, scores)),
                "mcc": float(matthews_corrcoef(y_valid, predictions)),
            }
            if brier is not None:
                metrics["brier_score_uncalibrated"] = brier

            for metric_name, value in metrics.items():
                records.append({
                    "model": model_name,
                    "repeat": repeat_number,
                    "fold": fold_number,
                    "seed": seed,
                    "metric": metric_name,
                    "value": value,
                    "threshold_rule": threshold_rule,
                    "probability_output": probability_output,
                    "fit_seconds": fit_seconds,
                })
            print(
                f"repeat {repeat_number}/{N_REPEATS}, fold {fold_number}/{N_SPLITS}: "
                f"{model_name} done ({fit_seconds:.1f}s)",
                flush=True,
            )

    results = pd.DataFrame(records)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = REPORT_DIR / "benchmark_metrics_long.csv"
    results.to_csv(results_path, index=False)

    summary = (
        results.groupby(["model", "metric"], as_index=False)["value"]
        .agg(mean="mean", std="std", median="median")
    )
    summary_path = REPORT_DIR / "benchmark_summary.csv"
    summary.to_csv(summary_path, index=False)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "creditcard.csv",
        "rows_before_deduplication": rows_before,
        "rows_after_deduplication": len(data),
        "features": FEATURES,
        "target": TARGET,
        "excluded_feature": "Time",
        "evaluation_data": "80% reference training partition only; reference test partition not used in this benchmark",
        "cv": {
            "splitter": "RepeatedStratifiedKFold",
            "n_splits": N_SPLITS,
            "n_repeats": N_REPEATS,
            "random_state": RANDOM_STATE,
            "folds_shared_across_models": True,
        },
        "model_configurations": {
            "logistic_regression": "StandardScaler + LogisticRegression(class_weight=balanced)",
            "random_forest": "RandomForestClassifier(40 trees, depth 14, max_samples=0.35, balanced_subsample)",
            "xgboost": "XGBClassifier with scale_pos_weight computed inside each training fold",
            "linear_svm": "StandardScaler + LinearSVC(class_weight=balanced); ranking scores are decision margins, not probabilities",
            "mlp": "StandardScaler + MLPClassifier(32,), balanced sample weights, early stopping",
        },
        "xgboost_version": xgboost.__version__,
        "thresholds": {
            "probability_models": PROBABILITY_THRESHOLD,
            "linear_svm": 0.0,
            "note": "Default operating points are reported for threshold-based metrics only; no threshold was tuned.",
        },
        "limitations": [
            "This is a default-configuration benchmark, not hyperparameter tuning.",
            "Probabilities are not calibrated; Brier scores are descriptive and should not be compared as calibrated risk quality.",
            "Linear SVM outputs margins; Brier score is omitted until probability calibration.",
            "The fixed reference test split was not used in this benchmark.",
            "Inference latency will be measured at the API level after a finalist is selected.",
        ],
        "outputs": [str(results_path), str(summary_path)],
    }
    metadata_path = REPORT_DIR / "benchmark_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nMean CV metrics (default configurations):")
    print(summary.pivot(index="model", columns="metric", values="mean").round(4).to_string())
    print(f"\nDetailed results: {results_path}")
    print(f"Summary: {summary_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()

