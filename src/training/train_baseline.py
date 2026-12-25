"""Train a reproducible Logistic Regression baseline for the ULB fraud dataset."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
REPORT_PATH = ROOT / "reports" / "benchmarks" / "final" / "baseline_logistic_regression.json"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
RANDOM_STATE = 42
TEST_SIZE = 0.20
DECISION_THRESHOLD = 0.50


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    raw = pd.read_csv(DATA_PATH)
    expected = set(FEATURES + [TARGET, "Time"])
    missing = expected - set(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")

    rows_before = len(raw)
    class_counts_before = raw[TARGET].value_counts().sort_index().to_dict()
    # Keep the source CSV intact; remove exact row repetitions only in this modeling copy.
    data = raw.drop_duplicates().copy()
    class_counts_after = data[TARGET].value_counts().sort_index().to_dict()

    X = data[FEATURES]
    y = data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    # Keep the operating threshold fixed for this reference run; do not tune it on test.
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= DECISION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    # A small local model-only latency sample; FastAPI/network latency is not included.
    sample = X_test.iloc[[0]]
    model.predict_proba(sample)  # warm-up
    latency_ms = []
    for _ in range(200):
        started = time.perf_counter_ns()
        model.predict_proba(sample)
        latency_ms.append((time.perf_counter_ns() - started) / 1_000_000)

    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "creditcard.csv",
        "dataset_rows_before_deduplication": rows_before,
        "dataset_rows_after_deduplication": len(data),
        "exact_duplicate_rows_removed": rows_before - len(data),
        "class_counts_before_deduplication": {str(k): int(v) for k, v in class_counts_before.items()},
        "class_counts_after_deduplication": {str(k): int(v) for k, v in class_counts_after.items()},
        "features": FEATURES,
        "excluded_columns": ["Time"],
        "target": TARGET,
        "split": {
            "method": "stratified train_test_split",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "train_fraud_count": int(y_train.sum()),
            "test_fraud_count": int(y_test.sum()),
        },
        "model": "StandardScaler + LogisticRegression(class_weight=balanced)",
        "decision_threshold": DECISION_THRESHOLD,
        "threshold_note": "Fixed reference threshold; not optimized on the test set.",
        "metrics": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "pr_auc_average_precision": float(average_precision_score(y_test, probabilities)),
            "mcc": float(matthews_corrcoef(y_test, predictions)),
            "brier_score_uncalibrated_probabilities": float(brier_score_loss(y_test, probabilities)),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "model_only_single_row_latency_ms": {
            "measurement_count": len(latency_ms),
            "median": float(pd.Series(latency_ms).median()),
            "p95": float(pd.Series(latency_ms).quantile(0.95)),
            "note": "Local estimator call after warm-up; excludes FastAPI, serialization, and network latency.",
        },
        "limitations": [
            "One fixed split and one seed; this is a baseline, not the final benchmark.",
            "Probability calibration has not yet been fitted; Brier score is for raw model probabilities.",
            "Class weights alter the effective training distribution; do not interpret probabilities as production-calibrated risk yet.",
            "The dataset's V1-V28 values are anonymized and require a dataset-row-based transaction simulator for integration.",
        ],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))
    print(f"\nReport written to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
