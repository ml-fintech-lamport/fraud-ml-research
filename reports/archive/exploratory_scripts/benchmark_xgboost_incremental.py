"""Benchmark XGBoost on the exact repeated CV splits used by the prior candidates."""
from __future__ import annotations
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
REPORT_DIR = ROOT / "reports" / "benchmarks"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 3
THRESHOLD = 0.5


def main() -> None:
    data = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X, y = data[FEATURES], data["Class"].astype(int)
    X_train, _X_reference, y_train, _y_reference = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, y_train = X_train.reset_index(drop=True), y_train.reset_index(drop=True)
    splitter = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    splits = list(splitter.split(X_train, y_train))
    rows = []

    for split_no, (fit_idx, valid_idx) in enumerate(splits):
        repeat_no, fold_no = split_no // N_SPLITS + 1, split_no % N_SPLITS + 1
        X_fit, X_valid = X_train.iloc[fit_idx], X_train.iloc[valid_idx]
        y_fit, y_valid = y_train.iloc[fit_idx], y_train.iloc[valid_idx]
        seed = RANDOM_STATE + split_no
        imbalance_ratio = float((y_fit == 0).sum() / (y_fit == 1).sum())
        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            scale_pos_weight=imbalance_ratio,
            n_jobs=4,
            random_state=seed,
            verbosity=0,
        )
        started = time.perf_counter()
        model.fit(X_fit, y_fit)
        fit_seconds = time.perf_counter() - started
        probability = model.predict_proba(X_valid)[:, 1]
        predicted = (probability >= THRESHOLD).astype(int)
        metrics = {
            "accuracy": 1.0 - float(((predicted != y_valid.to_numpy()).sum()) / len(y_valid)),
            "precision": precision_score(y_valid, predicted, zero_division=0),
            "recall": recall_score(y_valid, predicted, zero_division=0),
            "f1": f1_score(y_valid, predicted, zero_division=0),
            "roc_auc": roc_auc_score(y_valid, probability),
            "pr_auc_average_precision": average_precision_score(y_valid, probability),
            "mcc": matthews_corrcoef(y_valid, predicted),
            "brier_score_uncalibrated": brier_score_loss(y_valid, probability),
        }
        for metric, value in metrics.items():
            rows.append({"model": "xgboost", "repeat": repeat_no, "fold": fold_no,
                         "seed": seed, "metric": metric, "value": float(value),
                         "threshold_rule": "probability >= 0.50", "probability_output": True,
                         "fit_seconds": fit_seconds, "scale_pos_weight": imbalance_ratio})
        print(f"repeat {repeat_no}/{N_REPEATS}, fold {fold_no}/{N_SPLITS}: XGBoost done ({fit_seconds:.1f}s)", flush=True)

    PRE_XGB_DIR = REPORT_DIR / "pre_xgboost"
    FINAL_DIR = REPORT_DIR / "final"
    PRE_XGB_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    xgb_results = pd.DataFrame(rows)
    xgb_path = FINAL_DIR / "xgboost_metrics_long.csv"
    xgb_results.to_csv(xgb_path, index=False)

    # Assemble the required five candidates. Keep the earlier HistGradientBoosting
    # results as a supplementary comparator, but replace that provisional slot here.
    prior = pd.read_csv(PRE_XGB_DIR / "benchmark_metrics_long.csv")
    final = pd.concat([prior[prior["model"] != "hist_gradient_boosting"], xgb_results], ignore_index=True)
    final_path = FINAL_DIR / "benchmark_metrics_long.csv"
    final.to_csv(final_path, index=False)
    summary = final.groupby(["model", "metric"], as_index=False)["value"].agg(mean="mean", std="std", median="median")
    summary_path = FINAL_DIR / "benchmark_summary.csv"
    summary.to_csv(summary_path, index=False)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidates": ["logistic_regression", "random_forest", "xgboost", "linear_svm", "mlp"],
        "supplementary_candidate": "hist_gradient_boosting (kept in earlier benchmark, replaced by XGBoost in final five-model set)",
        "cv": "RepeatedStratifiedKFold, 5 folds x 3 repeats, random_state=42; same splits as earlier benchmark",
        "training_partition": "80% stratified training partition; reference holdout not used",
        "xgboost": {
            "version": "3.4.1",
            "n_estimators": 200, "learning_rate": 0.05, "max_depth": 4,
            "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8,
            "scale_pos_weight": "computed as negative/positive count inside each training fold",
            "threshold": THRESHOLD,
        },
        "limitations": ["This adds XGBoost with one reasonable baseline configuration; tune it only if it is competitive.",
                        "All probabilities are uncalibrated; Brier scores are descriptive.",
                        "Threshold-based metrics use the default 0.5 and are not a business operating point.",
                        "No significance tests have been performed."],
        "xgboost_csv": str(xgb_path),
        "final_long_csv": str(final_path),
        "final_summary_csv": str(summary_path),
    }
    metadata_path = FINAL_DIR / "benchmark_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nFinal five-model mean metrics:")
    print(summary.pivot(index="model", columns="metric", values="mean").round(4).to_string())
    print(f"\nFinal detailed: {final_path}\nFinal summary: {summary_path}")


if __name__ == "__main__":
    main()
