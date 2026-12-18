"""Validate tuned finalists on shared repeated CV; keep the reference holdout untouched."""
from __future__ import annotations
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
REPORT_DIR = ROOT / "reports" / "benchmarks" / "pre_xgboost"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
RANDOM_STATE = 42
N_SPLITS = 3
N_REPEATS = 1


def main() -> None:
    data = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X, y = data[FEATURES], data["Class"].astype(int)
    X_train, _X_test, y_train, _y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)

    templates = {
        "random_forest_tuned": RandomForestClassifier(
            n_estimators=80, max_depth=16, min_samples_leaf=3, max_features=0.7,
            max_samples=0.35, class_weight="balanced_subsample", n_jobs=4,
            random_state=RANDOM_STATE,
        ),
        "hist_gradient_boosting_tuned": HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.1, max_leaf_nodes=15,
            l2_regularization=1.0, class_weight="balanced", early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }
    splits = list(RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
    ).split(X_train, y_train))
    rows = []
    for split_no, (fit_idx, valid_idx) in enumerate(splits):
        repeat_no, fold_no = split_no // N_SPLITS + 1, split_no % N_SPLITS + 1
        X_fit, X_valid = X_train.iloc[fit_idx], X_train.iloc[valid_idx]
        y_fit, y_valid = y_train.iloc[fit_idx], y_train.iloc[valid_idx]
        seed = RANDOM_STATE + split_no
        for name, template in templates.items():
            model = template.set_params(random_state=seed)
            started = time.perf_counter()
            model.fit(X_fit, y_fit)
            fit_seconds = time.perf_counter() - started
            probability = model.predict_proba(X_valid)[:, 1]
            predicted = (probability >= 0.5).astype(int)
            metrics = {
                "pr_auc_average_precision": average_precision_score(y_valid, probability),
                "roc_auc": roc_auc_score(y_valid, probability),
                "precision_at_0_5": precision_score(y_valid, predicted, zero_division=0),
                "recall_at_0_5": recall_score(y_valid, predicted, zero_division=0),
                "f1_at_0_5": f1_score(y_valid, predicted, zero_division=0),
                "mcc_at_0_5": matthews_corrcoef(y_valid, predicted),
                "brier_uncalibrated": brier_score_loss(y_valid, probability),
            }
            for metric, value in metrics.items():
                rows.append({"model": name, "repeat": repeat_no, "fold": fold_no,
                             "seed": seed, "metric": metric, "value": float(value),
                             "fit_seconds": fit_seconds})
            print(f"repeat {repeat_no}/{N_REPEATS}, fold {fold_no}/{N_SPLITS}: {name} done ({fit_seconds:.1f}s)", flush=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    detail_path = REPORT_DIR / "tuned_finalists_cv_long.csv"
    results.to_csv(detail_path, index=False)
    summary = results.groupby(["model", "metric"], as_index=False)["value"].agg(mean="mean", std="std", median="median")
    summary_path = REPORT_DIR / "tuned_finalists_cv_summary.csv"
    summary.to_csv(summary_path, index=False)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "creditcard.csv, exact duplicate rows removed in modeling copy",
        "reference_test_used": False,
        "cv": "StratifiedKFold, 3 folds x 1 repeat, random_state=42; shared folds",
        "threshold_metrics": "fixed threshold 0.5 for descriptive reporting only; not tuned",
        "probabilities": "uncalibrated estimator probabilities",
        "limitations": ["No statistical significance tests were performed.",
                        "Brier scores are uncalibrated and descriptive.",
                        "The fixed reference holdout was not evaluated."],
        "detail_csv": str(detail_path),
        "summary_csv": str(summary_path),
    }
    metadata_path = REPORT_DIR / "tuned_finalists_cv_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nMean CV metrics:")
    print(summary.pivot(index="model", columns="metric", values="mean").round(4).to_string())
    print(f"\nDetailed: {detail_path}\nSummary: {summary_path}\nMetadata: {metadata_path}")


if __name__ == "__main__":
    main()

