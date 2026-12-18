"""Preliminary XGBoost hyperparameter search on the same tuning partition."""
from __future__ import annotations
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
REPORT_DIR = ROOT / "reports" / "benchmarks" / "final"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
SEED = 2027


def main() -> None:
    data = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X, y = data[FEATURES], data["Class"].astype(int)
    X_train, _X_holdout, y_train, _y_holdout = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_tune, _X_other, y_tune, _y_other = train_test_split(
        X_train, y_train, train_size=0.30, random_state=SEED, stratify=y_train
    )
    scale_pos_weight = float((y_tune == 0).sum() / (y_tune == 1).sum())
    estimator = XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        scale_pos_weight=scale_pos_weight, n_jobs=4, verbosity=0, random_state=SEED,
    )
    parameters = {
        "n_estimators": [150, 250, 350],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [3, 4, 5],
        "min_child_weight": [1, 5, 10],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "reg_lambda": [1.0, 5.0],
    }
    search = RandomizedSearchCV(
        estimator, parameters, n_iter=6, scoring="average_precision",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        random_state=SEED, n_jobs=1, refit=True, return_train_score=True, verbose=2,
    )
    started = time.perf_counter()
    search.fit(X_tune, y_tune)
    elapsed = time.perf_counter() - started

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = REPORT_DIR / "xgboost_tuning_results.csv"
    pd.DataFrame(search.cv_results_).to_csv(results_path, index=False)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "creditcard.csv; exact duplicates removed in modeling copy",
        "reference_holdout_used": False,
        "tuning_partition": {"fraction_of_training_partition": 0.30, "rows": len(X_tune), "frauds": int(y_tune.sum()), "seed": SEED},
        "cv": "3-fold StratifiedKFold, shuffle=True, random_state=2027",
        "objective": "average_precision",
        "scale_pos_weight": scale_pos_weight,
        "n_iter": 6,
        "best_params": search.best_params_,
        "best_mean_cv_pr_auc": float(search.best_score_),
        "search_seconds": elapsed,
        "results_csv": str(results_path),
        "caveat": "Preliminary tuning on a subset; validate on shared full training CV before model selection.",
    }
    summary_path = REPORT_DIR / "xgboost_tuning_best.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
