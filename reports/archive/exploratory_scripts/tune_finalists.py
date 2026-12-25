"""Preliminary hyperparameter search for Random Forest and Hist Gradient Boosting."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
REPORT_DIR = ROOT / "reports" / "benchmarks" / "pre_xgboost"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
RANDOM_STATE = 42


def main() -> None:
    data = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X, y = data[FEATURES], data[TARGET].astype(int)

    # Recreate the benchmark's fixed 80/20 split, then tune only on a stratified
    # 30% sample of the 80% training partition. The reference test is untouched.
    X_train, _X_test, y_train, _y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_tune, _X_unused, y_tune, _y_unused = train_test_split(
        X_train, y_train, train_size=0.30, random_state=2027, stratify=y_train
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=2027)

    searches = {
        "random_forest": (
            RandomForestClassifier(
                class_weight="balanced_subsample", n_jobs=1, random_state=2027
            ),
            {
                "n_estimators": [40, 80],
                "max_depth": [12, 16],
                "min_samples_leaf": [3, 5],
                "max_features": ["sqrt", 0.7],
                "max_samples": [0.35, 0.5],
            },
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(
                class_weight="balanced", early_stopping=True, random_state=2027
            ),
            {
                "max_iter": [60, 100],
                "learning_rate": [0.05, 0.1],
                "max_leaf_nodes": [15, 31],
                "l2_regularization": [1.0, 5.0],
            },
        ),
    }

    all_results = []
    best_models = {}
    for model_name, (estimator, parameters) in searches.items():
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=parameters,
            n_iter=4,
            scoring="average_precision",
            cv=cv,
            random_state=2027,
            n_jobs=1,
            refit=True,
            return_train_score=True,
            verbose=2,
        )
        started = time.perf_counter()
        search.fit(X_tune, y_tune)
        elapsed = time.perf_counter() - started

        results = pd.DataFrame(search.cv_results_)
        results.insert(0, "model", model_name)
        results["tuning_subset_rows"] = len(X_tune)
        results["tuning_subset_fraud_count"] = int(y_tune.sum())
        results["search_seconds"] = elapsed
        all_results.append(results)
        best_models[model_name] = {
            "best_params": search.best_params_,
            "best_mean_cv_pr_auc": float(search.best_score_),
            "search_seconds": elapsed,
        }
        print(
            f"{model_name}: best CV PR-AUC={search.best_score_:.4f}; "
            f"{elapsed:.1f}s; params={search.best_params_}",
            flush=True,
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = REPORT_DIR / "tuning_search_results.csv"
    pd.concat(all_results, ignore_index=True).to_csv(results_path, index=False)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "creditcard.csv, exact duplicate rows removed in modeling copy",
        "reference_test_used": False,
        "tuning_data": {
            "portion_of_training_partition": 0.30,
            "rows": len(X_tune),
            "frauds": int(y_tune.sum()),
            "seed": 2027,
        },
        "cv": "3-fold StratifiedKFold, shuffle=True, random_state=2027",
        "objective": "average_precision (PR-AUC)",
        "search": "RandomizedSearchCV, 4 parameter configurations per finalist",
        "models": best_models,
        "caveat": "Preliminary tuning on a stratified subset; validate finalists with the agreed repeated-CV protocol before selecting a champion.",
        "results_csv": str(results_path),
    }
    summary_path = REPORT_DIR / "tuning_best_params.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Search results: {results_path}")
    print(f"Best parameters: {summary_path}")


if __name__ == "__main__":
    main()
