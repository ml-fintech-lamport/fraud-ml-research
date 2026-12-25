"""Tune Random Forest and XGBoost under an identical search budget, then revalidate.

Why this script exists
----------------------
The finalists were previously tuned by two different scripts, with different budgets:
XGBoost got 6 configurations (`src/benchmarking/tune_xgboost.py`), Random Forest got 4
(`reports/archive/exploratory_scripts/tune_finalists.py`, which is no longer part of
the current workflow). Comparing a model tuned over 6 configurations against one tuned
over 4 is not a fair comparison, and the champion decision is the thing that depends
on it. This script replaces both with one versioned, reproducible run in which the two
finalists get exactly the same budget, the same folds, the same objective and the same
subsample.

Protocol
--------
Stage 1 - search. `RandomizedSearchCV`, N_ITER configurations per model, scored by
average precision over the same 3 stratified folds of the same stratified subsample of
the reference training partition. The reference test partition is never touched.

Stage 2 - revalidation. Both tuned configurations are refitted and scored on the full
5-fold x 3-repeat protocol used by `src/benchmarking/benchmark_models.py`, so the
numbers land on the same scale as the five-model benchmark and the paired differences
can be tested the same way.

`scale_pos_weight` for XGBoost and `class_weight` for Random Forest are computed inside
each training fold, never on the whole partition.

Run from the repository root:

    python src/benchmarking/tune_finalists_equal_budget.py
    python src/benchmarking/tune_finalists_equal_budget.py --n-iter 24   # wider search
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
REPORT_DIR = ROOT / "reports" / "benchmarks" / "equal_budget_tuning"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
RANDOM_STATE = 42
TUNING_SEED = 2027
TEST_SIZE = 0.20
TUNING_FRACTION = 0.30
TUNING_FOLDS = 3
N_SPLITS = 5
N_REPEATS = 3
THRESHOLD = 0.50
N_JOBS = 4

RANDOM_FOREST_SPACE = {
    "n_estimators": [40, 60, 80, 120, 160],
    "max_depth": [8, 12, 14, 16, 20, None],
    "min_samples_leaf": [1, 2, 3, 5, 10],
    "max_features": [0.3, 0.5, 0.7, "sqrt"],
    "max_samples": [0.25, 0.35, 0.5, 0.75],
}
XGBOOST_SPACE = {
    "n_estimators": [100, 150, 200, 250, 350],
    "learning_rate": [0.02, 0.05, 0.1, 0.2],
    "max_depth": [3, 4, 5, 6, 8],
    "min_child_weight": [1, 5, 10, 20],
    "subsample": [0.7, 0.8, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.85, 1.0],
    "reg_lambda": [1.0, 2.0, 5.0, 10.0],
}


def base_estimators(imbalance_ratio: float, seed: int) -> dict:
    return {
        "random_forest": RandomForestClassifier(
            class_weight="balanced_subsample", n_jobs=N_JOBS, random_state=seed
        ),
        "xgboost": XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            scale_pos_weight=imbalance_ratio, n_jobs=N_JOBS, random_state=seed,
            verbosity=0,
        ),
    }


def search_spaces() -> dict:
    return {"random_forest": RANDOM_FOREST_SPACE, "xgboost": XGBOOST_SPACE}


def tuned_estimator(model: str, params: dict, imbalance_ratio: float, seed: int):
    """Rebuild a tuned configuration with fold-local class weighting."""
    if model == "random_forest":
        return RandomForestClassifier(
            class_weight="balanced_subsample", n_jobs=N_JOBS, random_state=seed, **params
        )
    return XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        scale_pos_weight=imbalance_ratio, n_jobs=N_JOBS, random_state=seed,
        verbosity=0, **params
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-iter", type=int, default=12,
                        help="configurations sampled per model; identical for both")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH).drop_duplicates()
    X_all, y_all = data[FEATURES], data[TARGET].astype(int)
    X_train, _, y_train, _ = train_test_split(
        X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_all
    )
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)

    X_tune, _, y_tune, _ = train_test_split(
        X_train, y_train, train_size=TUNING_FRACTION,
        random_state=TUNING_SEED, stratify=y_train
    )
    tuning_ratio = float((y_tune == 0).sum() / (y_tune == 1).sum())
    print(f"training partition: {len(X_train)} rows, {int(y_train.sum())} frauds")
    print(f"tuning subsample:   {len(X_tune)} rows, {int(y_tune.sum())} frauds")
    print(f"budget: {args.n_iter} configurations per model, "
          f"{TUNING_FOLDS}-fold, objective average_precision\n", flush=True)

    # ---- stage 1: equal-budget search ----
    best: dict[str, dict] = {}
    search_frames = []
    spaces = search_spaces()
    for model, estimator in base_estimators(tuning_ratio, TUNING_SEED).items():
        started = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=spaces[model],
            n_iter=args.n_iter,
            scoring="average_precision",
            cv=StratifiedKFold(TUNING_FOLDS, shuffle=True, random_state=TUNING_SEED),
            random_state=TUNING_SEED,
            n_jobs=1,          # the estimators already use N_JOBS internally
            refit=False,
            error_score="raise",
        )
        search.fit(X_tune, y_tune)
        elapsed = time.perf_counter() - started
        best[model] = {
            "best_params": search.best_params_,
            "best_mean_cv_pr_auc": float(search.best_score_),
            "search_seconds": round(elapsed, 1),
            "configurations_evaluated": int(len(search.cv_results_["params"])),
        }
        frame = pd.DataFrame(search.cv_results_)
        frame.insert(0, "model", model)
        search_frames.append(frame)
        print(f"{model}: best PR-AUC {search.best_score_:.4f} in {elapsed:.0f}s")
        print(f"  {search.best_params_}\n", flush=True)

    # ---- stage 2: revalidation on the shared repeated protocol ----
    print(f"revalidating both on {N_SPLITS} folds x {N_REPEATS} repeats\n", flush=True)
    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
    )
    records = []
    for split_number, (fit_idx, valid_idx) in enumerate(splitter.split(X_train, y_train)):
        repeat_number = split_number // N_SPLITS + 1
        fold_number = split_number % N_SPLITS + 1
        X_fit, X_valid = X_train.iloc[fit_idx], X_train.iloc[valid_idx]
        y_fit, y_valid = y_train.iloc[fit_idx], y_train.iloc[valid_idx]
        fold_ratio = float((y_fit == 0).sum() / (y_fit == 1).sum())
        seed = RANDOM_STATE + split_number

        for model in ("random_forest", "xgboost"):
            estimator = tuned_estimator(model, best[model]["best_params"], fold_ratio, seed)
            started = time.perf_counter()
            estimator.fit(X_fit, y_fit)
            scores = estimator.predict_proba(X_valid)[:, 1]
            fit_seconds = time.perf_counter() - started
            predictions = (scores >= THRESHOLD).astype(int)
            records.append({
                "model": f"{model}_tuned_equal_budget",
                "repeat": repeat_number,
                "fold": fold_number,
                "seed": seed,
                "pr_auc_average_precision": float(average_precision_score(y_valid, scores)),
                "roc_auc": float(roc_auc_score(y_valid, scores)),
                "brier_score_uncalibrated": float(brier_score_loss(y_valid, scores)),
                "precision_at_0_5": float(precision_score(y_valid, predictions, zero_division=0)),
                "recall_at_0_5": float(recall_score(y_valid, predictions, zero_division=0)),
                "f1_at_0_5": float(f1_score(y_valid, predictions, zero_division=0)),
                "mcc_at_0_5": float(matthews_corrcoef(y_valid, predictions)),
                "fit_seconds": round(fit_seconds, 1),
            })
            print(f"  repeat {repeat_number} fold {fold_number} {model:<14} "
                  f"PR-AUC={records[-1]['pr_auc_average_precision']:.4f} "
                  f"recall={records[-1]['recall_at_0_5']:.3f} ({fit_seconds:.0f}s)",
                  flush=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(records)
    folds_path = REPORT_DIR / "equal_budget_tuned_cv_long.csv"
    results.to_csv(folds_path, index=False)
    pd.concat(search_frames, ignore_index=True).to_csv(
        REPORT_DIR / "equal_budget_search_results.csv", index=False
    )

    metric_columns = [c for c in results.columns
                      if c not in ("model", "repeat", "fold", "seed")]
    summary = results.groupby("model")[metric_columns].agg(["mean", "std", "median"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()
    summary_path = REPORT_DIR / "equal_budget_tuned_cv_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Paired difference on the primary metric, with the repeated-CV variance correction
    # used elsewhere in this project (Nadeau-Bengio), so the number is comparable.
    pivot = results.pivot_table(
        index=["repeat", "fold"], columns="model", values="pr_auc_average_precision"
    )
    differences = (pivot["random_forest_tuned_equal_budget"]
                   - pivot["xgboost_tuned_equal_budget"]).to_numpy()
    n = len(differences)
    corrected_variance = differences.var(ddof=1) * (1.0 / n + 1.0 / (N_SPLITS - 1))
    t_statistic = (differences.mean() / np.sqrt(corrected_variance)
                   if corrected_variance > 0 else 0.0)
    from scipy import stats
    p_value = float(2 * stats.t.sf(abs(t_statistic), df=n - 1))

    comparison = {
        "primary_metric": "pr_auc_average_precision",
        "paired_folds": int(n),
        "mean_difference_rf_minus_xgb": float(differences.mean()),
        "corrected_t_statistic": float(t_statistic),
        "corrected_p_value": p_value,
        "variance_correction": "Nadeau-Bengio, factor 1/n + n_test/n_train",
        "conclusion": ("difference not statistically significant at 0.05"
                       if p_value >= 0.05 else
                       "difference statistically significant at 0.05"),
    }

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "replace the unequal RF (4 configurations) and XGBoost (6 configurations) "
                   "searches with one equal-budget, versioned run",
        "dataset": "creditcard.csv; exact duplicate rows removed in the modelling copy",
        "reference_test_partition_used": False,
        "equal_budget": {
            "configurations_per_model": args.n_iter,
            "cv": f"StratifiedKFold({TUNING_FOLDS}, shuffle=True, random_state={TUNING_SEED})",
            "objective": "average_precision",
            "tuning_subsample_fraction_of_training_partition": TUNING_FRACTION,
            "tuning_rows": int(len(X_tune)),
            "tuning_frauds": int(y_tune.sum()),
            "identical_for_both_models": True,
        },
        "revalidation": {
            "splitter": "RepeatedStratifiedKFold",
            "n_splits": N_SPLITS,
            "n_repeats": N_REPEATS,
            "random_state": RANDOM_STATE,
            "folds_shared_across_models": True,
        },
        "results": best,
        "paired_comparison": comparison,
        "limitations": [
            "A randomised search of this size explores the space thinly; equal budget "
            "makes the comparison fair, not exhaustive.",
            "Tuning uses a 30% subsample, so the selected configuration may not be the "
            "best one for the full partition.",
            "Probabilities here are uncalibrated; calibration is a separate step.",
            "The reference test partition stays unused, and these results remain "
            "development data, not an independent final evaluation.",
        ],
        "outputs": [folds_path.relative_to(ROOT).as_posix(),
                    summary_path.relative_to(ROOT).as_posix()],
    }
    (REPORT_DIR / "equal_budget_tuning_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\n=== Equal-budget revalidation, mean over 15 folds ===")
    print(results.groupby("model")[
        ["pr_auc_average_precision", "roc_auc", "recall_at_0_5",
         "precision_at_0_5", "mcc_at_0_5", "fit_seconds"]
    ].mean().round(4).to_string())
    print(f"\nRF minus XGBoost on PR-AUC: {differences.mean():+.4f} "
          f"(corrected p = {p_value:.4f})")
    print(comparison["conclusion"])
    print(f"\nOutputs in {REPORT_DIR}")


if __name__ == "__main__":
    main()
