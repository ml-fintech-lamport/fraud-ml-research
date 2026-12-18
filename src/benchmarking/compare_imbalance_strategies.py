"""Compare class-imbalance strategies for fraud detection, correctly and incorrectly.

Fraud is 0.17% of this dataset. The v1 pipeline handles that with class weights
(`class_weight="balanced"`, `scale_pos_weight`) and no resampling. This script tests
that decision against the alternatives instead of asserting it.

Strategies compared
-------------------
  none          no weighting, no resampling - the untouched reference
  class_weight  the current v1 choice
  under_0.10    RandomUnderSampler to a 1:10 minority ratio
  under_1.00    RandomUnderSampler to 1:1 - the naive "balance it" recipe
  smote_0.10    SMOTE to 1:10
  smote_1.00    SMOTE to 1:1
  smoteenn      hybrid: SMOTE to 1:10, then Edited Nearest Neighbours cleaning
  smotetomek    hybrid: SMOTE to 1:10, then Tomek-link cleaning

Where the resampling happens
----------------------------
The outer `StratifiedKFold` splits FIRST. Within each fold:

  1. a `StandardScaler` is fitted on the training fold only;
  2. the resampler is applied to that scaled training fold only;
  3. each model is fitted on the resampled training fold;
  4. the model is scored on the validation fold, which is scaled by the same scaler
     and is NEVER resampled.

So no synthetic fraud can be derived from a validation-fold fraud, and the validation
fold keeps the real 0.17% prevalence, which is what keeps metrics comparable across
strategies. The `validation_prevalence` column is written on every row so the property
is checkable from the output rather than taken on trust: within a fold it must be
identical for every correctly-resampled strategy, and `leakage_self_check` in the
metadata asserts exactly that.

Two design points worth stating, because both change the numbers:

  * **Scaling comes before resampling.** SMOTE and the hybrid cleaners rank neighbours
    by Euclidean distance. On raw columns `Amount` spans thousands while `V1`-`V28` are
    near-unit scale, so unscaled SMOTE would interpolate almost entirely along `Amount`.
    Tree splits are invariant to an affine per-feature transform, so scaling costs
    Random Forest and XGBoost nothing.
  * **Resampling is computed once per fold and strategy, then reused by all three
    models.** A resampler depends on the training fold and the seed, not on the
    estimator, so recomputing it per model would only cost time - and the hybrids are
    expensive enough that it would triple the runtime.

The leakage variant
-------------------
`--with-leaky-demo` adds `LEAKY_smote_before_split`, which resamples the WHOLE dataset
before splitting - the common mistake. Synthetic frauds interpolated from a fraud then
land in both the training and the validation fold, so the model is scored partly on
points derived from what it was trained on. It is reported alongside the correct
protocols to quantify the inflation, and it must never be read as a usable result.

What is measured, and why calibration is in the table
----------------------------------------------------
PR-AUC is the primary metric, as elsewhere in the project. But this service returns a
calibrated probability and an uncertainty score, and the risk service routes on them.
A strategy that lifts PR-AUC while wrecking the probability scale is not a win here.
`mean_predicted_probability` against `validation_prevalence` makes that visible:
their ratio is reported as `probability_inflation_x`, and 1.0 is the target.

Run from the repository root:

    python src/benchmarking/compare_imbalance_strategies.py
    python src/benchmarking/compare_imbalance_strategies.py --with-leaky-demo
    python src/benchmarking/compare_imbalance_strategies.py --skip-hybrids   # much faster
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
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import (
    EditedNearestNeighbours,
    RandomUnderSampler,
    TomekLinks,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
REPORT_DIR = ROOT / "reports" / "benchmarks" / "imbalance_strategies"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
THRESHOLD = 0.50
N_JOBS = 4

CORE_STRATEGIES = ["none", "class_weight", "under_0.10", "under_1.00",
                   "smote_0.10", "smote_1.00"]
HYBRID_STRATEGIES = ["smoteenn", "smotetomek"]
MODELS = ["logistic_regression", "random_forest", "xgboost"]


def make_sampler(strategy: str, seed: int):
    """Return the resampler for a strategy, or None when the strategy resamples nothing."""
    if strategy == "under_0.10":
        return RandomUnderSampler(sampling_strategy=0.10, random_state=seed)
    if strategy == "under_1.00":
        return RandomUnderSampler(sampling_strategy=1.00, random_state=seed)
    if strategy == "smote_0.10":
        return SMOTE(sampling_strategy=0.10, k_neighbors=5, random_state=seed)
    if strategy == "smote_1.00":
        return SMOTE(sampling_strategy=1.00, k_neighbors=5, random_state=seed)
    # The cleaning half of a hybrid runs a nearest-neighbour scan over the whole
    # majority class, which dominates the runtime here; n_jobs parallelises it.
    if strategy == "smoteenn":
        return SMOTEENN(
            sampling_strategy=0.10, random_state=seed,
            enn=EditedNearestNeighbours(sampling_strategy="all", n_neighbors=3, n_jobs=N_JOBS),
            n_jobs=N_JOBS,
        )
    if strategy == "smotetomek":
        return SMOTETomek(
            sampling_strategy=0.10, random_state=seed,
            tomek=TomekLinks(sampling_strategy="all", n_jobs=N_JOBS),
            n_jobs=N_JOBS,
        )
    return None


def make_estimator(model: str, weighted: bool, seed: int, imbalance_ratio: float):
    """Same configurations as the five-model benchmark, with weighting switchable off."""
    if model == "logistic_regression":
        return LogisticRegression(
            class_weight="balanced" if weighted else None,
            max_iter=2000, random_state=seed,
        )
    if model == "random_forest":
        return RandomForestClassifier(
            n_estimators=40, max_depth=14, min_samples_leaf=3, max_samples=0.35,
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=4, random_state=seed,
        )
    return XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        n_estimators=200, learning_rate=0.05, max_depth=4, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        scale_pos_weight=imbalance_ratio if weighted else 1.0,
        n_jobs=4, random_state=seed, verbosity=0,
    )


def resample_training_fold(strategy: str, X_fit_scaled: np.ndarray, y_fit: pd.Series,
                           seed: int) -> tuple[np.ndarray, pd.Series, float]:
    """Resample one training fold. Model-independent, so it is computed once and reused.

    Features are standardised BEFORE resampling, with a scaler fitted on this training
    fold only. SMOTE and the hybrid cleaners rank neighbours by Euclidean distance, so
    on raw columns `Amount` would dominate `V1`-`V28` and the synthetic frauds would be
    placed along the wrong axis. Standardising first is what makes the distance metric
    meaningful. Tree splits are unaffected by an affine per-feature transform, so this
    changes nothing for Random Forest and XGBoost beyond the resampling itself.
    """
    sampler = make_sampler(strategy, seed)
    if sampler is None:
        return X_fit_scaled, y_fit, 0.0
    started = time.perf_counter()
    X_resampled, y_resampled = sampler.fit_resample(X_fit_scaled, y_fit)
    return X_resampled, pd.Series(np.asarray(y_resampled)), time.perf_counter() - started


def score_fold(model: str, strategy: str, seed: int, imbalance_ratio: float,
               X_resampled, y_resampled, X_valid_scaled, y_valid) -> dict:
    """Fit one model on an already-resampled training fold and score the real fold."""
    estimator = make_estimator(model, strategy == "class_weight", seed, imbalance_ratio)
    started = time.perf_counter()
    estimator.fit(X_resampled, y_resampled)
    probabilities = estimator.predict_proba(X_valid_scaled)[:, 1]
    fit_seconds = time.perf_counter() - started
    predictions = (probabilities >= THRESHOLD).astype(int)
    return {
        "rows_after_resampling": int(len(y_resampled)),
        "frauds_after_resampling": int(np.sum(y_resampled)),
        "pr_auc_average_precision": float(average_precision_score(y_valid, probabilities)),
        "roc_auc": float(roc_auc_score(y_valid, probabilities)),
        "brier_score": float(brier_score_loss(y_valid, probabilities)),
        "mean_predicted_probability": float(probabilities.mean()),
        "validation_prevalence": float(np.mean(y_valid)),
        "recall_at_0_5": float(recall_score(y_valid, predictions, zero_division=0)),
        "precision_at_0_5": float(precision_score(y_valid, predictions, zero_division=0)),
        "f1_at_0_5": float(f1_score(y_valid, predictions, zero_division=0)),
        "mcc_at_0_5": float(matthews_corrcoef(y_valid, predictions)),
        "fit_seconds": round(fit_seconds, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-leaky-demo", action="store_true",
                        help="add the resample-before-split variant to quantify its inflation")
    parser.add_argument("--skip-hybrids", action="store_true",
                        help="drop SMOTEENN and SMOTETomek, which dominate the runtime")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH).drop_duplicates()
    X_all, y_all = data[FEATURES], data[TARGET].astype(int)
    # Same fixed reference holdout as the main benchmark; it stays out of this comparison.
    X, _, y, _ = train_test_split(
        X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_all
    )
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    print(f"training partition: {len(X)} rows, {int(y.sum())} frauds, "
          f"prevalence {y.mean():.6f}", flush=True)

    strategies = list(CORE_STRATEGIES)
    if not args.skip_hybrids:
        strategies += HYBRID_STRATEGIES

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    splits = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(X, y))

    for fold_number, (fit_idx, valid_idx) in enumerate(splits):
        X_fit, X_valid = X.iloc[fit_idx], X.iloc[valid_idx]
        y_fit, y_valid = y.iloc[fit_idx], y.iloc[valid_idx]
        imbalance_ratio = float((y_fit == 0).sum() / (y_fit == 1).sum())
        seed = RANDOM_STATE + fold_number

        # Scaler fitted on the training fold only, then reused for every strategy.
        scaler = StandardScaler().fit(X_fit)
        X_fit_scaled = scaler.transform(X_fit)
        X_valid_scaled = scaler.transform(X_valid)

        for strategy in strategies:
            try:
                X_resampled, y_resampled, resample_seconds = resample_training_fold(
                    strategy, X_fit_scaled, y_fit, seed
                )
            except Exception as exc:
                print(f"  fold {fold_number} {strategy:<13} RESAMPLING FAILED "
                      f"{type(exc).__name__}: {exc}", flush=True)
                continue
            if resample_seconds:
                print(f"  fold {fold_number} {strategy:<13} resampled in "
                      f"{resample_seconds:.0f}s -> {len(y_resampled)} rows, "
                      f"{int(np.sum(y_resampled))} frauds", flush=True)

            for model in MODELS:
                try:
                    metrics = score_fold(model, strategy, seed, imbalance_ratio,
                                         X_resampled, y_resampled, X_valid_scaled, y_valid)
                except Exception as exc:
                    print(f"  fold {fold_number} {strategy:<13} {model:<20} "
                          f"FAILED {type(exc).__name__}: {exc}", flush=True)
                    continue
                records.append({"fold": fold_number, "strategy": strategy, "model": model,
                                "resampled_before_split": False,
                                "resample_seconds": round(resample_seconds, 1), **metrics})
                print(f"  fold {fold_number} {strategy:<13} {model:<20} "
                      f"PR-AUC={metrics['pr_auc_average_precision']:.4f} "
                      f"Brier={metrics['brier_score']:.2e} "
                      f"mean_p={metrics['mean_predicted_probability']:.4f} "
                      f"recall={metrics['recall_at_0_5']:.3f} "
                      f"({metrics['fit_seconds']}s)", flush=True)

        # Save after each fold so a long hybrid sweep can be inspected while it runs.
        pd.DataFrame(records).to_csv(REPORT_DIR / "imbalance_strategy_folds.csv", index=False)

    # ---- deliberately incorrect variant, for contrast only ----
    if args.with_leaky_demo:
        print("\n== LEAKY variant: SMOTE applied to the whole partition BEFORE splitting ==")
        print("   Reported only to quantify the inflation. Never a usable result.", flush=True)
        X_leaky, y_leaky = SMOTE(
            sampling_strategy=1.00, k_neighbors=5, random_state=RANDOM_STATE
        ).fit_resample(X, y)
        X_leaky = pd.DataFrame(X_leaky, columns=FEATURES).reset_index(drop=True)
        y_leaky = pd.Series(y_leaky).reset_index(drop=True)
        leaky_splits = list(
            StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
            .split(X_leaky, y_leaky)
        )[:3]
        for fold_number, (fit_idx, valid_idx) in enumerate(leaky_splits):
            X_fit, X_valid = X_leaky.iloc[fit_idx], X_leaky.iloc[valid_idx]
            y_fit, y_valid = y_leaky.iloc[fit_idx], y_leaky.iloc[valid_idx]
            ratio = float((y_fit == 0).sum() / (y_fit == 1).sum())
            scaler = StandardScaler().fit(X_fit)
            for model in MODELS:
                metrics = score_fold(model, "none", RANDOM_STATE + fold_number, ratio,
                                     scaler.transform(X_fit), y_fit,
                                     scaler.transform(X_valid), y_valid)
                records.append({"fold": fold_number, "strategy": "LEAKY_smote_before_split",
                                "model": model, "resampled_before_split": True,
                                "resample_seconds": 0.0, **metrics})
                print(f"  fold {fold_number} LEAKY         {model:<20} "
                      f"PR-AUC={metrics['pr_auc_average_precision']:.4f} "
                      f"recall={metrics['recall_at_0_5']:.3f} "
                      f"(validation prevalence is now "
                      f"{metrics['validation_prevalence']:.4f}, not {y.mean():.5f})",
                      flush=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(records)
    folds_path = REPORT_DIR / "imbalance_strategy_folds.csv"
    results.to_csv(folds_path, index=False)

    summary = results.groupby(["model", "strategy"], as_index=False).agg(
        pr_auc_mean=("pr_auc_average_precision", "mean"),
        pr_auc_std=("pr_auc_average_precision", "std"),
        roc_auc_mean=("roc_auc", "mean"),
        brier_mean=("brier_score", "mean"),
        mean_predicted_probability=("mean_predicted_probability", "mean"),
        validation_prevalence=("validation_prevalence", "mean"),
        recall_mean=("recall_at_0_5", "mean"),
        precision_mean=("precision_at_0_5", "mean"),
        f1_mean=("f1_at_0_5", "mean"),
        mcc_mean=("mcc_at_0_5", "mean"),
        fit_seconds_mean=("fit_seconds", "mean"),
        folds=("fold", "count"),
    )
    summary["probability_inflation_x"] = (
        summary.mean_predicted_probability / summary.validation_prevalence
    )
    summary_path = REPORT_DIR / "imbalance_strategy_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Leakage self-check: within a fold, every correct strategy must see the same
    # validation prevalence. If this fails, resampling reached the validation fold.
    correct = results[~results.resampled_before_split]
    spread = correct.groupby("fold").validation_prevalence.nunique()
    leakage_check_passed = bool((spread == 1).all())

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "creditcard.csv; exact duplicate rows removed in the modelling copy",
        "evaluation_data": "80% reference training partition only; reference test partition untouched",
        "features": FEATURES,
        "target": TARGET,
        "cv": {"splitter": "StratifiedKFold", "n_splits": N_SPLITS,
               "shuffle": True, "random_state": RANDOM_STATE},
        "strategies": strategies + (["LEAKY_smote_before_split"] if args.with_leaky_demo else []),
        "resampling_location": (
            "StandardScaler and the resampler are both fitted on the training fold "
            "only, inside the fold loop; the validation fold is scaled by that same "
            "scaler and is never resampled, so it keeps the real fraud prevalence. "
            "Scaling precedes resampling so that SMOTE's Euclidean neighbour search is "
            "not dominated by Amount."
        ),
        "leakage_self_check": {
            "rule": "within each fold, all correctly-resampled strategies must report "
                    "an identical validation_prevalence",
            "passed": leakage_check_passed,
            "validation_prevalence_by_fold": correct.groupby("fold")
                .validation_prevalence.first().round(6).to_dict(),
        },
        "primary_metric": "pr_auc_average_precision",
        "calibration_note": (
            "probability_inflation_x is mean predicted probability divided by the real "
            "validation prevalence. 1.0 is correct. Resampling and class weighting both "
            "raise it, because they change the base rate the model is fitted to."
        ),
        "limitations": [
            "Single 5-fold run, not the 5x3 repeated protocol; treat small PR-AUC gaps as noise.",
            "Model configurations are the benchmark defaults; a strategy and a "
            "hyperparameter set interact, so the ranking could change after retuning.",
            "SMOTE interpolates between minority neighbours. In this dataset the median "
            "distance from a fraud to its nearest fraud is larger than between legitimate "
            "rows, so interpolation can place synthetic frauds where no real fraud lives.",
            "The LEAKY variant is a contrast, not a result; its validation folds contain "
            "synthetic rows derived from their own training rows.",
        ],
        "outputs": [folds_path.relative_to(ROOT).as_posix(),
                    summary_path.relative_to(ROOT).as_posix()],
    }
    metadata_path = REPORT_DIR / "imbalance_strategy_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    pd.set_option("display.width", 220)
    print("\n\nMean PR-AUC by model and strategy:")
    print(summary.pivot(index="strategy", columns="model",
                        values="pr_auc_mean").round(4).to_string())
    print("\nProbability inflation (mean predicted probability / real prevalence; 1.0 is correct):")
    print(summary.pivot(index="strategy", columns="model",
                        values="probability_inflation_x").round(1).to_string())
    print(f"\nLeakage self-check passed: {leakage_check_passed}")
    print(f"Fold results: {folds_path}")
    print(f"Summary: {summary_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
