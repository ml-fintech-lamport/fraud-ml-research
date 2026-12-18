"""Calibrate both equal-budget finalists and compare their probability quality.

This closes the open condition on the champion decision. Criteria 3 (calibration) and 5
(uncertainty usability) in `reports/model_selection/champion_decision.md` still rested on
the *earlier* calibrated artifacts, which came from unequal tuning budgets. This script
calibrates the configurations selected by `tune_finalists_equal_budget.py` and remeasures
both criteria, so the champion either stands on equal-budget evidence or is overturned.

It is also the calibration half of task 4 (uncertainty quantification), applied to the
configurations that would actually ship.

Two calibration methods are compared rather than assumed:

  sigmoid   Platt scaling - two parameters, so it survives few positives. The project's
            existing artifacts use it.
  isotonic  non-parametric and strictly more flexible, but it needs enough positives per
            bin. With 378 frauds in the training partition it may overfit, which is a
            claim worth testing instead of repeating.

Reported per candidate and method:

  * ranking quality that calibration must not damage - average precision, ROC-AUC;
  * probability quality - Brier, and ECE over fixed rare-event bins;
  * threshold-0.5 behaviour - precision, recall, F1, MCC;
  * uncertainty resolution - how many distinct disagreement values the ensemble produces
    and, more tellingly, what share of rows are tied with at least one other row. A tied
    score cannot order a human-review queue, so this is the number that decides whether
    the disagreement proxy is usable at all.

The reference holdout is used for evaluation only, never to fit or calibrate. It has
been inspected before, so these figures stay diagnostic, not an independent final test.

Run from the repository root, after tune_finalists_equal_budget.py:

    python src/calibration/calibrate_equal_budget_finalists.py
"""
from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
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
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
TUNING_METADATA = ROOT / "reports/benchmarks/equal_budget_tuning/equal_budget_tuning_metadata.json"
REPORT_DIR = ROOT / "reports" / "calibration"
MODEL_DIR = ROOT / "models"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
RANDOM_STATE = 42
TUNING_SEED = 2027
TEST_SIZE = 0.20
CALIBRATION_FOLDS = 3
THRESHOLD = 0.50
N_JOBS = 4

# Fixed bins, not quantile bins: at this prevalence almost every row sits below 0.01,
# so quantile bins collapse onto tied probabilities and ECE becomes meaningless.
ECE_BINS = np.array([0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, int, pd.DataFrame]:
    """Weighted mean |observed - predicted| over fixed probability bins."""
    index = np.digitize(probabilities, ECE_BINS[1:-1], right=True)
    rows, total_error = [], 0.0
    for b in range(len(ECE_BINS) - 1):
        mask = index == b
        count = int(mask.sum())
        if count == 0:
            continue
        predicted = float(probabilities[mask].mean())
        observed = float(y_true[mask].mean())
        total_error += count * abs(observed - predicted)
        rows.append({
            "bin_lower": float(ECE_BINS[b]), "bin_upper": float(ECE_BINS[b + 1]),
            "count": count, "mean_predicted": predicted,
            "observed_fraud_rate": observed, "frauds": int(y_true[mask].sum()),
        })
    return total_error / len(y_true), len(rows), pd.DataFrame(rows)


def uncertainty_resolution(uncertainty: np.ndarray) -> dict:
    """Describe how usable a disagreement score is for ordering a review queue.

    Ties are reported at TWO precisions on purpose. Rounding to 8 decimals answers "are
    these values meaningfully different?", full float64 answers "can argsort separate
    them at all?" - and they disagree sharply here, because the scores cluster around
    1e-4 and differ in their seventh significant figure. An earlier version of this
    function reported only the rounded figure, which made the score look unusable as a
    ranking when it is merely uninformative as one. The relative gap below is the
    honest summary: see reports/uncertainty/conformal_review_routing_findings.md.
    """
    values_raw, counts_raw = np.unique(uncertainty, return_counts=True)
    rounded = np.round(uncertainty, 8)
    _, counts = np.unique(rounded, return_counts=True)
    tied_rows = int(counts[counts > 1].sum())
    positive = np.sort(values_raw[values_raw > 0])
    relative_gap = (float(np.median(np.diff(positive) / positive[:-1]))
                    if len(positive) > 1 else float("nan"))
    return {
        "distinct_values_rounded_8dp": int(len(counts)),
        "distinct_values_full_precision": int(len(values_raw)),
        "rows": int(len(uncertainty)),
        "share_of_rows_tied_rounded_8dp": round(tied_rows / len(uncertainty), 4),
        "share_of_rows_tied_full_precision": round(
            float(counts_raw[counts_raw > 1].sum() / len(uncertainty)), 4),
        "median_relative_gap_between_distinct_values": relative_gap,
        "largest_tied_group": int(counts.max()),
        "mean": float(uncertainty.mean()),
        "p50": float(np.quantile(uncertainty, 0.50)),
        "p90": float(np.quantile(uncertainty, 0.90)),
        "p99": float(np.quantile(uncertainty, 0.99)),
        "p50_equals_p90": bool(
            np.isclose(np.quantile(uncertainty, 0.50), np.quantile(uncertainty, 0.90))
        ),
    }


def build_base(model: str, params: dict, imbalance_ratio: float):
    if model == "random_forest":
        return RandomForestClassifier(
            class_weight="balanced_subsample", n_jobs=N_JOBS,
            random_state=TUNING_SEED, **params
        )
    return XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        scale_pos_weight=imbalance_ratio, n_jobs=N_JOBS, random_state=TUNING_SEED,
        verbosity=0, **params
    )


def main() -> None:
    warnings.filterwarnings("ignore")
    if not TUNING_METADATA.exists():
        raise FileNotFoundError(
            f"{TUNING_METADATA} is missing; run src/benchmarking/tune_finalists_equal_budget.py first"
        )
    tuning = json.loads(TUNING_METADATA.read_text(encoding="utf-8"))
    best = {m: tuning["results"][m]["best_params"] for m in ("random_forest", "xgboost")}

    data = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X, y = data[FEATURES], data[TARGET].astype(int)
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    imbalance_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    y_holdout_array = y_holdout.to_numpy()
    print(f"training {len(X_train)} rows / {int(y_train.sum())} frauds; "
          f"holdout {len(X_holdout)} rows / {int(y_holdout.sum())} frauds\n", flush=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    for model in ("random_forest", "xgboost"):
        for method in ("sigmoid", "isotonic"):
            key = f"{model}__{method}"
            calibrated = CalibratedClassifierCV(
                estimator=build_base(model, best[model], imbalance_ratio),
                method=method,
                cv=StratifiedKFold(CALIBRATION_FOLDS, shuffle=True, random_state=TUNING_SEED),
                ensemble=True,
            )
            started = time.perf_counter()
            calibrated.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - started

            probabilities = calibrated.predict_proba(X_holdout)[:, 1]
            member = np.vstack([
                m.predict_proba(X_holdout)[:, 1] for m in calibrated.calibrated_classifiers_
            ])
            uncertainty = np.clip(2 * member.std(axis=0), 0, 1)
            predictions = (probabilities >= THRESHOLD).astype(int)
            ece, nonempty_bins, bins_frame = expected_calibration_error(
                y_holdout_array, probabilities
            )
            bins_frame.to_csv(
                REPORT_DIR / f"equal_budget_{model}_{method}_reliability_bins.csv", index=False
            )

            results[key] = {
                "model": model,
                "calibration_method": method,
                "base_params": best[model],
                "fit_seconds": round(fit_seconds, 1),
                "average_precision": float(average_precision_score(y_holdout, probabilities)),
                "roc_auc": float(roc_auc_score(y_holdout, probabilities)),
                "brier_score": float(brier_score_loss(y_holdout, probabilities)),
                "ece_fixed_rare_event_bins": float(ece),
                "nonempty_reliability_bins": nonempty_bins,
                "mean_predicted_probability": float(probabilities.mean()),
                "holdout_prevalence": float(y_holdout.mean()),
                "probability_inflation_x": float(probabilities.mean() / y_holdout.mean()),
                "precision_at_0_5": float(precision_score(y_holdout, predictions, zero_division=0)),
                "recall_at_0_5": float(recall_score(y_holdout, predictions, zero_division=0)),
                "f1_at_0_5": float(f1_score(y_holdout, predictions, zero_division=0)),
                "mcc_at_0_5": float(matthews_corrcoef(y_holdout, predictions)),
                "uncertainty_resolution": uncertainty_resolution(uncertainty),
            }
            artifact = MODEL_DIR / f"fraud_{model}_equal_budget_{method}_calibrated.joblib"
            joblib.dump(calibrated, artifact)
            results[key]["model_artifact"] = artifact.relative_to(ROOT).as_posix()

            r = results[key]
            print(f"{key:<32} AP={r['average_precision']:.4f}  Brier={r['brier_score']:.3e}  "
                  f"ECE={r['ece_fixed_rare_event_bins']:.3e}  "
                  f"infl={r['probability_inflation_x']:.2f}x  "
                  f"MCC={r['mcc_at_0_5']:.4f}  rec={r['recall_at_0_5']:.4f}  "
                  f"tied={r['uncertainty_resolution']['share_of_rows_tied_rounded_8dp']:.1%}  "
                  f"({fit_seconds:.0f}s)", flush=True)

    table = pd.DataFrame([
        {
            "candidate": k,
            "average_precision": v["average_precision"],
            "roc_auc": v["roc_auc"],
            "brier_score": v["brier_score"],
            "ece": v["ece_fixed_rare_event_bins"],
            "probability_inflation_x": v["probability_inflation_x"],
            "precision_at_0_5": v["precision_at_0_5"],
            "recall_at_0_5": v["recall_at_0_5"],
            "f1_at_0_5": v["f1_at_0_5"],
            "mcc_at_0_5": v["mcc_at_0_5"],
            "uncertainty_distinct_values": v["uncertainty_resolution"]["distinct_values_rounded_8dp"],
            "uncertainty_share_tied_8dp": v["uncertainty_resolution"]["share_of_rows_tied_with_another"],
            "uncertainty_p50_equals_p90": v["uncertainty_resolution"]["p50_equals_p90"],
            "fit_seconds": v["fit_seconds"],
        }
        for k, v in results.items()
    ])
    table_path = REPORT_DIR / "equal_budget_calibration_comparison.csv"
    table.to_csv(table_path, index=False)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "settle criteria 3 and 5 of the champion decision on equal-budget "
                   "configurations, and provide the calibration component of task 4",
        "configurations_from": TUNING_METADATA.relative_to(ROOT).as_posix(),
        "training": {"rows": int(len(X_train)), "frauds": int(y_train.sum()),
                     "calibration_cv_folds": CALIBRATION_FOLDS, "ensemble": True},
        "reference_holdout": {
            "rows": int(len(X_holdout)), "frauds": int(y_holdout.sum()),
            "note": "Evaluation only; never used to fit or calibrate. Previously inspected "
                    "for earlier baselines, so diagnostic rather than an independent final test.",
        },
        "ece_definition": "Weighted mean |observed - predicted| over the fixed bins "
                          f"{ECE_BINS.tolist()}. Fixed rather than quantile bins because at "
                          "this prevalence quantile bins collapse onto tied probabilities.",
        "uncertainty_definition": "clip(2 * population standard deviation of the three "
                                  "calibrated fold-model probabilities, 0, 1). A disagreement "
                                  "proxy, not a probability of error and not a confidence interval.",
        "candidates": results,
        "limitations": [
            "Single holdout, so these figures carry no confidence interval; differences "
            "smaller than a few percent should not be read as real.",
            "The holdout has been inspected before and is not an independent final test.",
            "Threshold 0.5 is descriptive; the business threshold is decided elsewhere.",
            "Isotonic calibration is included to test, not to endorse: with 378 training "
            "frauds it has few positives per bin and can overfit.",
            "A tied disagreement score is a limitation of the method itself, not of a "
            "particular model; conformal prediction is the recommended replacement.",
        ],
        "outputs": [table_path.relative_to(ROOT).as_posix()],
    }
    report_path = REPORT_DIR / "equal_budget_calibration_uncertainty.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    pd.set_option("display.width", 250)
    print("\n=== Comparison ===")
    print(table.round(5).to_string(index=False))
    print(f"\nReport: {report_path}")
    print(f"Table: {table_path}")


if __name__ == "__main__":
    main()
