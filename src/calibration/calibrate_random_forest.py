"""Fit a sigmoid-calibrated RF and measure ensemble disagreement uncertainty."""
from __future__ import annotations
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, accuracy_score, brier_score_loss, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
REPORT_DIR = ROOT / "reports" / "calibration"
MODEL_DIR = ROOT / "models"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
RANDOM_STATE = 42


def ece_from_quantile_bins(y_true: np.ndarray, probability: np.ndarray, bins: int = 10):
    frame = pd.DataFrame({"y": y_true, "p": probability})
    frame["bin"] = pd.qcut(frame["p"], q=bins, duplicates="drop")
    table = frame.groupby("bin", observed=True).agg(
        count=("y", "size"), mean_probability=("p", "mean"), observed_rate=("y", "mean")
    ).reset_index(drop=True)
    ece = float((table["count"] / len(frame) * (table["mean_probability"] - table["observed_rate"]).abs()).sum())
    return ece, table


def main() -> None:
    data = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X, y = data[FEATURES], data["Class"].astype(int)
    X_train, X_reference, y_train, y_reference = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    base = RandomForestClassifier(
        n_estimators=80,
        max_depth=16,
        min_samples_leaf=3,
        max_features=0.7,
        max_samples=0.35,
        class_weight="balanced_subsample",
        n_jobs=4,
        random_state=2027,
    )
    calibration_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=2027)
    calibrated = CalibratedClassifierCV(
        estimator=base,
        method="sigmoid",
        cv=calibration_cv,
        ensemble=True,
    )
    started = time.perf_counter()
    calibrated.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started

    probability = calibrated.predict_proba(X_reference)[:, 1]
    member_probability = np.vstack([
        member.predict_proba(X_reference)[:, 1]
        for member in calibrated.calibrated_classifiers_
    ])
    # Three calibrated fold models form the ensemble. 2*SD maps the maximum
    # possible probability SD (0.5) to 1.0. This is disagreement, not error risk.
    uncertainty = np.clip(2.0 * member_probability.std(axis=0, ddof=0), 0.0, 1.0)
    prediction = (probability >= 0.5).astype(int)

    ece, reliability = ece_from_quantile_bins(y_reference.to_numpy(), probability)
    reliability_path = REPORT_DIR / "rf_reliability_bins.csv"
    reliability.to_csv(reliability_path, index=False)
    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    plt.plot(reliability["mean_probability"], reliability["observed_rate"], marker="o", label="Sigmoid-calibrated RF")
    plt.xlabel("Mean predicted fraud probability")
    plt.ylabel("Observed fraud rate")
    plt.title("Reliability diagram (quantile bins)")
    plt.legend()
    plt.tight_layout()
    reliability_png = REPORT_DIR / "rf_reliability.png"
    plt.savefig(reliability_png, dpi=150)
    plt.close()

    threshold_rows = []
    y_array = y_reference.to_numpy()
    for review_fraction in (0.05, 0.10, 0.20):
        review_count = max(1, int(np.ceil(review_fraction * len(uncertainty))))
        review_indices = np.argsort(uncertainty)[-review_count:]
        review_mask = np.zeros(len(uncertainty), dtype=bool)
        review_mask[review_indices] = True
        confident = ~review_mask
        pred_confident = prediction[confident]
        y_confident = y_array[confident]
        threshold_rows.append({
            "requested_review_fraction": review_fraction,
            "actual_review_fraction": float(review_mask.mean()),
            "uncertainty_cutoff": float(uncertainty[review_mask].min()),
            "reviewed_count": int(review_mask.sum()),
            "frauds_sent_to_review": int(y_array[review_mask].sum()),
            "fraction_of_all_frauds_sent_to_review": float(y_array[review_mask].sum() / max(1, y_array.sum())),
            "confident_coverage": float(confident.mean()),
            "confident_subset_precision_at_0_5": float(precision_score(y_confident, pred_confident, zero_division=0)),
            "confident_subset_recall_at_0_5": float(recall_score(y_confident, pred_confident, zero_division=0)),
            "confident_subset_f1_at_0_5": float(f1_score(y_confident, pred_confident, zero_division=0)),
            "confident_subset_accuracy": float(accuracy_score(y_confident, pred_confident)),
        })
    review_table = pd.DataFrame(threshold_rows)
    review_path = REPORT_DIR / "rf_review_coverage.csv"
    review_table.to_csv(review_path, index=False)

    metrics = {
        "average_precision": float(average_precision_score(y_reference, probability)),
        "roc_auc": float(roc_auc_score(y_reference, probability)),
        "brier_score_calibrated": float(brier_score_loss(y_reference, probability)),
        "ece_quantile_10_bins": ece,
        "precision_at_probability_0_5": float(precision_score(y_reference, prediction, zero_division=0)),
        "recall_at_probability_0_5": float(recall_score(y_reference, prediction, zero_division=0)),
        "f1_at_probability_0_5": float(f1_score(y_reference, prediction, zero_division=0)),
        "mcc_at_probability_0_5": float(matthews_corrcoef(y_reference, prediction)),
        "uncertainty_mean": float(uncertainty.mean()),
        "uncertainty_p50": float(np.quantile(uncertainty, 0.50)),
        "uncertainty_p90": float(np.quantile(uncertainty, 0.90)),
        "uncertainty_p99": float(np.quantile(uncertainty, 0.99)),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "fraud_rf_sigmoid_calibrated.joblib"
    joblib.dump(calibrated, model_path)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "RandomForest tuned candidate + sigmoid CalibratedClassifierCV (3-fold ensemble)",
        "base_model_params": {
            "n_estimators": 80, "max_depth": 16, "min_samples_leaf": 3,
            "max_features": 0.7, "max_samples": 0.35,
            "class_weight": "balanced_subsample",
        },
        "training": {"rows": len(X_train), "frauds": int(y_train.sum()), "calibration_method": "sigmoid", "cv_folds": 3, "fit_seconds": fit_seconds},
        "reference_holdout": {"rows": len(X_reference), "frauds": int(y_reference.sum()), "note": "Not used to fit or calibrate. It was previously inspected for the Logistic Regression baseline, so treat this as diagnostic rather than a pristine final test."},
        "probability_definition": "Mean calibrated probability from the three calibrated fold models.",
        "uncertainty_definition": "2 * population standard deviation of the three calibrated fold-model probabilities, clipped to [0,1]; ensemble disagreement proxy, not a probability of error or a guaranteed confidence interval.",
        "threshold_note": "Probability threshold 0.5 is shown only for descriptive metrics; no business threshold selected.",
        "metrics": metrics,
        "model_artifact": str(model_path),
        "reliability_bins_csv": str(reliability_path),
        "reliability_plot": str(reliability_png),
        "review_coverage_csv": str(review_path),
        "limitations": [
            "This is a provisional RF candidate pending statistical comparison by the data-science teammate.",
            "The holdout has been inspected for an earlier baseline; reserve a new untouched final evaluation before final claims if strict independence is required.",
            "The disagreement score captures variation among three calibrated fold models, not out-of-distribution detection.",
            "The review fractions are scenario analysis only, not chosen operational thresholds.",
        ],
    }
    report_path = REPORT_DIR / "rf_calibration_uncertainty.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("\nReview coverage scenarios:")
    print(review_table.to_string(index=False))
    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    main()

