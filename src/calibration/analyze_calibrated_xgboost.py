"""Reanalyze the saved calibrated RF without retraining it."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, accuracy_score, brier_score_loss, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
MODEL_PATH = ROOT / "models" / "fraud_xgb_sigmoid_calibrated.joblib"
REPORT_PATH = ROOT / "reports" / "calibration" / "xgboost_calibration_uncertainty.json"
REPORT_DIR = ROOT / "reports" / "calibration"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def main() -> None:
    data = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X, y = data[FEATURES], data["Class"].astype(int)
    _, X_holdout, _, y_holdout = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    y_array = y_holdout.to_numpy()
    model = joblib.load(MODEL_PATH)
    probability = model.predict_proba(X_holdout)[:, 1]
    member_probability = np.vstack([member.predict_proba(X_holdout)[:, 1] for member in model.calibrated_classifiers_])
    uncertainty = np.clip(2.0 * member_probability.std(axis=0, ddof=0), 0.0, 1.0)
    pred = (probability >= 0.5).astype(int)

    # Fixed, rare-event-aware bins avoid quantile-bin collapse when probabilities tie.
    edges = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
    frame = pd.DataFrame({"y": y_array, "p": probability})
    frame["bin"] = pd.cut(frame["p"], bins=edges, include_lowest=True, right=True)
    reliability = frame.groupby("bin", observed=False).agg(
        count=("y", "size"), mean_probability=("p", "mean"), observed_rate=("y", "mean")
    ).reset_index()
    reliability = reliability[reliability["count"] > 0].copy()
    reliability["bin"] = reliability["bin"].astype(str)
    ece = float((reliability["count"] / len(frame) * (reliability["mean_probability"] - reliability["observed_rate"]).abs()).sum())
    reliability_path = REPORT_DIR / "xgboost_reliability_bins.csv"
    reliability.to_csv(reliability_path, index=False)
    fig, (ax_main, ax_zoom) = plt.subplots(1, 2, figsize=(12, 5))
    sizes = np.clip(np.sqrt(reliability["count"].to_numpy()) * 1.2, 18.0, 220.0)
    for axis in (ax_main, ax_zoom):
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax_main.scatter(reliability["mean_probability"], reliability["observed_rate"], s=sizes, label="Calibrated XGBoost")
    ax_main.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), xlabel="Mean predicted probability", ylabel="Observed fraud rate", title="Full probability range")
    ax_main.legend(loc="upper left")
    low = reliability[reliability["mean_probability"] <= 0.005]
    low_sizes = np.clip(np.sqrt(low["count"].to_numpy()) * 1.2, 25.0, 220.0)
    ax_zoom.scatter(low["mean_probability"], low["observed_rate"], s=low_sizes, color="tab:orange")
    ax_zoom.set(xlim=(-0.0001, 0.0055), ylim=(-0.03, 0.36), xlabel="Mean predicted probability", ylabel="Observed fraud rate", title="Low-risk range (zoom)")
    fig.suptitle("Sigmoid calibration (fixed rare-event bins; marker size ~ bin count)")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    reliability_png = REPORT_DIR / "xgboost_reliability.png"
    plt.savefig(reliability_png, dpi=150)
    plt.close()

    review_rows = []
    for requested in (0.05, 0.10, 0.20):
        count = int(np.ceil(requested * len(uncertainty)))
        indices = np.argsort(uncertainty)[-count:]
        review = np.zeros(len(uncertainty), dtype=bool)
        review[indices] = True
        confident = ~review
        reviewed_frauds = int(y_array[review].sum())
        review_rows.append({
            "requested_review_fraction": requested,
            "actual_review_fraction": float(review.mean()),
            "illustrative_uncertainty_cutoff_from_this_holdout": float(uncertainty[review].min()),
            "reviewed_count": int(review.sum()),
            "frauds_sent_to_review": reviewed_frauds,
            "legitimate_cases_sent_to_review": int(review.sum() - reviewed_frauds),
            "review_precision_fraud_rate": float(reviewed_frauds / max(1, review.sum())),
            "fraction_of_all_frauds_sent_to_review": float(reviewed_frauds / max(1, y_array.sum())),
            "frauds_left_outside_review": int(y_array[confident].sum()),
            "confident_coverage": float(confident.mean()),
            "confident_subset_precision_at_probability_0_5": float(precision_score(y_array[confident], pred[confident], zero_division=0)),
            "confident_subset_recall_at_probability_0_5": float(recall_score(y_array[confident], pred[confident], zero_division=0)),
            "confident_subset_accuracy": float(accuracy_score(y_array[confident], pred[confident])),
        })
    review_table = pd.DataFrame(review_rows)
    review_path = REPORT_DIR / "xgboost_review_coverage.csv"
    review_table.to_csv(review_path, index=False)

    metrics = {
        "holdout_fraud_prevalence": float(y_array.mean()),
        "average_precision": float(average_precision_score(y_array, probability)),
        "roc_auc": float(roc_auc_score(y_array, probability)),
        "brier_score_calibrated": float(brier_score_loss(y_array, probability)),
        "ece_fixed_rare_event_bins": ece,
        "calibration_nonempty_bin_count": int(len(reliability)),
        "precision_at_probability_0_5": float(precision_score(y_array, pred, zero_division=0)),
        "recall_at_probability_0_5": float(recall_score(y_array, pred, zero_division=0)),
        "f1_at_probability_0_5": float(f1_score(y_array, pred, zero_division=0)),
        "mcc_at_probability_0_5": float(matthews_corrcoef(y_array, pred)),
        "uncertainty_mean": float(uncertainty.mean()),
        "uncertainty_p50": float(np.quantile(uncertainty, 0.50)),
        "uncertainty_p90": float(np.quantile(uncertainty, 0.90)),
        "uncertainty_p99": float(np.quantile(uncertainty, 0.99)),
        "uncertainty_unique_values_rounded_8dp": int(np.unique(np.round(uncertainty, 8)).size),
    }
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report["metrics"] = metrics
    report["review_coverage_csv"] = str(review_path)
    report["reliability_bins_csv"] = str(reliability_path)
    report["reliability_plot"] = str(reliability_png)
    report["uncertainty_definition"] += " Empirical values were tied for many cases; the holdout percentile cutoffs are illustrative only and must not be used as production thresholds."
    report["limitations"].append("Rare-event reliability analysis uses fixed probability bins because quantile bins collapsed under many tied low probabilities.")
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("\nReview coverage:")
    print(review_table.to_string(index=False))
    print(f"\nUpdated: {REPORT_PATH}")


if __name__ == "__main__":
    main()
