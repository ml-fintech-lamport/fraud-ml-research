"""Create nested-CV calibrated score curves for RF and XGBoost.

This is sensitivity analysis only. It does not choose or deploy a production
threshold because false-alert and review-capacity limits are not yet defined.
"""

# SUPERSEDED - read this before trusting or re-running the outputs.
#
# The MODELS below are the NOVEMBER configurations. The champion declared in
# reports/model_selection/champion_decision.md is the equal-budget configuration, so
# everything this script writes into reports/threshold_analysis/ describes a model the
# team is not deploying. Those reports carry a banner saying so.
#
# The review queue here is also filled by the disagreement score:
#     review_idx = np.argsort(-uncertainty, kind="stable")[:review_n]
# which routes by rank rather than by any statement about the transaction. The
# replacement is src/uncertainty/conformal_review_routing.py, which routes by the
# Mondrian conformal rule on CHAMPION out-of-fold predictions and, at equal review
# capacity and equal fraud capture, costs about 50x fewer automatic false alerts.
#
# To retire this script properly rather than just flagging it, point MODELS at the
# equal-budget parameters in
# reports/benchmarks/equal_budget_tuning/equal_budget_tuning_metadata.json and re-run;
# the published outputs would then need regenerating as a set.

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "creditcard.csv"
OUT = ROOT / "reports" / "threshold_analysis"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
SEED = 42
TEST_SIZE = 0.20
OUTER_FOLDS = 5
OUTER_REPEATS = 3
INNER_FOLDS = 2
REVIEW_CAPACITIES = (0.01, 0.02, 0.05, 0.10)


def candidate_estimators(seed: int, y_fit: pd.Series):
    neg_pos_ratio = float((y_fit == 0).sum() / (y_fit == 1).sum())
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=80,
            max_depth=16,
            min_samples_leaf=3,
            max_features=0.7,
            max_samples=0.35,
            class_weight="balanced_subsample",
            n_jobs=4,
            random_state=seed,
        ),
        "xgboost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=250,
            learning_rate=0.1,
            max_depth=3,
            min_child_weight=10,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            scale_pos_weight=neg_pos_ratio,
            n_jobs=4,
            random_state=seed,
            verbosity=0,
        ),
    }


def metric_row(y: np.ndarray, probability: np.ndarray, uncertainty: np.ndarray,
               threshold: float, review_capacity: float) -> dict:
    n = len(y)
    review_n = int(np.ceil(review_capacity * n)) if review_capacity else 0
    review_mask = np.zeros(n, dtype=bool)
    if review_n:
        # Stable tie handling makes the generated scenario reproducible.
        review_idx = np.argsort(-uncertainty, kind="stable")[:review_n]
        review_mask[review_idx] = True
    auto_flag = (probability >= threshold) & ~review_mask
    y_pos = y == 1
    y_neg = ~y_pos
    tp_block = int(np.sum(auto_flag & y_pos))
    fp_block = int(np.sum(auto_flag & y_neg))
    fraud_reviewed = int(np.sum(review_mask & y_pos))
    legit_reviewed = int(np.sum(review_mask & y_neg))
    missed = int(np.sum(~auto_flag & ~review_mask & y_pos))
    total_fraud = int(y_pos.sum())
    total_legit = int(y_neg.sum())
    total_alerted_fraud = tp_block + fraud_reviewed
    return {
        "threshold": float(threshold),
        "review_capacity_requested": float(review_capacity),
        "review_rate": float(review_mask.mean()),
        "reviewed_transactions": int(review_mask.sum()),
        "frauds_in_review": fraud_reviewed,
        "legitimate_transactions_in_review": legit_reviewed,
        "auto_flagged_frauds": tp_block,
        "false_auto_flags": fp_block,
        "false_auto_flags_per_100k": float(fp_block / n * 100000),
        "auto_flag_precision": (
            float(tp_block / (tp_block + fp_block)) if tp_block + fp_block else np.nan
        ),
        "auto_flag_fpr": float(fp_block / max(1, total_legit)),
        "fraud_capture_recall_including_review": float(total_alerted_fraud / max(1, total_fraud)),
        "fraud_recall_in_review_queue": float(fraud_reviewed / max(1, total_fraud)),
        "missed_frauds_approved": missed,
        "total_frauds": total_fraud,
        "total_legitimate": total_legit,
    }


def main() -> None:
    if not DATA.exists():
        raise FileNotFoundError(DATA)
    raw = pd.read_csv(DATA)
    rows_before = len(raw)
    data = raw.drop_duplicates().reset_index(drop=True)
    X_all = data[FEATURES]
    y_all = data[TARGET].astype(int)
    row_ids = data.index.to_numpy()
    train_ids, _reference_ids = train_test_split(
        row_ids, test_size=TEST_SIZE, random_state=SEED, stratify=y_all
    )
    X_train = X_all.iloc[train_ids].reset_index(drop=True)
    y_train = y_all.iloc[train_ids].reset_index(drop=True)
    source_ids = row_ids[train_ids]

    outer = RepeatedStratifiedKFold(
        n_splits=OUTER_FOLDS, n_repeats=OUTER_REPEATS, random_state=SEED
    )
    rows: list[dict] = []
    started_all = time.perf_counter()
    for split_no, (fit_idx, valid_idx) in enumerate(outer.split(X_train, y_train)):
        repeat = split_no // OUTER_FOLDS + 1
        fold = split_no % OUTER_FOLDS + 1
        model_seed = SEED + split_no
        X_fit, X_valid = X_train.iloc[fit_idx], X_train.iloc[valid_idx]
        y_fit, y_valid = y_train.iloc[fit_idx], y_train.iloc[valid_idx]
        for model_name, estimator in candidate_estimators(model_seed, y_fit).items():
            calibration = CalibratedClassifierCV(
                estimator=estimator,
                method="sigmoid",
                cv=StratifiedKFold(
                    n_splits=INNER_FOLDS, shuffle=True, random_state=2027 + split_no
                ),
                ensemble=True,
            )
            fit_started = time.perf_counter()
            calibration.fit(X_fit, y_fit)
            fit_seconds = time.perf_counter() - fit_started
            probability = calibration.predict_proba(X_valid)[:, 1]
            member_probabilities = np.vstack([
                member.predict_proba(X_valid)[:, 1]
                for member in calibration.calibrated_classifiers_
            ])
            uncertainty = np.clip(2 * member_probabilities.std(axis=0, ddof=0), 0, 1)
            for local_i, probability_i in enumerate(probability):
                rows.append({
                    "model": model_name,
                    "repeat": repeat,
                    "fold": fold,
                    "seed": model_seed,
                    "source_row_id": int(source_ids[valid_idx[local_i]]),
                    "y_true": int(y_valid.iloc[local_i]),
                    "probability": float(probability_i),
                    "uncertainty": float(uncertainty[local_i]),
                    "fit_seconds": fit_seconds,
                })
            print(
                f"repeat {repeat}/{OUTER_REPEATS}, fold {fold}/{OUTER_FOLDS}: "
                f"{model_name} calibrated ({fit_seconds:.1f}s)",
                flush=True,
            )

    OUT.mkdir(parents=True, exist_ok=True)
    oof = pd.DataFrame(rows)
    oof_path = OUT / "calibrated_oof_predictions.csv.gz"
    oof.to_csv(oof_path, index=False, compression="gzip")

    row_repeat_counts = oof.groupby(["model", "source_row_id"])["repeat"].nunique()
    if not (row_repeat_counts == OUTER_REPEATS).all():
        raise ValueError("Each training row must have one held-out prediction in every repeat")

    curves = []
    for model_name, model_frame in oof.groupby("model", sort=True):
        thresholds = np.unique(np.r_[
            np.quantile(model_frame.probability, np.linspace(0, 1, 401)), 0.5
        ])
        for repeat, frame in model_frame.groupby("repeat", sort=True):
            if frame.source_row_id.duplicated().any():
                raise ValueError(f"Duplicate out-of-fold row in {model_name}, repeat {repeat}")
            y = frame.y_true.to_numpy(dtype=int)
            probability = frame.probability.to_numpy(dtype=float)
            uncertainty = frame.uncertainty.to_numpy(dtype=float)
            for review_capacity in (0.0, *REVIEW_CAPACITIES):
                for threshold in thresholds:
                    curves.append({
                        "model": model_name,
                        "repeat": int(repeat),
                        **metric_row(y, probability, uncertainty, float(threshold), review_capacity),
                    })
    curves_frame = pd.DataFrame(curves)
    curves_path = OUT / "threshold_review_tradeoffs.csv"
    curves_frame.to_csv(curves_path, index=False)

    summary_metrics = [
        "review_rate", "reviewed_transactions", "frauds_in_review",
        "legitimate_transactions_in_review", "auto_flagged_frauds",
        "false_auto_flags", "false_auto_flags_per_100k", "auto_flag_precision",
        "auto_flag_fpr", "fraud_capture_recall_including_review",
        "fraud_recall_in_review_queue", "missed_frauds_approved", "total_frauds",
    ]
    summary = curves_frame.groupby(
        ["model", "review_capacity_requested", "threshold"]
    )[summary_metrics].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join(str(part) for part in column if str(part)) if isinstance(column, tuple) else str(column)
        for column in summary.columns
    ]
    summary_path = OUT / "threshold_review_tradeoffs_summary.csv"
    summary.to_csv(summary_path, index=False)

    metadata = {
        "dataset": "creditcard.csv",
        "rows_before_exact_deduplication": int(rows_before),
        "rows_after_exact_deduplication": int(len(data)),
        "rows_used_for_outer_cv": int(len(X_train)),
        "outer_cv": f"RepeatedStratifiedKFold {OUTER_FOLDS} folds x {OUTER_REPEATS} repeats, seed={SEED}",
        "inner_calibration": f"CalibratedClassifierCV sigmoid, {INNER_FOLDS}-fold stratified ensemble inside each outer training fold",
        "models": ["random_forest", "xgboost"],
        "selection_status": "sensitivity analysis only; no probability threshold selected",
        "test_status": "reference holdout excluded from this analysis but previously inspected in other diagnostics; not a pristine final test",
        "objective": "maximize fraud recall while evaluating false-alert and human-review load constraints",
        "review_strategy": "within each review capacity, route the highest disagreement scores to review; apply probability threshold to remaining cases",
        "total_runtime_seconds": round(time.perf_counter() - started_all, 2),
        "outputs": [str(oof_path), str(curves_path), str(summary_path)],
    }
    metadata_path = OUT / "threshold_analysis_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Compact threshold examples for inspection only; never call these selected thresholds.
    example_rows = summary.loc[
        summary.threshold.eq(0.5)
    ].sort_values(["model", "review_capacity_requested"])
    md = [
        "# Sensitivity analysis: recall, false alerts and review load",
        "",
        "This is an exploratory threshold sweep using calibrated outer-fold predictions. It does not select a production threshold.",
        "",
        "## Method",
        "",
        f"For RF and XGBoost, the outer CV uses RepeatedStratifiedKFold with {OUTER_FOLDS} folds × {OUTER_REPEATS} repeats. A sigmoid calibrator is fitted only inside each outer training fold (inner {INNER_FOLDS}-fold CV). The reference holdout is excluded. Metrics are calculated separately in each repeat and summarized as mean ± standard deviation across the {OUTER_REPEATS} repeats.",
        "",
        "For each review-capacity scenario, the most disagreement-uncertain rows are routed to review; a probability threshold is applied to the remaining transactions. The table reports frauds caught automatically or routed to review, false automatic flags, and review workload.",
        "",
        "## Reference operating point at probability threshold 0.5 (illustrative only)",
        "",
        "| Model | Review capacity | Fraud recall incl. review | Missed frauds | False auto-flags / 100k | Auto-flag precision | Review rate | Frauds reviewed | Legitimate reviews |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in example_rows.iterrows():
        precision = "—" if pd.isna(r.auto_flag_precision_mean) else f"{r.auto_flag_precision_mean:.3f}"
        md.append(
            f"| {r.model} | {r.review_capacity_requested:.0%} | {r.fraud_capture_recall_including_review_mean:.3f} ± {r.fraud_capture_recall_including_review_std:.3f} | "
            f"{r.missed_frauds_approved_mean:.1f} ± {r.missed_frauds_approved_std:.1f} | "
            f"{r.false_auto_flags_per_100k_mean:.1f} ± {r.false_auto_flags_per_100k_std:.1f} | {precision} | "
            f"{r.review_rate_mean:.3f} | {r.frauds_in_review_mean:.1f} | {r.legitimate_transactions_in_review_mean:.1f} |"
        )
    at_zero_review = example_rows[example_rows.review_capacity_requested == 0].set_index("model")
    at_one_percent = example_rows[example_rows.review_capacity_requested == 0.01].set_index("model")
    at_five_percent = example_rows[example_rows.review_capacity_requested == 0.05].set_index("model")
    rf0, xgb0 = at_zero_review.loc["random_forest"], at_zero_review.loc["xgboost"]
    rf1, xgb1 = at_one_percent.loc["random_forest"], at_one_percent.loc["xgboost"]
    rf5, xgb5 = at_five_percent.loc["random_forest"], at_five_percent.loc["xgboost"]
    md.extend([
        "",
        "## Lecture provisoire selon l’objectif de limiter les fraudes manquées",
        "",
        f"Au seuil 0,5 sans revue, les moyennes sont de {xgb0.missed_frauds_approved_mean:.1f} fraudes manquées pour XGBoost et {rf0.missed_frauds_approved_mean:.1f} pour RF. Avec une capacité de revue illustrative de 1 %, elles sont de {xgb1.missed_frauds_approved_mean:.1f} et {rf1.missed_frauds_approved_mean:.1f}; à 5 %, {xgb5.missed_frauds_approved_mean:.1f} et {rf5.missed_frauds_approved_mean:.1f}. XGBoost montre un léger avantage quand la revue est absente ou limitée à 1 %; à 5–10 %, les moyennes sont proches et RF est légèrement devant. Ces différences n’ont pas été soumises à un test de significativité pour ce protocole : aucun champion n’est déclaré.",
        "",
        "## Important limits",
        "",
        "- The 1%, 2%, 5% and 10% review capacities are scenario values, not recommendations or agreed team limits.",
        "- Thresholds and metrics are computed from the same cross-validated predictions used to inspect the curve, so the apparent best point is optimistic. Use them to compare trade-offs and define constraints, not to claim final performance.",
        "- Candidate hyperparameters were selected preliminarily using this same training partition; this is not an untouched generalization estimate.",
        "- The reference holdout was excluded here, but it has already been used in earlier diagnostics. A genuinely independent evaluation still requires fresh, unseen data.",
        "- Frauds sent to human review are counted as potentially detected for scenario calculations; this does not guarantee a reviewer will identify every one.",
        "- The risk-management service owns approve/block/review decisions. This analysis describes candidate operating points only.",
        "- Repeat-level threshold grid: `threshold_review_tradeoffs.csv`; mean/SD summary: `threshold_review_tradeoffs_summary.csv`; row-level out-of-fold probabilities: `calibrated_oof_predictions.csv.gz`.",
        "",
    ])
    report_path = OUT / "threshold_review_analysis.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {oof_path}")
    print(f"Wrote {curves_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {metadata_path}")
    print(f"Wrote {report_path}")
    print(f"Total runtime: {metadata['total_runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
