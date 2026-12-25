"""Class-conditional (Mondrian) split conformal prediction for fraud routing.

Why this replaces the ensemble-disagreement score
------------------------------------------------
The disagreement score leaves 93.2% of holdout rows tied with at least one other row
(`reports/calibration/equal_budget_calibration_uncertainty.json`). A tied score cannot
order a human-review queue, so routing by it is close to routing at random. The score
also has no units: 5e-05 means nothing on its own, which is why no review threshold
could ever be agreed with the risk team.

Conformal prediction replaces it with a guarantee. For a chosen error rate alpha, it
outputs a *prediction set* per transaction, and that set contains the true label with a
frequency controlled by alpha.

Why Mondrian, and not ordinary conformal
----------------------------------------
Ordinary (marginal) conformal guarantees P(y in C(x)) >= 1 - alpha averaged over all
transactions. At 0.17% fraud that guarantee is worthless: a predictor that returns {0}
for every transaction, missing every single fraud, still achieves 99.83% marginal
coverage and satisfies alpha = 0.05 comfortably.

Mondrian conformal calibrates a separate quantile per class, which guarantees

    P(y in C(x) | y = fraud)      >= 1 - alpha
    P(y in C(x) | y = legitimate) >= 1 - alpha

The first of those is the business requirement - "95% of real frauds are not silently
approved" - stated as a property that can be checked rather than hoped for.

The four outcomes, and what they mean operationally
---------------------------------------------------
    {0}     only legitimate is plausible      -> approve automatically
    {1}     only fraud is plausible           -> act automatically
    {0,1}   both plausible, the model cannot separate this case -> HUMAN REVIEW
    {}      neither plausible: the transaction is unlike anything in the calibration
            set, i.e. an outlier                                -> HUMAN REVIEW

The empty set is the part a probability threshold cannot express, and it is the one the
brief asks for: uncertain cases are transferred to human review instead of
automatically triggering a high-risk action.

Protocol
--------
Split conformal, which gives a finite-sample guarantee under exchangeability alone:

  1. the reference training partition is split into a proper-training part and a
     conformal calibration part, stratified on the label;
  2. the model is fitted on the proper-training part only;
  3. nonconformity scores s(x, k) = 1 - p_k(x) are collected on the calibration part,
     separately per class;
  4. q_k is the ceil((n_k + 1)(1 - alpha)) / n_k quantile of class k's scores;
  5. a new transaction's set is { k : 1 - p_k(x) <= q_k }.

The calibration part is never used to fit. The reference holdout is used only to check
that the promised coverage actually materialises.

Run from the repository root:

    python src/uncertainty/conformal_prediction.py
"""
from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
TUNING_METADATA = ROOT / "reports/benchmarks/equal_budget_tuning/equal_budget_tuning_metadata.json"
REPORT_DIR = ROOT / "reports" / "uncertainty"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
RANDOM_STATE = 42
TUNING_SEED = 2027
TEST_SIZE = 0.20
CONFORMAL_CALIBRATION_FRACTION = 0.30
CALIBRATION_FOLDS = 3
# Mondrian conformal calibrates one quantile per class, so each class gets its own
# error rate. That separation is the point: a single shared alpha forces the same error
# rate on both classes, and at alpha = 0.20 it would knowingly leave 20% of legitimate
# traffic uncovered - which routes a fifth of all transactions to human review.
# The fraud rate is the business promise ("95% of real frauds are not silently
# approved"); the legitimate rate governs how much normal traffic lands in the queue.
ALPHA_FRAUD = (0.05, 0.10, 0.20)
ALPHA_LEGITIMATE = (0.0005, 0.001, 0.005, 0.01, 0.05)
N_JOBS = 4


def build_calibrated(model: str, params: dict, imbalance_ratio: float,
                     method: str = "sigmoid"):
    """Champion-family configurations, calibrated with the requested method.

    Both sigmoid and isotonic are evaluated. Isotonic gives the better ECE
    (1.99e-4 against 3.51e-4 for XGBoost, reports/calibration/), and the objection that
    previously ruled it out - that it collapses the disagreement score into a step
    function - stops applying once conformal prediction replaces that score. Whether it
    is actually preferable is an empirical question about coverage and review cost, and
    that is what this script now answers rather than assumes.
    """
    if model == "random_forest":
        base = RandomForestClassifier(
            class_weight="balanced_subsample", n_jobs=N_JOBS,
            random_state=TUNING_SEED, **params
        )
    else:
        base = XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            scale_pos_weight=imbalance_ratio, n_jobs=N_JOBS,
            random_state=TUNING_SEED, verbosity=0, **params
        )
    return CalibratedClassifierCV(
        estimator=base, method=method,
        cv=StratifiedKFold(CALIBRATION_FOLDS, shuffle=True, random_state=TUNING_SEED),
        ensemble=True,
    )


def mondrian_quantiles(scores_by_class: dict[int, np.ndarray],
                       alpha_by_class: dict[int, float]) -> dict[int, float]:
    """Finite-sample conformal quantile per class, each at its own error rate.

    The rank is ceil((n + 1)(1 - alpha)); when it exceeds n the quantile is not
    attainable from this calibration sample and the set degenerates to "always include
    this class". That is reported rather than silently clipped.
    """
    quantiles = {}
    for label, scores in scores_by_class.items():
        n = len(scores)
        rank = int(np.ceil((n + 1) * (1.0 - alpha_by_class[label])))
        if rank > n:
            quantiles[label] = float("inf")  # not attainable: class always included
        else:
            quantiles[label] = float(np.sort(scores)[rank - 1])
    return quantiles


def evaluate_sets(y_true: np.ndarray, probabilities: np.ndarray,
                  quantiles: dict[int, float]) -> dict:
    """Build prediction sets and summarise coverage and routing."""
    # probabilities is p_1(x), the fraud probability.
    #   s(x, 0) = 1 - p_0(x) = p_1(x)
    #   s(x, 1) = 1 - p_1(x)
    # A class joins the set when its nonconformity score is at or below that class's quantile.
    include_legit = probabilities <= quantiles[0]
    include_fraud = (1.0 - probabilities) <= quantiles[1]

    set_size = include_legit.astype(int) + include_fraud.astype(int)
    singleton_legit = include_legit & ~include_fraud
    singleton_fraud = include_fraud & ~include_legit
    ambiguous = include_legit & include_fraud
    empty = ~include_legit & ~include_fraud
    review = ambiguous | empty

    is_fraud = y_true == 1
    is_legit = ~is_fraud
    n = len(y_true)

    covered = np.where(is_fraud, include_fraud, include_legit)

    return {
        "coverage_overall": float(covered.mean()),
        "coverage_given_fraud": float(covered[is_fraud].mean()) if is_fraud.any() else None,
        "coverage_given_legitimate": float(covered[is_legit].mean()),
        "mean_set_size": float(set_size.mean()),
        "share_singleton_legitimate": float(singleton_legit.mean()),
        "share_singleton_fraud": float(singleton_fraud.mean()),
        "share_ambiguous_both": float(ambiguous.mean()),
        "share_empty_outlier": float(empty.mean()),
        "share_routed_to_review": float(review.mean()),
        "reviews_per_100k_transactions": float(review.mean() * 100_000),
        "frauds_total": int(is_fraud.sum()),
        "frauds_flagged_automatically": int(singleton_fraud[is_fraud].sum()),
        "frauds_sent_to_review": int(review[is_fraud].sum()),
        "frauds_silently_approved": int(singleton_legit[is_fraud].sum()),
        "fraud_capture_including_review": float(
            (singleton_fraud[is_fraud] | review[is_fraud]).mean()
        ) if is_fraud.any() else None,
        "legitimate_sent_to_review": int(review[is_legit].sum()),
        "legitimate_flagged_automatically": int(singleton_fraud[is_legit].sum()),
        "false_alerts_per_100k": float(singleton_fraud[is_legit].mean() * 100_000),
        "rows": int(n),
    }


def main() -> None:
    warnings.filterwarnings("ignore")
    if not TUNING_METADATA.exists():
        raise FileNotFoundError(
            f"{TUNING_METADATA} missing; run src/benchmarking/tune_finalists_equal_budget.py first"
        )
    tuning = json.loads(TUNING_METADATA.read_text(encoding="utf-8"))
    best = {m: tuning["results"][m]["best_params"] for m in ("random_forest", "xgboost")}

    data = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X, y = data[FEATURES], data[TARGET].astype(int)
    X_train_all, X_holdout, y_train_all, y_holdout = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    # Proper training vs conformal calibration. The calibration part is never fitted on.
    X_fit, X_conformal, y_fit, y_conformal = train_test_split(
        X_train_all, y_train_all, test_size=CONFORMAL_CALIBRATION_FRACTION,
        random_state=TUNING_SEED, stratify=y_train_all
    )
    imbalance_ratio = float((y_fit == 0).sum() / (y_fit == 1).sum())

    n_cal_fraud = int(y_conformal.sum())
    n_cal_legit = int((y_conformal == 0).sum())
    print(f"proper training : {len(X_fit)} rows, {int(y_fit.sum())} frauds")
    print(f"conformal calib : {len(X_conformal)} rows, {n_cal_fraud} frauds")
    print(f"holdout (check) : {len(X_holdout)} rows, {int(y_holdout.sum())} frauds")
    print(f"finest attainable alpha for the fraud class: "
          f"{1.0 / (n_cal_fraud + 1):.4f}\n", flush=True)

    y_holdout_array = y_holdout.to_numpy()
    y_conformal_array = y_conformal.to_numpy()
    records, per_model = [], {}

    for model, method in (("xgboost", "sigmoid"), ("xgboost", "isotonic"),
                          ("random_forest", "sigmoid"), ("random_forest", "isotonic")):
        label = f"{model}__{method}"
        estimator = build_calibrated(model, best[model], imbalance_ratio, method=method)
        started = time.perf_counter()
        estimator.fit(X_fit, y_fit)
        fit_seconds = time.perf_counter() - started

        p_conformal = estimator.predict_proba(X_conformal)[:, 1]
        p_holdout = estimator.predict_proba(X_holdout)[:, 1]

        # s(x, k) = 1 - p_k(x), collected on calibration rows of true class k.
        scores_by_class = {
            0: p_conformal[y_conformal_array == 0],            # 1 - p_0 = p_1
            1: 1.0 - p_conformal[y_conformal_array == 1],      # 1 - p_1
        }

        per_model[label] = {
            "fit_seconds": round(fit_seconds, 1),
            "calibration_scores": {
                "legitimate_n": n_cal_legit, "fraud_n": n_cal_fraud,
                "fraud_score_median": float(np.median(scores_by_class[1])),
                "fraud_score_p95": float(np.quantile(scores_by_class[1], 0.95)),
            },
            "alphas": {},
        }

        for alpha_fraud in ALPHA_FRAUD:
            for alpha_legit in ALPHA_LEGITIMATE:
                alpha_by_class = {0: alpha_legit, 1: alpha_fraud}
                quantiles = mondrian_quantiles(scores_by_class, alpha_by_class)
                summary = evaluate_sets(y_holdout_array, p_holdout, quantiles)
                summary.update({
                    "model": model, "calibration": method, "candidate": label,
                    "alpha_fraud": alpha_fraud,
                    "alpha_legitimate": alpha_legit,
                    "promised_min_coverage_fraud": 1 - alpha_fraud,
                    "promised_min_coverage_legitimate": 1 - alpha_legit,
                    "quantile_legitimate": quantiles[0],
                    "quantile_fraud": quantiles[1],
                    "fraud_quantile_attainable": bool(np.isfinite(quantiles[1])),
                    "legitimate_quantile_attainable": bool(np.isfinite(quantiles[0])),
                })
                records.append(summary)
                per_model[label]["alphas"][f"fraud={alpha_fraud},legit={alpha_legit}"] = summary
                print(f"{label:<26} a_fraud={alpha_fraud:<5} a_legit={alpha_legit:<7} "
                      f"cov|fraud={summary['coverage_given_fraud']:.4f} "
                      f"cov|legit={summary['coverage_given_legitimate']:.4f} "
                      f"review={summary['share_routed_to_review']*100:6.2f}% "
                      f"| frauds auto {summary['frauds_flagged_automatically']:>2}, "
                      f"review {summary['frauds_sent_to_review']:>2}, "
                      f"missed {summary['frauds_silently_approved']:>2} "
                      f"| false alerts/100k {summary['false_alerts_per_100k']:.0f}",
                      flush=True)
        print(flush=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(records)
    columns = [
        "model", "calibration", "candidate", "alpha_fraud", "alpha_legitimate",
        "promised_min_coverage_fraud", "promised_min_coverage_legitimate",
        "coverage_given_fraud", "coverage_given_legitimate",
        "coverage_overall", "mean_set_size", "share_routed_to_review",
        "share_ambiguous_both", "share_empty_outlier", "reviews_per_100k_transactions",
        "frauds_total", "frauds_flagged_automatically", "frauds_sent_to_review",
        "frauds_silently_approved", "fraud_capture_including_review",
        "false_alerts_per_100k", "legitimate_sent_to_review",
        "quantile_legitimate", "quantile_fraud",
        "fraud_quantile_attainable", "legitimate_quantile_attainable", "rows",
    ]
    table_path = REPORT_DIR / "conformal_routing_scenarios.csv"
    table[columns].to_csv(table_path, index=False)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "Mondrian (class-conditional) split conformal prediction",
        "why_class_conditional": (
            "Marginal conformal guarantees coverage averaged over all transactions. At "
            "0.17% fraud prevalence, always predicting {legitimate} misses every fraud "
            "and still attains 99.83% marginal coverage, so the marginal guarantee is "
            "uninformative here. Class-conditional calibration guarantees coverage "
            "separately for the fraud class, which is the business requirement."
        ),
        "nonconformity_score": "s(x, k) = 1 - p_k(x), from the calibrated ensemble",
        "calibration_methods_compared": ["sigmoid", "isotonic"],
        "quantile_rule": "ceil((n_k + 1)(1 - alpha_k)) / n_k order statistic, per class, each class at its own alpha_k",
        "alpha_grid": {"fraud": list(ALPHA_FRAUD), "legitimate": list(ALPHA_LEGITIMATE)},
        "why_separate_alphas": ("A single shared alpha imposes the same error rate on both classes. Because 99.83% of transactions are legitimate, an alpha of 0.20 on that class alone routes about a fifth of all traffic to human review. The fraud alpha is the business promise; the legitimate alpha is the review-volume dial."),
        "guarantee": (
            "Under exchangeability of calibration and future transactions, "
            "P(y in C(x) | y = k) >= 1 - alpha for each class k. Not a guarantee about "
            "any individual transaction, and it fails if the transaction distribution "
            "shifts away from the calibration period."
        ),
        "data_split": {
            "proper_training_rows": int(len(X_fit)),
            "proper_training_frauds": int(y_fit.sum()),
            "conformal_calibration_rows": int(len(X_conformal)),
            "conformal_calibration_frauds": n_cal_fraud,
            "holdout_rows": int(len(X_holdout)),
            "holdout_frauds": int(y_holdout.sum()),
            "note": "The conformal calibration part is never used to fit the model. The "
                    "holdout is used only to verify coverage, and has been inspected in "
                    "earlier diagnostics, so it is not an independent final test.",
        },
        "routing_rule": {
            "{0}": "legitimate only -> approve automatically",
            "{1}": "fraud only -> act automatically",
            "{0,1}": "both plausible -> human review",
            "{}": "neither plausible, outlier -> human review",
        },
        "models": per_model,
        "limitations": [
            f"The fraud class has only {n_cal_fraud} calibration examples, so attainable "
            f"coverage levels are quantised in steps of about {1.0/(n_cal_fraud+1):.4f}. "
            "alpha = 0.01 is below that resolution and degenerates to always including "
            "the fraud class; it is reported to show the limit, not as a usable setting.",
            "Split conformal spends 30% of the training frauds on calibration, which "
            "costs model quality. Cross-conformal would reuse them at the price of an "
            "approximate rather than exact guarantee.",
            "Coverage is guaranteed under exchangeability. The temporal protocol in "
            "reports/validation/ shows mild drift across the 48 hours, so coverage "
            "should be re-verified on any new period before it is relied upon.",
            "Frauds routed to review are counted as reviewable, not as detected; the "
            "human detection rate is unmeasured.",
            "The holdout contains 95 frauds, so fraud-conditional coverage is estimated "
            "to roughly +/- 1/95 at best; small differences between alphas are noise.",
        ],
        "outputs": [table_path.relative_to(ROOT).as_posix()],
    }
    report_path = REPORT_DIR / "conformal_prediction.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    pd.set_option("display.width", 250)
    print("=== Coverage check: promised vs delivered ===")
    check = table[[
        "model", "calibration", "candidate", "alpha_fraud", "alpha_legitimate",
        "promised_min_coverage_fraud", "coverage_given_fraud",
        "promised_min_coverage_legitimate", "coverage_given_legitimate",
        "share_routed_to_review", "frauds_silently_approved", "false_alerts_per_100k",
    ]].copy()
    print(check.round(4).to_string(index=False))
    print(f"\nReport: {report_path}")
    print(f"Scenarios: {table_path}")


if __name__ == "__main__":
    main()
