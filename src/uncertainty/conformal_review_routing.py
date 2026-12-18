"""Route the human-review queue by the conformal rule instead of the disagreement score.

What this replaces
------------------
`src/statistics/analyze_threshold_tradeoffs.py` fills the review queue with

    review_idx = np.argsort(-uncertainty, kind="stable")[:review_n]

the most uncertain transactions, up to a capacity. The weakness is measurable rather
than theoretical: 93.2% of rows share their uncertainty value with another row, so at the
capacity cutoff the sort is deciding between thousands of transactions that the score
calls exactly equal. A stable sort then falls back on row order. The queue is not ranked
by risk; it is ranked by position in the file.

This script routes by the Mondrian conformal rule instead: a transaction goes to review
when its prediction set is ambiguous ({0,1}) or empty ({}). That is a statement about the
transaction, not about its rank against others, and it carries a coverage guarantee.

Keeping the comparison fair
---------------------------
Both methods are scored on the same out-of-fold predictions, over the same rows, for the
same models. Two views are produced:

  * **same promise** - what each alpha pair costs in review volume;
  * **same capacity** - the comparison that actually settles the question. Conformal
    produces a review rate as an *output*, so for each conformal operating point the
    threshold method is given exactly that capacity, and its threshold is tuned to reach
    the *same fraud capture*. Whatever false-alert difference remains is then the real
    cost difference between the two routing rules.

Conformal quantiles need a calibration set disjoint from the set they are judged on, so
within each repeat the rows are split 50/50, stratified on the label. Both halves carry
out-of-fold probabilities, so neither was seen in training by the model that scored it.

Run from the repository root:

    python src/uncertainty/conformal_review_routing.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
OOF_PATH = ROOT / "reports/threshold_analysis/calibrated_oof_predictions.csv.gz"
REPORT_DIR = ROOT / "reports/uncertainty"
CHAMPION_OOF_PATH = ROOT / "reports/uncertainty/champion_oof_predictions.csv.gz"
# xgboost_champion is the equal-budget configuration actually declared champion; the
# other two are the November configurations the existing threshold report used.
MODELS = ("xgboost_champion", "xgboost", "random_forest")
ALPHA_FRAUD = (0.05, 0.10, 0.20)
ALPHA_LEGITIMATE = (0.0005, 0.001, 0.005, 0.01, 0.02, 0.05)
SEED = 42


def mondrian_quantiles(probability: np.ndarray, y: np.ndarray,
                       alpha_fraud: float, alpha_legitimate: float) -> tuple[float, float]:
    """One conformal quantile per class, each at its own error rate.

    Nonconformity is s(x, k) = 1 - p_k(x), so for the legitimate class the score is the
    fraud probability itself, and for the fraud class it is one minus it. The rank is
    ceil((n + 1)(1 - alpha)); when it exceeds n the quantile is unattainable from this
    calibration sample and the class is always included, which is reported as +inf.
    """
    quantiles = []
    for label, alpha in ((0, alpha_legitimate), (1, alpha_fraud)):
        scores = probability[y == label] if label == 0 else 1.0 - probability[y == label]
        n = len(scores)
        rank = int(np.ceil((n + 1) * (1.0 - alpha)))
        quantiles.append(float("inf") if rank > n else float(np.sort(scores)[rank - 1]))
    return quantiles[0], quantiles[1]


def conformal_outcome(probability: np.ndarray, q_legit: float, q_fraud: float) -> np.ndarray:
    """Per row: 0 = auto-approve {0}, 1 = auto-act {1}, 2 = review ({0,1} or {})."""
    include_legit = probability <= q_legit
    include_fraud = (1.0 - probability) <= q_fraud
    outcome = np.full(len(probability), 2, dtype=int)
    outcome[include_legit & ~include_fraud] = 0
    outcome[~include_legit & include_fraud] = 1
    return outcome


def score_routing(y: np.ndarray, review_mask: np.ndarray, auto_flag: np.ndarray) -> dict:
    """Shared accounting, so both routing rules are measured the same way.

    A fraud sent to review counts as *reachable*, not as caught: the human still has to
    find it. That is the same optimistic convention the threshold report uses, kept so
    the two are comparable, and it is restated in the findings.
    """
    n = len(y)
    fraud = y == 1
    total_fraud = int(fraud.sum())
    auto_flagged = auto_flag & ~review_mask
    frauds_reviewed = int((fraud & review_mask).sum())
    frauds_auto = int((fraud & auto_flagged).sum())
    frauds_missed = total_fraud - frauds_reviewed - frauds_auto
    false_auto = int(((~fraud) & auto_flagged).sum())
    return {
        "rows": n,
        "review_rate": float(review_mask.mean()),
        "reviews_per_100k": float(review_mask.mean() * 100_000),
        "fraud_capture_including_review": float((frauds_reviewed + frauds_auto) / max(1, total_fraud)),
        "frauds_auto_flagged": frauds_auto,
        "frauds_in_review": frauds_reviewed,
        "frauds_silently_approved": frauds_missed,
        "legitimate_in_review": int(((~fraud) & review_mask).sum()),
        "false_auto_flags_per_100k": float(false_auto / n * 100_000),
    }


def threshold_matched(y: np.ndarray, probability: np.ndarray, uncertainty: np.ndarray,
                      capacity: float, target_capture: float) -> dict:
    """The current rule, given the same capacity and tuned to the same fraud capture.

    The queue is filled exactly as the existing script fills it - most uncertain first -
    so the comparison tests the routing rule, not an incidental implementation detail.
    """
    n = len(y)
    review_n = int(np.ceil(capacity * n))
    review_mask = np.zeros(n, dtype=bool)
    tied_at_cutoff = arbitrary_slots = 0
    if review_n > 0:
        order = np.argsort(-uncertainty, kind="stable")
        review_mask[order[:review_n]] = True
        cutoff = uncertainty[order[review_n - 1]]
        tied_at_cutoff = int((uncertainty == cutoff).sum())
        # Rows strictly above the cutoff earn their place. The remaining slots are drawn
        # from a block the score calls exactly equal, so a stable sort fills them by
        # position in the file. That count is how much of the queue is arbitrary.
        earned = int((uncertainty > cutoff).sum())
        arbitrary_slots = max(0, review_n - earned)

    # Smallest threshold reaching the target capture; thresholds are the observed
    # probabilities of the non-reviewed frauds, so the sweep is exact rather than gridded.
    candidates = np.unique(probability[(y == 1) & ~review_mask])
    best = None
    for threshold in np.sort(candidates)[::-1]:
        row = score_routing(y, review_mask, probability >= threshold)
        if row["fraud_capture_including_review"] >= target_capture:
            best = {**row, "auto_threshold": float(threshold)}
            break
    if best is None:
        row = score_routing(y, review_mask, probability >= 0.0)
        best = {**row, "auto_threshold": 0.0}
    best["tied_rows_at_review_cutoff"] = tied_at_cutoff
    best["arbitrarily_filled_slots"] = arbitrary_slots
    best["arbitrary_share_of_queue"] = float(arbitrary_slots / review_n) if review_n else 0.0
    best["review_slots"] = review_n
    best["capture_target"] = float(target_capture)
    return best


def main() -> None:
    if not OOF_PATH.exists():
        raise FileNotFoundError(
            f"{OOF_PATH} is missing; run src/statistics/analyze_threshold_tradeoffs.py first"
        )
    frames = [pd.read_csv(OOF_PATH)]
    if CHAMPION_OOF_PATH.exists():
        frames.append(pd.read_csv(CHAMPION_OOF_PATH))
    else:
        print("champion OOF missing; run src/uncertainty/generate_champion_oof.py first")
    oof = pd.concat(frames, ignore_index=True)
    records: list[dict] = []

    for model in MODELS:
        subset = oof[oof.model == model]
        repeats = sorted(subset.repeat.unique())
        print(f"\n=== {model} ({len(repeats)} repeats) ===", flush=True)

        for repeat in repeats:
            frame = (subset[subset.repeat == repeat]
                     .groupby("source_row_id", as_index=False)
                     .agg(y_true=("y_true", "first"), probability=("probability", "mean"),
                          uncertainty=("uncertainty", "mean")))
            y = frame.y_true.to_numpy()
            probability = frame.probability.to_numpy()
            uncertainty = frame.uncertainty.to_numpy()

            calib_idx, eval_idx = train_test_split(
                np.arange(len(y)), test_size=0.5, random_state=SEED + repeat, stratify=y
            )
            y_cal, p_cal = y[calib_idx], probability[calib_idx]
            y_ev, p_ev, u_ev = y[eval_idx], probability[eval_idx], uncertainty[eval_idx]

            for alpha_fraud in ALPHA_FRAUD:
                for alpha_legit in ALPHA_LEGITIMATE:
                    q_legit, q_fraud = mondrian_quantiles(p_cal, y_cal, alpha_fraud, alpha_legit)
                    outcome = conformal_outcome(p_ev, q_legit, q_fraud)
                    review_mask = outcome == 2
                    conformal = score_routing(y_ev, review_mask, outcome == 1)

                    matched = threshold_matched(
                        y_ev, p_ev, u_ev,
                        capacity=conformal["review_rate"],
                        target_capture=conformal["fraud_capture_including_review"],
                    )
                    records.append({
                        "model": model, "repeat": int(repeat),
                        "alpha_fraud": alpha_fraud, "alpha_legitimate": alpha_legit,
                        "quantile_legitimate": q_legit, "quantile_fraud": q_fraud,
                        **{f"conformal__{k}": v for k, v in conformal.items()},
                        **{f"threshold__{k}": v for k, v in matched.items()},
                    })
            print(f"  repeat {repeat}: {len(eval_idx)} eval rows, "
                  f"{int(y_ev.sum())} frauds, calibration frauds {int(y_cal.sum())}", flush=True)

    # How unusable is the disagreement score as a ranking, at the capacities the existing
    # report publishes? Measured directly, independently of any conformal comparison.
    tie_rows = []
    for model in MODELS:
        subset = oof[oof.model == model]
        for repeat in sorted(subset.repeat.unique()):
            frame = (subset[subset.repeat == repeat]
                     .groupby("source_row_id", as_index=False)
                     .agg(uncertainty=("uncertainty", "mean")))
            u = frame.uncertainty.to_numpy()
            n = len(u)
            values, counts = np.unique(u, return_counts=True)
            for capacity in (0.01, 0.02, 0.05, 0.10):
                review_n = int(np.ceil(capacity * n))
                cutoff = np.sort(u)[::-1][review_n - 1]
                earned = int((u > cutoff).sum())
                tie_rows.append({
                    "model": model, "repeat": int(repeat),
                    "review_capacity_pct": capacity * 100,
                    "review_slots": review_n,
                    "rows_strictly_above_cutoff": earned,
                    "arbitrarily_filled_slots": max(0, review_n - earned),
                    "arbitrary_share_of_queue": max(0, review_n - earned) / review_n,
                    "rows_tied_at_cutoff": int((u == cutoff).sum()),
                    "distinct_uncertainty_values": int(len(values)),
                    "share_tied_full_precision": float(counts[counts > 1].sum() / n),
                    "share_tied_rounded_8dp": float(
                        (lambda c: c[c > 1].sum() / n)(np.unique(np.round(u, 8),
                                                                return_counts=True)[1])),
                    "median_relative_gap_between_values": float(
                        np.median(np.diff(s) / s[:-1])) if len(
                        (s := np.sort(values)[np.sort(values) > 0])) > 1 else float("nan"),
                })
    ties = pd.DataFrame(tie_rows)
    ties.to_csv(REPORT_DIR / "disagreement_ranking_diagnostic.csv", index=False)
    print("\n=== How much of the review queue the disagreement score fills arbitrarily ===")
    print(ties.groupby(["model", "review_capacity_pct"])[
        ["review_slots", "rows_strictly_above_cutoff", "arbitrarily_filled_slots",
         "arbitrary_share_of_queue", "share_tied_full_precision",
         "share_tied_rounded_8dp", "median_relative_gap_between_values"]
    ].mean().round(4).to_string())

    table = pd.DataFrame(records)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORT_DIR / "conformal_review_routing_folds.csv", index=False)

    numeric = table.select_dtypes(include=[np.number]).columns.drop(
        ["repeat", "alpha_fraud", "alpha_legitimate"])
    summary = (table.groupby(["model", "alpha_fraud", "alpha_legitimate"])[list(numeric)]
               .agg(["mean", "std"]))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(REPORT_DIR / "conformal_review_routing_summary.csv", index=False)

    show = summary[[
        "model", "alpha_fraud", "alpha_legitimate",
        "conformal__review_rate_mean", "conformal__fraud_capture_including_review_mean",
        "conformal__frauds_silently_approved_mean", "conformal__false_auto_flags_per_100k_mean",
        "threshold__false_auto_flags_per_100k_mean", "threshold__arbitrary_share_of_queue_mean",
    ]].copy()
    show["false_alert_ratio"] = (show["threshold__false_auto_flags_per_100k_mean"]
                                 / show["conformal__false_auto_flags_per_100k_mean"].replace(0, np.nan))
    print("\n=== Same capacity, same fraud capture: what each routing rule costs ===")
    print(show.round(4).to_string(index=False))

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Replace the disagreement-score review queue with Mondrian conformal routing",
        "replaces": "review_idx = np.argsort(-uncertainty)[:review_n] in "
                    "src/statistics/analyze_threshold_tradeoffs.py",
        "data": {
            "source": OOF_PATH.relative_to(ROOT).as_posix(),
            "basis": "out-of-fold predictions over the training partition, averaged per "
                     "transaction within each repeat",
            "conformal_split": "50/50 stratified per repeat; quantiles calibrated on one "
                               "half, routing judged on the other",
        },
        "comparison_rule": (
            "For each conformal operating point the threshold method is given the SAME "
            "review capacity and its threshold is tuned to the SAME fraud capture, so the "
            "remaining false-alert difference isolates the routing rule."
        ),
        "accounting_convention": (
            "A fraud sent to human review counts as reachable, not as caught. This is the "
            "same optimistic convention as the existing threshold report, kept for "
            "comparability. Human review accuracy is not measured anywhere in this project."
        ),
        "alpha_grid": {"fraud": list(ALPHA_FRAUD), "legitimate": list(ALPHA_LEGITIMATE)},
        "limitations": [
            "Scenarios on the training partition's out-of-fold predictions, not a future period.",
            "The 50/50 conformal split halves the frauds available for calibration.",
            "Conformal coverage assumes exchangeability; the temporal protocol in "
            "reports/validation/ shows mild drift over the 48-hour capture.",
            "Review capacity is treated as a hard cap; in practice queues absorb bursts.",
        ],
        "outputs": [
            "reports/uncertainty/conformal_review_routing_folds.csv",
            "reports/uncertainty/conformal_review_routing_summary.csv",
            "reports/uncertainty/disagreement_ranking_diagnostic.csv",
        ],
    }
    (REPORT_DIR / "conformal_review_routing_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nWritten to {REPORT_DIR}")


if __name__ == "__main__":
    main()
