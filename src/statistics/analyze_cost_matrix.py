"""Turn the threshold decision into money: a parameterisable cost matrix on the champion.

Why this exists
---------------
`reports/threshold_analysis/` and `reports/uncertainty/conformal_review_routing_findings.md`
measure the operating point in **counts**: frauds missed, false alerts, review queue
length. Counts treat every fraud as equal. On this dataset they are not: the median fraud
is 9.25 EUR, the mean is 122.21, and the most expensive 10% of frauds carry 61% of the
money stolen. PR-AUC cannot see that difference, and neither can a recall target.

This script attaches a cost to each decision and reports the threshold that minimises the
total. It changes nothing about the model: it reads the champion's out-of-fold
predictions, already calibrated, and only re-decides where the cut goes.

The cost model
--------------
For one transaction, with predicted probability p and threshold t:

    missed fraud  (p <  t, fraud)       C_fn   - by default the transaction's own Amount
    false alert   (p >= t, legitimate)  C_fp   - a fixed review/friction cost
    caught fraud  (p >= t, fraud)       C_tp   - still costs a review; defaults to C_fp
    correct pass  (p <  t, legitimate)  0

Total cost is their sum over the partition. The threshold that minimises it is reported
alongside the Bayes-optimal threshold derived from the same matrix,

    t* = C_fp / (C_fp + C_fn - C_tp)

which holds only because the served probabilities are calibrated. The two are printed
side by side on purpose: when the empirical minimum and the analytic threshold land in
the same place, the calibration is good enough to decide on. When they diverge, the
probabilities - not the cost matrix - are the thing to fix.

Why the argmin alone is not the answer
-------------------------------------
Amount-weighted costs are dominated by a few very large frauds, so the total-cost curve
is close to flat over orders of magnitude of threshold, and jagged within that: whether
one 2,000 EUR fraud falls either side of the cut moves the total more than the threshold
does. The exact argmin is therefore unstable from repeat to repeat and must not be read
as a recommendation.

Every summary row consequently reports a **plateau**: the interval of thresholds whose
total cost is within `--plateau-tolerance` of the minimum. A wide plateau is the real
finding - it means the decision is insensitive over that range, and the threshold can be
chosen inside it on other grounds, such as the review capacity the team actually has. The
cost at the Bayes threshold is reported next to the minimum for the same reason: if the
analytic choice sits inside the plateau, it is the defensible one, because it follows from
the cost matrix rather than from one sample's noise.

Where the numbers come from
---------------------------
`reports/uncertainty/champion_oof_predictions.csv.gz`, which holds 3 repeats of 5-fold
out-of-fold predictions from the champion over the 226,980-row training partition. No
model is loaded and nothing is retrained.

`source_row_id` indexes the **deduplicated** frame, `raw.drop_duplicates()
.reset_index(drop=True)`, not the raw CSV - joining amounts on the raw file silently
misaligns every row after the first duplicate. The join is therefore verified rather than
assumed: `join_self_check` in the metadata asserts that the `y_true` carried by the
predictions equals the `Class` of the row the amount came from, for every row.

What this script will not tell you
----------------------------------
`C_fp` is not measured anywhere in this project. It has to come from the risk owner, and
every euro figure below is conditional on it. The sensitivity table exists so that the
conclusion can be read without committing to one value.

Run from the repository root:

    python src/statistics/analyze_cost_matrix.py
    python src/statistics/analyze_cost_matrix.py --fp-cost 5 --fn-floor 25
    python src/statistics/analyze_cost_matrix.py --fn-cost fixed --fn-value 122.21
    python src/statistics/analyze_cost_matrix.py --with-holdout
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
OOF_PATH = ROOT / "reports" / "uncertainty" / "champion_oof_predictions.csv.gz"
HOLDOUT_PATH = ROOT / "datasets" / "splits" / "simulator_holdout.csv"
CHAMPION_PATH = ROOT / "models" / "fraud_xgboost_equal_budget_sigmoid_calibrated.joblib"
REPORT_DIR = ROOT / "reports" / "cost_sensitivity"

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
REFERENCE_THRESHOLD = 0.50
GRID_POINTS = 600
GRID_LOW = 1e-5
GRID_HIGH = 0.999
# Review costs swept in the sensitivity table, in the dataset's currency unit.
FP_COST_SCENARIOS = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0)


def load_oof_with_amounts() -> tuple[pd.DataFrame, dict]:
    """Join each out-of-fold prediction to the amount of the transaction it scored.

    Returns the frame and a self-check: the join is only correct if the label carried by
    the prediction matches the label of the row the amount was taken from.
    """
    raw = pd.read_csv(DATA_PATH)
    data = raw.drop_duplicates().reset_index(drop=True)
    lookup = pd.DataFrame({
        "source_row_id": np.arange(len(data), dtype="int64"),
        "amount": data["Amount"].to_numpy(dtype="float64"),
        "class_from_dataset": data[TARGET].to_numpy(dtype="int64"),
    })

    oof = pd.read_csv(OOF_PATH)
    frame = oof.merge(lookup, on="source_row_id", how="left", validate="many_to_one")

    unmatched = int(frame["amount"].isna().sum())
    mismatched = int((frame["y_true"] != frame["class_from_dataset"]).sum()) if not unmatched else -1
    check = {
        "rule": ("source_row_id indexes raw.drop_duplicates().reset_index(drop=True); the "
                 "join is correct only if y_true equals the dataset Class of the joined row"),
        "rows": int(len(frame)),
        "unmatched_rows": unmatched,
        "label_mismatches": mismatched,
        "passed": bool(unmatched == 0 and mismatched == 0),
        "deduplicated_rows": int(len(data)),
        "raw_rows": int(len(raw)),
    }
    if not check["passed"]:
        raise SystemExit(f"join self-check failed: {check}")
    return frame.drop(columns=["class_from_dataset"]), check


def fn_costs(amount: np.ndarray, mode: str, fixed_value: float, floor: float) -> np.ndarray:
    """The cost of missing each fraud."""
    if mode == "fixed":
        return np.full(amount.shape, float(fixed_value))
    return np.maximum(amount, float(floor))


def bayes_threshold(c_fp: float, c_fn: float, c_tp: float) -> float:
    """Decide fraud when p*C_fn > (1-p)*C_fp + p*C_tp, i.e. above C_fp/(C_fp+C_fn-C_tp)."""
    denominator = c_fp + c_fn - c_tp
    if denominator <= 0:
        return float("nan")
    return float(c_fp / denominator)


def threshold_grid(extra: list[float]) -> np.ndarray:
    grid = np.geomspace(GRID_LOW, GRID_HIGH, GRID_POINTS)
    finite = [t for t in extra if np.isfinite(t) and 0.0 < t < 1.0]
    return np.unique(np.concatenate([grid, [REFERENCE_THRESHOLD], finite]))


def cost_at(probability: np.ndarray, is_fraud: np.ndarray, cost_fn: np.ndarray,
            threshold: float, c_fp: float, c_tp: float) -> dict:
    """Confusion counts and the money they cost, at one threshold."""
    flagged = probability >= threshold
    tp = flagged & is_fraud
    fp = flagged & ~is_fraud
    fn = ~flagged & is_fraud
    missed_money = float(cost_fn[fn].sum())
    review_money = float(c_fp * int(fp.sum()) + c_tp * int(tp.sum()))
    return {
        "threshold": float(threshold),
        "true_positives": int(tp.sum()),
        "false_positives": int(fp.sum()),
        "false_negatives": int(fn.sum()),
        "true_negatives": int((~flagged & ~is_fraud).sum()),
        "recall": float(tp.sum() / max(1, is_fraud.sum())),
        "precision": float(tp.sum() / flagged.sum()) if flagged.any() else float("nan"),
        "flagged_rows": int(flagged.sum()),
        "missed_fraud_cost": missed_money,
        "review_cost": review_money,
        "total_cost": missed_money + review_money,
    }


def sweep(label: str, probability: np.ndarray, is_fraud: np.ndarray, cost_fn: np.ndarray,
          c_fp: float, c_tp: float, grid: np.ndarray) -> pd.DataFrame:
    rows = [cost_at(probability, is_fraud, cost_fn, t, c_fp, c_tp) | {"partition": label}
            for t in grid]
    return pd.DataFrame(rows)


def summarise(label: str, curve: pd.DataFrame, probability: np.ndarray,
              is_fraud: np.ndarray, cost_fn: np.ndarray, c_fp: float, c_tp: float,
              analytic: float, tolerance: float) -> dict:
    """The decision this curve supports, plus the baselines worth comparing it to.

    The plateau, not the argmin, is what a reader should act on: see the module docstring.
    """
    best = curve.loc[curve.total_cost.idxmin()]
    at_half = cost_at(probability, is_fraud, cost_fn, REFERENCE_THRESHOLD, c_fp, c_tp)
    at_bayes = (cost_at(probability, is_fraud, cost_fn, analytic, c_fp, c_tp)
                if np.isfinite(analytic) and 0.0 < analytic < 1.0 else None)
    within = curve[curve.total_cost <= best.total_cost * (1.0 + tolerance)]
    approve_everything = float(cost_fn[is_fraud].sum())
    review_everything = float(c_fp * int((~is_fraud).sum()) + c_tp * int(is_fraud.sum()))
    return {
        "partition": label,
        "rows": int(len(probability)),
        "frauds": int(is_fraud.sum()),
        "prevalence": float(is_fraud.mean()),
        "mean_fraud_cost": float(cost_fn[is_fraud].mean()),
        "median_fraud_cost": float(np.median(cost_fn[is_fraud])),
        "cost_optimal_threshold": float(best.threshold),
        "cost_at_optimum": float(best.total_cost),
        "recall_at_optimum": float(best.recall),
        "precision_at_optimum": float(best.precision),
        "missed_frauds_at_optimum": int(best.false_negatives),
        "false_alerts_at_optimum": int(best.false_positives),
        "reviews_at_optimum": int(best.flagged_rows),
        "plateau_tolerance": float(tolerance),
        "plateau_low_threshold": float(within.threshold.min()),
        "plateau_high_threshold": float(within.threshold.max()),
        "plateau_width_decades": float(
            np.log10(within.threshold.max() / within.threshold.min())
        ) if within.threshold.min() > 0 else float("nan"),
        "bayes_threshold": float(analytic),
        "bayes_inside_plateau": bool(
            within.threshold.min() <= analytic <= within.threshold.max()
        ) if np.isfinite(analytic) else False,
        "cost_at_bayes_threshold": float(at_bayes["total_cost"]) if at_bayes else float("nan"),
        "excess_cost_of_bayes_pct": float(
            100.0 * (at_bayes["total_cost"] - best.total_cost) / best.total_cost
        ) if at_bayes and best.total_cost > 0 else float("nan"),
        "cost_at_threshold_0_5": float(at_half["total_cost"]),
        "missed_frauds_at_0_5": int(at_half["false_negatives"]),
        "excess_cost_of_0_5_pct": float(
            100.0 * (at_half["total_cost"] - best.total_cost) / best.total_cost
        ) if best.total_cost > 0 else float("nan"),
        "cost_approve_everything": approve_everything,
        "cost_review_everything": review_everything,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fp-cost", type=float, default=3.0,
                        help="cost of one false alert on a legitimate transaction (default 3.0)")
    parser.add_argument("--tp-cost", type=float, default=None,
                        help="cost of reviewing a caught fraud; defaults to --fp-cost")
    parser.add_argument("--fn-cost", choices=("amount", "fixed"), default="amount",
                        help="missing a fraud costs its own Amount (default) or a fixed value")
    parser.add_argument("--fn-value", type=float, default=123.87,
                        help=("the fixed cost of a missed fraud, with --fn-cost fixed; the "
                              "default is the mean fraud Amount of the DEDUPLICATED dataset "
                              "(473 frauds), which is what this script loads - not the 122.21 "
                              "of the raw file (492 frauds)"))
    parser.add_argument("--fn-floor", type=float, default=0.0,
                        help=("minimum cost of a missed fraud; some frauds carry an Amount "
                              "of 0.00 and card-testing frauds precede real ones, so a floor "
                              "above 0 is defensible (default 0.0). The run reports how many "
                              "such frauds the analysed partition holds."))
    parser.add_argument("--plateau-tolerance", type=float, default=0.01,
                        help=("relative cost tolerance defining the plateau of thresholds "
                              "that are as good as the minimum (default 0.01, i.e. 1%%)"))
    parser.add_argument("--with-holdout", action="store_true",
                        help="also score the diagnostic simulator holdout; needs the joblib")
    args = parser.parse_args()
    c_fp = float(args.fp_cost)
    c_tp = c_fp if args.tp_cost is None else float(args.tp_cost)

    for path in (DATA_PATH, OOF_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frame, join_check = load_oof_with_amounts()
    print(f"Out-of-fold predictions : {len(frame):,} rows, join self-check passed")

    unique_rows = frame.drop_duplicates("source_row_id")
    zero_amount_frauds = int(
        (unique_rows.loc[unique_rows.y_true == 1, "amount"] == 0).sum()
    )

    mean_fraud_cost = float(
        fn_costs(frame.loc[frame.y_true == 1, "amount"].to_numpy(),
                 args.fn_cost, args.fn_value, args.fn_floor).mean()
    )
    analytic = bayes_threshold(c_fp, mean_fraud_cost, c_tp)
    grid = threshold_grid([analytic])

    curves, summaries = [], []
    for repeat, group in frame.groupby("repeat", sort=True):
        probability = group["probability"].to_numpy(dtype="float64")
        is_fraud = group["y_true"].to_numpy() == 1
        cost_fn = fn_costs(group["amount"].to_numpy(dtype="float64"),
                           args.fn_cost, args.fn_value, args.fn_floor)
        label = f"oof_repeat_{int(repeat)}"
        curve = sweep(label, probability, is_fraud, cost_fn, c_fp, c_tp, grid)
        curves.append(curve)
        summaries.append(summarise(label, curve, probability, is_fraud, cost_fn, c_fp,
                                   c_tp, analytic, args.plateau_tolerance))

    if args.with_holdout:
        if not (HOLDOUT_PATH.exists() and CHAMPION_PATH.exists()):
            print(f"  --with-holdout skipped: {HOLDOUT_PATH.name} or "
                  f"{CHAMPION_PATH.name} is missing")
        else:
            import joblib
            model = joblib.load(CHAMPION_PATH)
            holdout = pd.read_csv(HOLDOUT_PATH)
            probability = model.predict_proba(holdout[FEATURES])[:, 1]
            is_fraud = holdout[TARGET].to_numpy() == 1
            cost_fn = fn_costs(holdout["Amount"].to_numpy(dtype="float64"),
                               args.fn_cost, args.fn_value, args.fn_floor)
            curve = sweep("holdout", probability, is_fraud, cost_fn, c_fp, c_tp, grid)
            curves.append(curve)
            summaries.append(summarise("holdout", curve, probability, is_fraud, cost_fn,
                                       c_fp, c_tp, analytic, args.plateau_tolerance))

    # How far the decision moves when the one unmeasured input moves.
    sensitivity = []
    for scenario_fp in FP_COST_SCENARIOS:
        scenario_tp = scenario_fp if args.tp_cost is None else c_tp
        scenario_grid = threshold_grid(
            [bayes_threshold(scenario_fp, mean_fraud_cost, scenario_tp)])
        for repeat, group in frame.groupby("repeat", sort=True):
            probability = group["probability"].to_numpy(dtype="float64")
            is_fraud = group["y_true"].to_numpy() == 1
            cost_fn = fn_costs(group["amount"].to_numpy(dtype="float64"),
                               args.fn_cost, args.fn_value, args.fn_floor)
            curve = sweep(f"oof_repeat_{int(repeat)}", probability, is_fraud, cost_fn,
                          scenario_fp, scenario_tp, scenario_grid)
            best = curve.loc[curve.total_cost.idxmin()]
            at_half = cost_at(probability, is_fraud, cost_fn, REFERENCE_THRESHOLD,
                              scenario_fp, scenario_tp)
            sensitivity.append({
                "false_alert_cost": scenario_fp,
                "review_cost_of_caught_fraud": scenario_tp,
                "repeat": int(repeat),
                "bayes_threshold": bayes_threshold(scenario_fp, mean_fraud_cost, scenario_tp),
                "cost_optimal_threshold": float(best.threshold),
                "cost_at_optimum": float(best.total_cost),
                "cost_at_threshold_0_5": float(at_half["total_cost"]),
                "excess_cost_of_0_5_pct": float(
                    100.0 * (at_half["total_cost"] - best.total_cost) / best.total_cost
                ) if best.total_cost > 0 else float("nan"),
            })

    curve_frame = pd.concat(curves, ignore_index=True)
    summary_frame = pd.DataFrame(summaries)
    sensitivity_frame = pd.DataFrame(sensitivity)

    curve_path = REPORT_DIR / "cost_threshold_curve.csv"
    summary_path = REPORT_DIR / "cost_optimal_thresholds.csv"
    sensitivity_path = REPORT_DIR / "cost_matrix_sensitivity.csv"
    curve_frame.to_csv(curve_path, index=False)
    summary_frame.to_csv(summary_path, index=False)
    sensitivity_frame.to_csv(sensitivity_path, index=False)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "what_this_is": ("cost-sensitive threshold analysis of the champion; no model is "
                         "loaded for the out-of-fold path and nothing is retrained"),
        "predictions": OOF_PATH.relative_to(ROOT).as_posix(),
        "dataset": DATA_PATH.relative_to(ROOT).as_posix(),
        "cost_matrix": {
            "false_alert_cost_C_fp": c_fp,
            "caught_fraud_review_cost_C_tp": c_tp,
            "missed_fraud_cost_C_fn": (f"the transaction's own Amount, floored at "
                                       f"{args.fn_floor}") if args.fn_cost == "amount"
                                      else args.fn_value,
            "correct_pass_cost": 0.0,
            "mean_missed_fraud_cost": mean_fraud_cost,
            "bayes_threshold": analytic,
            "bayes_rule": "t* = C_fp / (C_fp + C_fn - C_tp), valid only for calibrated probabilities",
        },
        "join_self_check": join_check,
        "threshold_grid": {"points": int(len(grid)), "low": GRID_LOW, "high": GRID_HIGH,
                           "includes": [REFERENCE_THRESHOLD, analytic]},
        "limitations": [
            "C_fp is not measured anywhere in this project. It must come from the risk "
            "owner, and every euro figure here is conditional on it; that is what the "
            "sensitivity table is for.",
            "Amount is a proxy for the loss, not the loss: it models no chargeback, no "
            "partial recovery and no customer attrition.",
            f"With the default floor of 0, the {zero_amount_frauds} frauds of 0.00 in this "
            "partition are free to miss, which is wrong - they are typically card-testing "
            "transactions that precede real fraud. Use --fn-floor to price them.",
            "Out-of-fold predictions over the training partition: these are scenarios on "
            "that partition, not guaranteed counts on a future period.",
            "A single cost scalar collapses the three-objective Pareto front of "
            "reports/threshold_analysis/ into one number, which hides the trade-offs that "
            "front was built to show. The two views are complementary, not substitutes.",
            "The exact cost-minimising threshold is unstable across repeats, because "
            "Amount-weighted costs are dominated by a few large frauds. Read the plateau "
            "and the cost at the Bayes threshold; do not deploy the argmin.",
            "The Bayes threshold is only meaningful because the champion is calibrated "
            "(sigmoid); on uncalibrated scores the analytic value would be meaningless.",
            "No independent final evaluation has been run; see "
            "reports/evaluation/final_independent_evaluation_protocol.md.",
        ],
        "outputs": [curve_path.relative_to(ROOT).as_posix(),
                    summary_path.relative_to(ROOT).as_posix(),
                    sensitivity_path.relative_to(ROOT).as_posix()],
    }
    metadata_path = REPORT_DIR / "cost_matrix_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(f"\nCost matrix: C_fp={c_fp}, C_tp={c_tp}, "
          f"C_fn={'Amount' if args.fn_cost == 'amount' else args.fn_value}"
          f"{f' floored at {args.fn_floor}' if args.fn_cost == 'amount' else ''}")
    print(f"Mean cost of a missed fraud : {mean_fraud_cost:.2f}")
    print(f"Bayes threshold             : {analytic:.6f}\n")
    print(summary_frame[["partition", "cost_optimal_threshold", "plateau_low_threshold",
                         "plateau_high_threshold", "bayes_inside_plateau",
                         "cost_at_optimum", "cost_at_bayes_threshold",
                         "cost_at_threshold_0_5", "excess_cost_of_0_5_pct"]]
          .to_string(index=False))
    print("\nRead the plateau, not the argmin: inside it the total cost varies by less "
          f"than {100 * args.plateau_tolerance:.3g}%, so the exact minimum is sample noise.")
    print("\nSensitivity to the unmeasured review cost (mean over repeats):")
    print(sensitivity_frame.groupby("false_alert_cost")
          [["bayes_threshold", "cost_optimal_threshold", "excess_cost_of_0_5_pct"]]
          .mean().round(6).to_string())
    print(f"\nWritten to {REPORT_DIR.relative_to(ROOT).as_posix()}/")


if __name__ == "__main__":
    main()
