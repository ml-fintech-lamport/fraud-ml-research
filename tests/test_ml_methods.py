"""Tests for the ML analysis code, as opposed to the serving contract.

These target the claims the written reports rest on, not incidental implementation:

  * the conformal coverage guarantee actually holds on exchangeable data - this is the
    headline claim of reports/uncertainty/, and if it ever stopped holding every
    operating-point table in that folder would be wrong;
  * the routing accounting cannot lose or double-count a fraud;
  * Holm adjustment is monotone and never reports a smaller p-value than the raw one;
  * resampling changes the training fold in the way the strategy name promises - the
    leakage question the imbalance report turns on;
  * the figure window never hides the rows a figure is about.

Run from the repository root:

    python -m pytest tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from statistics_pkg_shim import holm_adjust  # noqa: E402  (shim resolves the module path)
from uncertainty.conformal_review_routing import (  # noqa: E402
    conformal_outcome, mondrian_quantiles, score_routing,
)


# --------------------------------------------------------------------------- conformal

def _exchangeable_sample(rng, n: int, prevalence: float = 0.02):
    """Labels drawn from a score, so calibration and evaluation rows are exchangeable."""
    score = rng.normal(size=n)
    probability = 1.0 / (1.0 + np.exp(-(score * 2.5 - 3.9)))
    probability = probability * (prevalence / probability.mean())
    y = (rng.random(n) < probability).astype(int)
    return probability, y


@pytest.mark.parametrize("alpha_fraud", [0.05, 0.10, 0.20])
def test_conformal_coverage_holds_for_the_fraud_class(alpha_fraud):
    """Empirical fraud coverage must reach 1 - alpha_fraud, averaged over splits.

    This is the guarantee every table in reports/uncertainty/ is built on. It is a
    finite-sample statement, so a single split can fall below; the average over many
    independent splits may not.
    """
    rng = np.random.default_rng(20261218)
    covered = []
    for _ in range(60):
        probability, y = _exchangeable_sample(rng, 8000, prevalence=0.05)
        half = len(y) // 2
        q_legit, q_fraud = mondrian_quantiles(
            probability[:half], y[:half], alpha_fraud, 0.05)
        outcome = conformal_outcome(probability[half:], q_legit, q_fraud)
        y_eval = y[half:]
        # The fraud label is in the set unless the row was auto-approved as {0}.
        in_set = outcome[y_eval == 1] != 0
        if len(in_set):
            covered.append(in_set.mean())
    assert np.mean(covered) >= 1 - alpha_fraud - 0.02, (
        f"delivered {np.mean(covered):.4f}, promised {1 - alpha_fraud:.4f}")


def test_conformal_quantile_is_unattainable_when_the_sample_is_too_small():
    """With few frauds, a small alpha cannot be reached and must report +inf.

    Silently clipping instead would promise coverage the calibration sample cannot
    support - the failure mode that makes a guarantee decorative.
    """
    probability = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1])
    y = np.array([1, 1, 1, 0, 0, 0])
    _, q_fraud = mondrian_quantiles(probability, y, alpha_fraud=0.01, alpha_legitimate=0.5)
    assert np.isinf(q_fraud)
    # 1/(3+1) = 0.25 is the finest attainable rate for three calibration frauds.
    _, attainable = mondrian_quantiles(probability, y, 0.25, 0.5)
    assert np.isfinite(attainable)


def test_conformal_outcome_covers_the_four_cases():
    probability = np.array([0.001, 0.999, 0.5, 0.5])
    # q_legit small, q_fraud small -> only extremes are decided automatically
    outcome = conformal_outcome(probability, q_legit=0.01, q_fraud=0.01)
    assert outcome[0] == 0          # {0}: auto-approve
    assert outcome[1] == 1          # {1}: auto-act
    assert outcome[2] == 2          # {} : neither plausible -> review
    # Widening both quantiles makes the middle ambiguous rather than empty.
    both = conformal_outcome(np.array([0.5]), q_legit=0.9, q_fraud=0.9)
    assert both[0] == 2             # {0,1}: ambiguous -> review


def test_a_looser_legitimate_quantile_never_shrinks_the_approved_set():
    """Monotonicity: relaxing alpha_legitimate can only approve more rows, never fewer."""
    probability = np.linspace(0.0, 1.0, 501)
    approved = [
        int((conformal_outcome(probability, q_legit=q, q_fraud=0.01) == 0).sum())
        for q in (0.001, 0.01, 0.1, 0.5)
    ]
    assert approved == sorted(approved)


# ----------------------------------------------------------------------- routing maths

def test_routing_accounting_conserves_every_fraud():
    """Auto-flagged + reviewed + silently approved must equal the frauds present."""
    rng = np.random.default_rng(7)
    for _ in range(50):
        n = 500
        y = (rng.random(n) < 0.1).astype(int)
        review_mask = rng.random(n) < 0.2
        auto_flag = rng.random(n) < 0.3
        row = score_routing(y, review_mask, auto_flag)
        assert (row["frauds_auto_flagged"] + row["frauds_in_review"]
                + row["frauds_silently_approved"]) == int(y.sum())
        assert 0.0 <= row["fraud_capture_including_review"] <= 1.0


def test_a_reviewed_row_is_never_also_counted_as_auto_flagged():
    """Review wins over the auto decision, so the two buckets cannot overlap."""
    y = np.array([1, 1, 0, 0])
    review_mask = np.array([True, False, True, False])
    auto_flag = np.array([True, True, True, True])
    row = score_routing(y, review_mask, auto_flag)
    assert row["frauds_in_review"] == 1
    assert row["frauds_auto_flagged"] == 1
    assert row["legitimate_in_review"] == 1
    # Only the single non-reviewed legitimate row can be a false automatic alert.
    assert row["false_auto_flags_per_100k"] == pytest.approx(1 / 4 * 100_000)


# ------------------------------------------------------------------ multiple-comparison

def test_holm_is_monotone_and_never_optimistic():
    raw = [0.001, 0.008, 0.039, 0.041, 0.9]
    adjusted = holm_adjust(raw)
    assert all(a >= r for a, r in zip(adjusted, raw)), "Holm must not lower a p-value"
    ordered = [adjusted[i] for i in np.argsort(raw)]
    assert ordered == sorted(ordered), "adjusted values must not decrease with raw rank"
    assert adjusted[0] == pytest.approx(0.005)      # 0.001 * 5
    assert all(a <= 1.0 for a in adjusted)


def test_holm_handles_a_single_comparison():
    assert holm_adjust([0.03])[0] == pytest.approx(0.03)


# ------------------------------------------------------------------------- resampling

from benchmarking.compare_imbalance_strategies import (  # noqa: E402
    make_sampler, resample_training_fold,
)


def _imbalanced_fold(rng, n=4000, prevalence=0.01):
    X = rng.normal(size=(n, 6))
    y = np.zeros(n, dtype=int)
    frauds = rng.choice(n, size=max(2, int(n * prevalence)), replace=False)
    y[frauds] = 1
    X[frauds] += 2.5          # give the minority class somewhere to interpolate
    return X, pd.Series(y)


def test_no_resampling_returns_the_fold_untouched():
    rng = np.random.default_rng(3)
    X, y = _imbalanced_fold(rng)
    X_out, y_out, _ = resample_training_fold("none", X, y, seed=0)
    assert X_out.shape == X.shape
    assert int(np.asarray(y_out).sum()) == int(y.sum())
    assert make_sampler("none", 0) is None


def test_undersampling_reaches_the_requested_class_ratio():
    rng = np.random.default_rng(11)
    X, y = _imbalanced_fold(rng)
    _, y_balanced, _ = resample_training_fold("under_1.00", X, y, seed=0)
    y_balanced = np.asarray(y_balanced)
    assert y_balanced.sum() == (y_balanced == 0).sum(), "1.00 must equalise the classes"
    assert y_balanced.sum() == int(y.sum()), "under-sampling must not invent frauds"

    _, y_tenth, _ = resample_training_fold("under_0.10", X, y, seed=0)
    y_tenth = np.asarray(y_tenth)
    assert y_tenth.sum() / (y_tenth == 0).sum() == pytest.approx(0.10, abs=0.01)


def test_oversampling_adds_frauds_and_keeps_every_legitimate_row():
    rng = np.random.default_rng(5)
    X, y = _imbalanced_fold(rng)
    X_out, y_out, _ = resample_training_fold("smote_0.10", X, y, seed=0)
    y_out = np.asarray(y_out)
    assert y_out.sum() > int(y.sum()), "SMOTE must synthesise minority rows"
    assert (y_out == 0).sum() == int((np.asarray(y) == 0).sum()), (
        "SMOTE must not remove majority rows")
    assert X_out.shape[1] == X.shape[1], "resampling must not change the feature count"


def test_resampling_is_deterministic_for_a_given_seed():
    """Reproducibility: the imbalance report's numbers must be re-derivable."""
    rng = np.random.default_rng(2)
    X, y = _imbalanced_fold(rng)
    first, y_first, _ = resample_training_fold("smote_1.00", X, y, seed=42)
    second, y_second, _ = resample_training_fold("smote_1.00", X, y, seed=42)
    assert np.array_equal(first, second)
    assert np.array_equal(np.asarray(y_first), np.asarray(y_second))


# ---------------------------------------------------------------- generalisation / viz

from validation.generalization_protocol import build_fraud_groups  # noqa: E402
from visualization.project_feature_space import error_category, readable_limits  # noqa: E402


def test_fraud_bursts_become_connected_components():
    """Two tight clusters of frauds plus a lone one must give three groups."""
    frauds = np.array([
        [0.0, 0.0], [0.1, 0.1], [0.2, 0.0],      # burst A
        [40.0, 40.0], [40.1, 40.0],              # burst B
        [90.0, 90.0],                            # isolated
    ])
    legit = np.array([[200.0, 200.0], [210.0, 205.0]])
    features = np.vstack([frauds, legit])
    y = np.array([1, 1, 1, 1, 1, 1, 0, 0])
    times = np.arange(len(y), dtype=float)
    labels, info = build_fraud_groups(features, y, times)
    fraud_labels = labels[y == 1]
    assert len(np.unique(fraud_labels)) == 3, "expected burst A, burst B and the loner"
    assert fraud_labels[0] == fraud_labels[1] == fraud_labels[2]
    assert fraud_labels[3] == fraud_labels[4]
    assert fraud_labels[5] not in (fraud_labels[0], fraud_labels[3])
    assert info["fraud_groups"] == 3
    # Legitimate rows must each stand alone: grouping them would move them between folds.
    assert len(np.unique(labels[y == 0])) == 2


def test_error_category_maps_the_four_outcomes():
    y = np.array([0, 0, 1, 1])
    probability = np.array([0.01, 0.99, 0.99, 0.01])
    assert list(error_category(y, probability)) == [
        "true_negative", "false_alert", "fraud_caught", "fraud_missed"]


def test_the_figure_window_never_hides_the_rows_the_figure_is_about():
    """Extreme majority points may be clipped; the highlighted class may never be."""
    rng = np.random.default_rng(1)
    coords = rng.normal(size=(2000, 2))
    coords[0] = [1e6, 1e6]            # one absurd outlier, to be clipped
    keep_visible = np.zeros(2000, dtype=bool)
    keep_visible[[5, 6, 7]] = True
    coords[5] = [-80.0, -80.0]        # a highlighted point far from the mass
    (x_low, x_high), (y_low, y_high), hidden = readable_limits(coords, keep_visible)
    inside = ((coords[keep_visible, 0] >= x_low) & (coords[keep_visible, 0] <= x_high)
              & (coords[keep_visible, 1] >= y_low) & (coords[keep_visible, 1] <= y_high))
    assert inside.all(), "a highlighted point was clipped out of the figure"
    assert hidden >= 1, "the absurd outlier should have been excluded from the window"


# ------------------------------------------------------------------------- cost matrix

from statistics_pkg_shim import (  # noqa: E402  (shim resolves the shadowed package)
    analyze_cost_matrix as cost_matrix,
    bayes_threshold, cost_at, fn_costs, load_oof_with_amounts,
)


def _write_cost_fixture(tmp_path, misaligned: bool):
    """A tiny dataset with one exact duplicate, plus predictions keyed on row ids.

    source_row_id indexes the DEDUPLICATED frame. With misaligned=True the ids are keyed
    on the raw frame instead, which is the defect this fixture exists to provoke: every
    id past the duplicate then points at the wrong transaction.
    """
    raw = pd.DataFrame({
        "V1": [0.1, 0.1, 0.2, 0.3, 0.4, 0.5],
        "Amount": [10.0, 10.0, 20.0, 30.0, 40.0, 50.0],
        "Class": [0, 0, 0, 1, 0, 0],
    })
    data_path = tmp_path / "data.csv"
    raw.to_csv(data_path, index=False)

    deduplicated = raw.drop_duplicates().reset_index(drop=True)
    source = raw if misaligned else deduplicated
    # Only ids the deduplicated lookup covers, so the misaligned case is caught by the
    # label check and not merely by an id falling off the end of the frame.
    n = len(deduplicated)
    oof = pd.DataFrame({
        "model": "xgboost_champion",
        "repeat": 1,
        "fold": 1,
        "seed": 1,
        "source_row_id": np.arange(n),
        "y_true": source["Class"].to_numpy()[:n],
        "probability": np.linspace(0.01, 0.9, n),
        "uncertainty": 0.0,
        "fit_seconds": 1.0,
    })
    oof_path = tmp_path / "oof.csv.gz"
    oof.to_csv(oof_path, index=False)
    return data_path, oof_path


def test_the_join_self_check_accepts_ids_keyed_on_the_deduplicated_frame(tmp_path, monkeypatch):
    data_path, oof_path = _write_cost_fixture(tmp_path, misaligned=False)
    monkeypatch.setattr(cost_matrix, "DATA_PATH", data_path)
    monkeypatch.setattr(cost_matrix, "OOF_PATH", oof_path)

    frame, check = load_oof_with_amounts()
    assert check["passed"]
    assert check["label_mismatches"] == 0
    assert check["raw_rows"] == 6 and check["deduplicated_rows"] == 5
    assert check["unmatched_rows"] == 0
    # The fraud is row 2 of the deduplicated frame and carries its own amount.
    assert frame.loc[frame.y_true == 1, "amount"].tolist() == [30.0]


def test_the_join_self_check_rejects_ids_keyed_on_the_raw_frame(tmp_path, monkeypatch):
    """The misalignment is silent in the data and must be caught, not assumed away.

    Every id here resolves, so only the label comparison can detect the shift: drop that
    comparison from the self-check and this test is what notices.
    """
    data_path, oof_path = _write_cost_fixture(tmp_path, misaligned=True)
    monkeypatch.setattr(cost_matrix, "DATA_PATH", data_path)
    monkeypatch.setattr(cost_matrix, "OOF_PATH", oof_path)

    with pytest.raises(SystemExit, match="join self-check failed"):
        load_oof_with_amounts()


@pytest.mark.parametrize("c_fp,c_fn,c_tp", [(3.0, 120.0, 3.0), (1.0, 50.0, 0.0),
                                            (10.0, 10.0, 2.0)])
def test_bayes_threshold_is_the_point_where_the_two_decisions_cost_the_same(c_fp, c_fn, c_tp):
    """t* must be the indifference point of the rule it claims to implement."""
    t = bayes_threshold(c_fp, c_fn, c_tp)
    cost_of_flagging = (1.0 - t) * c_fp + t * c_tp
    cost_of_passing = t * c_fn
    assert cost_of_flagging == pytest.approx(cost_of_passing)


def test_cost_accounting_conserves_every_row_and_every_euro():
    probability = np.array([0.01, 0.20, 0.60, 0.95, 0.05])
    is_fraud = np.array([False, True, False, True, True])
    cost_fn = np.array([0.0, 40.0, 0.0, 500.0, 7.0])

    result = cost_at(probability, is_fraud, cost_fn, 0.5, c_fp=3.0, c_tp=3.0)

    counted = (result["true_positives"] + result["false_positives"]
               + result["false_negatives"] + result["true_negatives"])
    assert counted == len(probability)
    assert result["flagged_rows"] == result["true_positives"] + result["false_positives"]
    # Only the two frauds below the threshold are lost, and only the flagged rows reviewed.
    assert result["missed_fraud_cost"] == pytest.approx(47.0)
    assert result["review_cost"] == pytest.approx(3.0 * result["flagged_rows"])
    assert result["total_cost"] == pytest.approx(result["missed_fraud_cost"]
                                                 + result["review_cost"])


def test_raising_the_threshold_never_recovers_missed_fraud_money():
    """Monotonicity: a stricter cut can only lose more money to missed fraud."""
    rng = np.random.default_rng(7)
    probability = rng.random(500)
    is_fraud = rng.random(500) < 0.1
    cost_fn = rng.gamma(2.0, 50.0, size=500)

    missed = [cost_at(probability, is_fraud, cost_fn, t, 3.0, 3.0)["missed_fraud_cost"]
              for t in np.linspace(0.01, 0.99, 25)]
    assert all(b >= a for a, b in zip(missed, missed[1:]))


def test_the_fraud_cost_floor_prices_the_zero_euro_frauds():
    amount = np.array([0.0, 5.0, 100.0])
    assert fn_costs(amount, "amount", 0.0, 0.0).tolist() == [0.0, 5.0, 100.0]
    assert fn_costs(amount, "amount", 0.0, 25.0).tolist() == [25.0, 25.0, 100.0]
    assert fn_costs(amount, "fixed", 122.21, 25.0).tolist() == [122.21, 122.21, 122.21]
