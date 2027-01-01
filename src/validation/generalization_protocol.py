"""Generalisation protocol: does the fraud model predict, or does it memorise?

The repeated stratified CV used in `src/benchmarking/benchmark_models.py` answers
"how well does the model score held-out rows", but it cannot by itself rule out
three failure modes that a rare-event dataset invites:

  1. exact-duplicate lookup   - identical feature vectors on both sides of a fold;
  2. near-duplicate leakage   - fraud bursts (same card attacked repeatedly within
                                minutes) whose near-identical rows straddle folds;
  3. a leakage pathway        - any route by which the label is recoverable from
                                the features for reasons unrelated to fraud.

This script runs four protocols on the same data and models so the three failure
modes become measurable instead of assumed:

  A_random_cv   stratified 5-fold, shuffled. Reproduces the current protocol.
  D_grouped_cv  stratified GROUP 5-fold. Near-duplicate frauds are linked into
                groups and never straddle a fold, so burst memorisation cannot
                pay off. Compare against A: a large drop means A was inflated.
  C_temporal    expanding-window split over the 48 h of `Time`. Trains on the
                past, scores the future. The only protocol that matches how the
                service will actually be used.
  E_permuted    negative control. Labels are shuffled, destroying any genuine
                signal while preserving every duplicate, every near-duplicate and
                every column. PR-AUC must fall to the fraud prevalence and
                ROC-AUC to 0.5. If it does not, a leakage pathway exists.

Protocol A additionally records training-set PR-AUC, so the optimism gap
(train minus validation) is reported rather than inferred.

`Time` is used to build protocol C and to describe fraud bursts. It is never a
model feature, matching the v1 contract in `docs/dataset-and-feature-decisions.md`.

Run from the repository root:

    python src/validation/generalization_protocol.py
"""
from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
REPORT_DIR = ROOT / "reports" / "validation"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
RANDOM_STATE = 42
N_SPLITS = 5
THRESHOLD = 0.50

# Two frauds count as near-duplicates when their standardised 29-feature vectors
# are closer than this. 1.0 is well inside the legitimate-traffic nearest-neighbour
# distance, so the groups it builds are genuine bursts, not ordinary neighbours.
NEAR_DUPLICATE_DISTANCE = 1.0


def build_models(seed: int, imbalance_ratio: float) -> dict[str, object]:
    """Same three configurations as the main benchmark, so numbers are comparable."""
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced", max_iter=2000, random_state=seed
            )),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=40, max_depth=14, min_samples_leaf=3, max_samples=0.35,
            class_weight="balanced_subsample", n_jobs=4, random_state=seed,
        ),
        "xgboost": XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            n_estimators=200, learning_rate=0.05, max_depth=4, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            scale_pos_weight=imbalance_ratio, n_jobs=4, random_state=seed, verbosity=0,
        ),
    }


def describe_duplicates(raw: pd.DataFrame, modelling: pd.DataFrame) -> dict:
    """Count the duplicate rows that survive the pipeline's full-row deduplication."""
    feature_dups = int(modelling.duplicated(subset=FEATURES).sum())
    fraud_feature_dups = int(
        modelling[modelling[TARGET] == 1].duplicated(subset=FEATURES).sum()
    )
    sizes = modelling.groupby(FEATURES, sort=False, observed=True).size()
    repeated = sizes[sizes > 1]
    return {
        "rows_raw": int(len(raw)),
        "rows_after_full_row_deduplication": int(len(modelling)),
        "full_row_duplicates_removed": int(len(raw) - len(modelling)),
        "rows_still_duplicated_on_features_only": feature_dups,
        "distinct_repeated_feature_vectors": int(len(repeated)),
        "rows_covered_by_repeated_feature_vectors": int(repeated.sum()),
        "fraud_rows_still_duplicated_on_features": fraud_feature_dups,
        "note": (
            "Full-row deduplication keeps rows that differ only in Time. Those rows "
            "can put an identical feature vector on both sides of a random fold. "
            "The count of such rows that are frauds is the number that could inflate "
            "recall; when it is 0 the exact-lookup route affects the negative class only."
        ),
    }


def build_fraud_groups(
    features_scaled: np.ndarray, y: np.ndarray, times: np.ndarray
) -> tuple[np.ndarray, dict]:
    """Link near-duplicate frauds into groups for the group-aware protocol.

    Every legitimate row becomes its own group; frauds within
    NEAR_DUPLICATE_DISTANCE of each other share one, via connected components,
    so a whole burst lands in the same fold.
    """
    fraud_idx = np.where(y == 1)[0]
    neighbours = NearestNeighbors(radius=NEAR_DUPLICATE_DISTANCE).fit(
        features_scaled[fraud_idx]
    )
    graph = neighbours.radius_neighbors_graph(
        features_scaled[fraud_idx], mode="connectivity"
    )
    n_components, component = connected_components(graph, directed=False)

    groups = np.arange(len(y)) + 10_000_000
    groups[fraud_idx] = component

    sizes = np.bincount(component)
    multi = sizes[sizes > 1]
    fraud_times = times[fraud_idx]
    _, nearest = NearestNeighbors(n_neighbors=2).fit(
        features_scaled[fraud_idx]
    ).kneighbors(features_scaled[fraud_idx])
    time_gap = np.abs(fraud_times - fraud_times[nearest[:, 1]])
    in_burst = np.isin(component, np.where(sizes > 1)[0])

    stats = {
        "near_duplicate_distance_threshold": NEAR_DUPLICATE_DISTANCE,
        "frauds": int(len(fraud_idx)),
        "fraud_groups": int(n_components),
        "groups_holding_more_than_one_fraud": int((sizes > 1).sum()),
        "frauds_inside_a_multi_fraud_group": int(multi.sum()),
        "largest_group": int(sizes.max()),
        "median_time_gap_seconds_within_bursts": (
            float(np.median(time_gap[in_burst])) if in_burst.any() else None
        ),
        "share_of_burst_twins_within_one_hour": (
            float((time_gap[in_burst] < 3600).mean()) if in_burst.any() else None
        ),
    }
    return groups, stats


def evaluate(
    protocol: str,
    splits: list[tuple[np.ndarray, np.ndarray]],
    X: pd.DataFrame,
    y: pd.Series,
    records: list[dict],
    score_training_set: bool = False,
) -> None:
    for fold_number, (fit_idx, valid_idx) in enumerate(splits):
        X_fit, X_valid = X.iloc[fit_idx], X.iloc[valid_idx]
        y_fit, y_valid = y.iloc[fit_idx], y.iloc[valid_idx]
        if y_fit.sum() == 0 or y_valid.sum() == 0:
            print(f"  [{protocol}] fold {fold_number}: skipped, a side holds no fraud",
                  flush=True)
            continue
        imbalance_ratio = float((y_fit == 0).sum() / (y_fit == 1).sum())

        for name, model in build_models(RANDOM_STATE + fold_number, imbalance_ratio).items():
            started = time.perf_counter()
            model.fit(X_fit, y_fit)
            scores = model.predict_proba(X_valid)[:, 1]
            fit_seconds = time.perf_counter() - started
            predictions = (scores >= THRESHOLD).astype(int)

            record = {
                "protocol": protocol,
                "fold": fold_number,
                "model": name,
                "rows_train": int(len(fit_idx)),
                "rows_valid": int(len(valid_idx)),
                "frauds_train": int(y_fit.sum()),
                "frauds_valid": int(y_valid.sum()),
                "pr_auc_average_precision": float(average_precision_score(y_valid, scores)),
                "roc_auc": float(roc_auc_score(y_valid, scores)),
                "recall_at_0_5": float(recall_score(y_valid, predictions, zero_division=0)),
                "precision_at_0_5": float(precision_score(y_valid, predictions, zero_division=0)),
                "fit_seconds": round(fit_seconds, 2),
            }
            if score_training_set:
                record["pr_auc_training_set"] = float(
                    average_precision_score(y_fit, model.predict_proba(X_fit)[:, 1])
                )
            records.append(record)
            print(
                f"  [{protocol}] fold {fold_number} {name:<20} "
                f"PR-AUC={record['pr_auc_average_precision']:.4f} "
                f"ROC-AUC={record['roc_auc']:.4f} "
                f"recall@0.5={record['recall_at_0_5']:.3f} ({fit_seconds:.1f}s)",
                flush=True,
            )


def main() -> None:
    warnings.filterwarnings("ignore")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    raw = pd.read_csv(DATA_PATH)
    data = raw.drop_duplicates().reset_index(drop=True)
    X = data[FEATURES]
    y = data[TARGET].astype(int)
    times = data["Time"].to_numpy()

    duplicate_stats = describe_duplicates(raw, data)
    print(json.dumps(duplicate_stats, indent=2), flush=True)

    features_scaled = StandardScaler().fit_transform(X.to_numpy(dtype=np.float64))
    groups, group_stats = build_fraud_groups(features_scaled, y.to_numpy(), times)
    print(json.dumps(group_stats, indent=2), flush=True)

    records: list[dict] = []

    print("\n== A_random_cv: stratified 5-fold, the current protocol ==", flush=True)
    evaluate(
        "A_random_cv",
        list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(X, y)),
        X, y, records, score_training_set=True,
    )

    print("\n== D_grouped_cv: fraud bursts never straddle a fold ==", flush=True)
    evaluate(
        "D_grouped_cv",
        list(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
             .split(X, y, groups)),
        X, y, records,
    )

    print("\n== C_temporal: train on the past, score the future ==", flush=True)
    order = np.argsort(times, kind="stable")
    temporal_splits = []
    for fraction in (0.5, 0.6, 0.7, 0.8):
        cut = int(len(order) * fraction)
        nxt = int(len(order) * (fraction + 0.1))
        temporal_splits.append((order[:cut], order[cut:nxt]))
    evaluate("C_temporal", temporal_splits, X, y, records)

    print("\n== E_permuted: negative control, labels shuffled ==", flush=True)
    rng = np.random.default_rng(RANDOM_STATE)
    y_permuted = pd.Series(rng.permutation(y.to_numpy()), index=y.index)
    evaluate(
        "E_permuted",
        list(StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE).split(X, y_permuted))[:2],
        X, y_permuted, records,
    )

    results = pd.DataFrame(records)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    folds_path = REPORT_DIR / "generalization_protocol_folds.csv"
    results.to_csv(folds_path, index=False)

    aggregations = {
        "pr_auc_mean": ("pr_auc_average_precision", "mean"),
        "pr_auc_std": ("pr_auc_average_precision", "std"),
        "roc_auc_mean": ("roc_auc", "mean"),
        "recall_at_0_5_mean": ("recall_at_0_5", "mean"),
        "precision_at_0_5_mean": ("precision_at_0_5", "mean"),
        "folds": ("fold", "count"),
    }
    if "pr_auc_training_set" in results.columns:
        aggregations["pr_auc_training_set_mean"] = ("pr_auc_training_set", "mean")
    summary = results.groupby(["protocol", "model"], as_index=False).agg(**aggregations)
    summary_path = REPORT_DIR / "generalization_protocol_summary.csv"
    summary.to_csv(summary_path, index=False)

    prevalence = float(y.mean())
    permuted = summary[summary.protocol == "E_permuted"]
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "creditcard.csv",
        "features": FEATURES,
        "target": TARGET,
        "time_column_used_for": "protocol C splits and burst description only; never a model feature",
        "fraud_prevalence_after_deduplication": prevalence,
        "duplicates": duplicate_stats,
        "fraud_near_duplicate_groups": group_stats,
        "protocols": {
            "A_random_cv": f"StratifiedKFold({N_SPLITS}, shuffle=True, random_state={RANDOM_STATE})",
            "D_grouped_cv": f"StratifiedGroupKFold({N_SPLITS}) with near-duplicate fraud groups",
            "C_temporal": "expanding window over Time at 50/60/70/80% cut points, next 10% scored",
            "E_permuted": "labels permuted, StratifiedKFold(3), first 2 folds",
        },
        "negative_control_check": {
            "expected_pr_auc": prevalence,
            "observed_pr_auc_by_model": permuted.set_index("model")["pr_auc_mean"].to_dict(),
            "expected_roc_auc": 0.5,
            "observed_roc_auc_by_model": permuted.set_index("model")["roc_auc_mean"].to_dict(),
        },
        "limitations": [
            "Protocol C spans only the 48 hours present in this dataset, so it measures "
            "burst separation and short-horizon drift, not long-horizon concept drift.",
            "Each temporal window holds few frauds, so protocol C fold-to-fold variance is large.",
            "Protocol D removes the advantage of near-duplicate frauds; it does not remove "
            "whatever the models share with the legitimate rows around them.",
            "These protocols compare protocols, not tuned configurations, and none of them "
            "replaces an independent final evaluation on untouched data.",
        ],
        "outputs": [folds_path.relative_to(ROOT).as_posix(),
                    summary_path.relative_to(ROOT).as_posix()],
    }
    metadata_path = REPORT_DIR / "generalization_protocol_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n\nMean PR-AUC by protocol and model:")
    print(summary.pivot(index="model", columns="protocol",
                        values="pr_auc_mean").round(4).to_string())
    print(f"\nFold results: {folds_path}")
    print(f"Summary: {summary_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
