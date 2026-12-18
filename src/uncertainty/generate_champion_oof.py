"""Out-of-fold predictions for the CHAMPION configuration, for the review scenarios.

Why this is needed
------------------
`reports/threshold_analysis/calibrated_oof_predictions.csv.gz` was produced by
`src/statistics/analyze_threshold_tradeoffs.py`, which hard-codes the November
configurations (XGBoost `n_estimators=250, max_depth=3`). The champion declared in
`reports/model_selection/champion_decision.md` is the *equal-budget* configuration
(`n_estimators=200, subsample=0.85, reg_lambda=10.0, min_child_weight=5,
colsample_bytree=0.85`). The published review scenarios therefore describe a model the
team is not deploying.

That matters here specifically, because the two artefacts differ sharply on the quantity
the review queue is ranked by: the equal-budget sigmoid artefact leaves 93.2% of rows
tied on the disagreement score (`reports/calibration/equal_budget_calibration_comparison.csv`),
the November one only 3.4%. Routing conclusions drawn from the wrong artefact would be
backwards.

This script regenerates out-of-fold probabilities and disagreement uncertainty for the
champion configuration on the same shared protocol, writing a file with the same columns
as the original so both can be analysed by the same code.

Run from the repository root (about 20 minutes):

    python src/uncertainty/generate_champion_oof.py
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     train_test_split)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "creditcard.csv"
OUT = ROOT / "reports/uncertainty/champion_oof_predictions.csv.gz"
META = ROOT / "reports/uncertainty/champion_oof_metadata.json"

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
SEED = 42
TEST_SIZE = 0.20
OUTER_FOLDS, OUTER_REPEATS = 5, 3
INNER_FOLDS = 3

# reports/benchmarks/equal_budget_tuning/equal_budget_tuning_metadata.json
CHAMPION_PARAMS = {
    "subsample": 0.85, "reg_lambda": 10.0, "n_estimators": 200,
    "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.1,
    "colsample_bytree": 0.85,
}


def build_model(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        **CHAMPION_PARAMS,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist", eval_metric="aucpr",
        n_jobs=4, random_state=SEED,
    )


def main() -> None:
    raw = pd.read_csv(DATA)
    data = raw.drop_duplicates().reset_index(drop=True)
    X_all, y_all = data[FEATURES], data[TARGET].astype(int)
    row_ids = data.index.to_numpy()
    # Identical split to every other script, so source_row_id stays comparable.
    train_ids, _ = train_test_split(
        row_ids, test_size=TEST_SIZE, random_state=SEED, stratify=y_all)
    X_train = X_all.iloc[train_ids].reset_index(drop=True)
    y_train = y_all.iloc[train_ids].reset_index(drop=True)
    source_ids = row_ids[train_ids]
    print(f"training partition: {len(X_train)} rows, {int(y_train.sum())} frauds", flush=True)

    outer = RepeatedStratifiedKFold(n_splits=OUTER_FOLDS, n_repeats=OUTER_REPEATS,
                                    random_state=SEED)
    rows: list[dict] = []
    started_all = time.perf_counter()

    for index, (fit_idx, valid_idx) in enumerate(outer.split(X_train, y_train)):
        repeat = index // OUTER_FOLDS + 1
        fold = index % OUTER_FOLDS + 1
        X_fit, y_fit = X_train.iloc[fit_idx], y_train.iloc[fit_idx]
        X_valid = X_train.iloc[valid_idx]

        positives = int(y_fit.sum())
        scale_pos_weight = float((len(y_fit) - positives) / max(1, positives))
        started = time.perf_counter()
        calibrated = CalibratedClassifierCV(
            build_model(scale_pos_weight), method="sigmoid",
            cv=StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED),
        ).fit(X_fit, y_fit)
        fit_seconds = time.perf_counter() - started

        probability = calibrated.predict_proba(X_valid)[:, 1]
        members = np.array([m.predict_proba(X_valid)[:, 1]
                            for m in calibrated.calibrated_classifiers_])
        # Same uncertainty definition the service and the old scenarios use.
        uncertainty = np.clip(2 * members.std(axis=0, ddof=0), 0, 1)

        for position, local in enumerate(valid_idx):
            rows.append({
                "model": "xgboost_champion", "repeat": repeat, "fold": fold, "seed": SEED,
                "source_row_id": int(source_ids[local]),
                "y_true": int(y_train.iloc[local]),
                "probability": float(probability[position]),
                "uncertainty": float(uncertainty[position]),
                "fit_seconds": fit_seconds,
            })
        print(f"  repeat {repeat} fold {fold}: {len(valid_idx)} rows, "
              f"fit {fit_seconds:.1f}s, elapsed {time.perf_counter()-started_all:.0f}s",
              flush=True)

    frame = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False, compression="gzip")

    per_repeat = frame.groupby("repeat").source_row_id.nunique().to_dict()
    tied = []
    for repeat, group in frame.groupby("repeat"):
        values, counts = np.unique(group.uncertainty.to_numpy(), return_counts=True)
        tied.append(float(counts[counts > 1].sum() / len(group)))

    META.write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Out-of-fold predictions for the CHAMPION configuration, so the human "
                   "review scenarios describe the model actually being deployed.",
        "why": "reports/threshold_analysis/calibrated_oof_predictions.csv.gz uses the "
               "November configurations, not the equal-budget champion.",
        "champion_params": CHAMPION_PARAMS,
        "protocol": {
            "splitter": f"RepeatedStratifiedKFold({OUTER_FOLDS} x {OUTER_REPEATS}, "
                        f"random_state={SEED})",
            "calibration": f"CalibratedClassifierCV sigmoid, {INNER_FOLDS}-fold inside "
                           "each outer training fold",
            "uncertainty": "clip(2 * population std of the 3 calibrated members, 0, 1)",
        },
        "rows": int(len(frame)),
        "rows_per_repeat": {str(k): int(v) for k, v in per_repeat.items()},
        "share_of_rows_tied_with_another_per_repeat": tied,
        "total_seconds": round(time.perf_counter() - started_all, 1),
        "output": OUT.relative_to(ROOT).as_posix(),
    }, indent=2), encoding="utf-8")

    print(f"\n{len(frame)} rows -> {OUT.relative_to(ROOT).as_posix()}")
    print(f"share of rows tied with another, per repeat: "
          f"{[round(t, 4) for t in tied]}")


if __name__ == "__main__":
    main()
