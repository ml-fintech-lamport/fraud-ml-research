"""Prepare a deterministic labeled dataset-row sample for the backend simulator.

The label is included only in the local simulator file for evaluation. The JSON
request example is generated from features only and never contains Class.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
SPLITS_DIR = ROOT / "datasets" / "splits"
EXAMPLE_PATH = ROOT / "examples" / "predict_request.v1.json"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
TEST_SIZE = 0.20
RANDOM_STATE = 42


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    raw = pd.read_csv(DATA_PATH)
    rows_before = len(raw)
    data = raw.drop_duplicates().reset_index(drop=True)
    _, holdout_indices = train_test_split(
        data.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data[TARGET].astype(int),
    )
    holdout = data.loc[holdout_indices, FEATURES + [TARGET]].copy()
    holdout.insert(
        0,
        "transaction_id",
        [f"ulb-holdout-{int(index):06d}" for index in holdout.index],
    )

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    holdout_path = SPLITS_DIR / "simulator_holdout.csv"
    holdout.to_csv(holdout_path, index=False)

    example = holdout.iloc[0]
    request = {
        "transaction_id": str(example["transaction_id"]),
        "features": {name: float(example[name]) for name in FEATURES},
    }
    EXAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXAMPLE_PATH.write_text(json.dumps(request, indent=2), encoding="utf-8")

    manifest = {
        "dataset": "creditcard.csv",
        "rows_before_deduplication": rows_before,
        "rows_after_deduplication": int(len(data)),
        "exact_duplicates_removed": int(rows_before - len(data)),
        "feature_columns": FEATURES,
        "label_column": TARGET,
        "test_fraction": TEST_SIZE,
        "stratified_split_random_state": RANDOM_STATE,
        "holdout_rows": int(len(holdout)),
        "holdout_fraud_rows": int(holdout[TARGET].sum()),
        "independence_status": "diagnostic simulator holdout only; previously inspected for baseline/calibration and not an untouched final test set",
        "class_handling": "Class is retained in simulator_holdout.csv for offline evaluation and excluded from the API request",
    }
    manifest_path = SPLITS_DIR / "simulator_holdout_metadata.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Simulator rows: {holdout_path}")
    print(f"API request example: {EXAMPLE_PATH}")
    print(f"Metadata: {manifest_path}")
    print("Class is in the local simulator CSV only; it is not in the JSON request.")
    print("This holdout is diagnostic, not an independent final evaluation set.")


if __name__ == "__main__":
    main()
