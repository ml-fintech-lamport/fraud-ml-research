"""Build the two files DevOps asked for: sample_transactions.jsonl and feature_schema.json.

Both are meant to live in Git, so both are deliberately small and free of anything
sensitive. The payloads carry no label: `sample_transactions.jsonl` is a list of
*requests*, exactly the shape `contracts/ml/predict.request.v1.json` defines, so a load
test can replay it without any transformation.

Rows are drawn from the simulator holdout, which is disjoint from the training partition.
The underlying dataset is the public ULB credit-card set, whose V1..V28 are anonymised
principal components - there is no personal data to leak here, but the labels are left
out anyway so the file cannot be mistaken for an evaluation set.

Run from the repository root:

    python src/data/export_devops_deliverables.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HOLDOUT = ROOT / "datasets" / "splits" / "simulator_holdout.csv"
DATA = ROOT / "datasets" / "creditcard.csv"
OUT_DIR = ROOT / "contracts" / "ml"
SAMPLE_PATH = ROOT / "examples" / "sample_transactions.jsonl"
SCHEMA_PATH = OUT_DIR / "feature_schema.json"

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
N_LEGITIMATE = 180
N_FRAUD = 20
SEED = 42


def load_rows() -> pd.DataFrame:
    source = HOLDOUT if HOLDOUT.exists() else DATA
    frame = pd.read_csv(source)
    frauds = frame[frame.Class == 1].sample(
        n=min(N_FRAUD, int((frame.Class == 1).sum())), random_state=SEED)
    legit = frame[frame.Class == 0].sample(n=N_LEGITIMATE, random_state=SEED)
    # Shuffle so a load test does not hit all frauds in one burst.
    return pd.concat([frauds, legit]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def write_samples(rows: pd.DataFrame) -> int:
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SAMPLE_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        for position, row in rows.iterrows():
            payload = {
                "transaction_id": f"loadtest-{position:04d}",
                "features": {name: float(row[name]) for name in FEATURES},
            }
            handle.write(json.dumps(payload) + "\n")
    return len(rows)


def write_schema(rows: pd.DataFrame) -> None:
    stats = rows[FEATURES].describe().to_dict()
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://ml-fintech-lamport/contracts/ml/feature_schema.json",
        "title": "FraudModelFeatureContract",
        "version": "v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": (
            "The feature contract for the fraud classification model. The model consumes "
            "exactly 29 numeric features: V1 to V28 and Amount, IN THAT ORDER. "
            "`Time` is present in the source dataset but is NOT a model input."
        ),
        "feature_order": FEATURES,
        "feature_count": len(FEATURES),
        "excluded_from_model": {
            "Time": "Seconds elapsed since the first transaction in the source dataset. "
                    "Excluded: it encodes the position of a row inside one 48-hour capture "
                    "and does not generalise to live traffic.",
            "Class": "The label. Never part of a request.",
        },
        "type": "object",
        "required": FEATURES,
        "additionalProperties": False,
        "properties": {
            name: {
                "type": "number",
                "description": (
                    "Anonymised principal component of the original features "
                    "(not disclosed by the data provider)."
                    if name.startswith("V") else "Transaction amount, same currency unit "
                    "as the source dataset. Not scaled: the model pipeline scales it."
                ),
                "observed_min": round(float(stats[name]["min"]), 6),
                "observed_max": round(float(stats[name]["max"]), 6),
                "observed_mean": round(float(stats[name]["mean"]), 6),
            }
            for name in FEATURES
        },
        "notes": {
            "observed_ranges": (
                "Ranges come from this sample only. They describe what the model has seen; "
                "they are NOT validation bounds. The service must not reject a value for "
                "falling outside them."
            ),
            "scaling": "Send raw values. Standardisation happens inside the model pipeline.",
            "missing_values": "Not supported. Every one of the 29 features is required.",
            "request_envelope": "contracts/ml/predict.request.v1.json wraps these under "
                                "`features`, alongside `transaction_id`.",
        },
    }
    SCHEMA_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCHEMA_PATH.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    rows = load_rows()
    count = write_samples(rows)
    write_schema(rows)
    frauds = int((rows.Class == 1).sum()) if "Class" in rows else 0
    print(f"source: {(HOLDOUT if HOLDOUT.exists() else DATA).relative_to(ROOT).as_posix()}")
    print(f"{SAMPLE_PATH.relative_to(ROOT).as_posix()}  "
          f"{count} requests ({frauds} fraud, {count - frauds} legitimate), "
          f"{SAMPLE_PATH.stat().st_size / 1024:.0f} KB")
    print(f"{SCHEMA_PATH.relative_to(ROOT).as_posix()}  "
          f"{SCHEMA_PATH.stat().st_size / 1024:.0f} KB")
    print("\nLabels are deliberately absent: these are request payloads, not an eval set.")


if __name__ == "__main__":
    main()
