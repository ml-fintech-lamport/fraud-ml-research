"""Produce, or check, a server-independent fingerprint of the champion model.

Why this exists
---------------
MLflow version numbers and run ids are properties of *a registry*, not of a model.
Migrating to a shared server restarts the numbering, so "version 2, run 5278043c" cannot
be used to confirm that the model deployed there is the one that was selected here.

Three things survive any migration, and this script records all three:

* the registered model **name**, which we choose and keep;
* the **sha256 of the local joblib artefact**, stable as long as the file is copied
  rather than re-serialised;
* a **prediction fingerprint** -- the model's output on the 200 published sample
  payloads. This is the strongest of the three: it holds even when MLflow re-serialises
  the estimator to skops, so the bytes differ, and it is what actually matters, because
  two artefacts that answer identically on 200 known inputs are the same model for every
  practical purpose.

Usage
-----
    python src/evaluation/champion_fingerprint.py                 # write the reference
    python src/evaluation/champion_fingerprint.py --check <uri>   # verify a model

<uri> is anything mlflow.sklearn.load_model accepts, e.g.
models:/FinTech-Fraud-Xgboost-Candidate/7 on the shared server, or a local path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
PAYLOADS = ROOT / "examples" / "sample_transactions.jsonl"
ARTIFACT = ROOT / "models" / "fraud_xgboost_equal_budget_sigmoid_calibrated.joblib"
REFERENCE = ROOT / "reports" / "handoffs" / "champion_fingerprint.json"
MODEL_NAME = "FinTech-Fraud-Xgboost-Candidate"

# Probabilities are rounded before hashing: a change below this tolerance is numerical
# noise from a different BLAS or thread count, not a different model.
DECIMALS = 9


def load_payloads() -> pd.DataFrame:
    rows = [json.loads(line) for line in PAYLOADS.read_text(encoding="utf-8").splitlines() if line.strip()]
    frame = pd.DataFrame([r["features"] for r in rows])[FEATURES]
    if len(frame) != 200:
        raise SystemExit(f"expected 200 payloads, found {len(frame)}")
    return frame


def fingerprint(probabilities: np.ndarray) -> str:
    rounded = np.round(np.asarray(probabilities, dtype=float), DECIMALS)
    return hashlib.sha256(rounded.tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def probabilities_of(model, frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(frame)[:, 1]


def write_reference() -> None:
    frame = load_payloads()
    model = joblib.load(ARTIFACT)
    probabilities = probabilities_of(model, frame)
    reference = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "what_this_is": (
            "Server-independent identity of the champion model. Registry version numbers "
            "and run ids restart on a new MLflow server; these three values do not."
        ),
        "registered_model_name": MODEL_NAME,
        "alias_local": "champion-candidate",
        "artifact_filename": ARTIFACT.name,
        "artifact_sha256": sha256_file(ARTIFACT),
        "artifact_bytes": ARTIFACT.stat().st_size,
        "payloads": {
            "file": "examples/sample_transactions.jsonl",
            "count": int(len(frame)),
            "feature_order": FEATURES,
        },
        "prediction_fingerprint": {
            "sha256": fingerprint(probabilities),
            "decimals": DECIMALS,
            "note": (
                "sha256 of the 200 fraud probabilities, in file order, rounded to "
                f"{DECIMALS} decimals. Reproduce with --check."
            ),
        },
        "spot_check": {
            "first_five": [round(float(p), 9) for p in probabilities[:5]],
            "last_five": [round(float(p), 9) for p in probabilities[-5:]],
            "min": round(float(probabilities.min()), 9),
            "max": round(float(probabilities.max()), 9),
            "mean": round(float(probabilities.mean()), 9),
        },
        "not_production": (
            "This identifies the champion CANDIDATE. It authorises integration and load "
            "testing only. The independent final evaluation has not been run and no "
            "business threshold is agreed with the risk team."
        ),
    }
    REFERENCE.write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
    print(f"Reference written: {REFERENCE.relative_to(ROOT).as_posix()}")
    print(f"  model name            {reference['registered_model_name']}")
    print(f"  artefact sha256       {reference['artifact_sha256']}")
    print(f"  prediction fingerprint {reference['prediction_fingerprint']['sha256']}")


def check(uri: str) -> int:
    if not REFERENCE.is_file():
        raise SystemExit(f"no reference at {REFERENCE}; run without --check first")
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    frame = load_payloads()

    path = Path(uri)
    if path.is_file():
        model = joblib.load(path)
    else:
        import mlflow.sklearn  # imported late: not needed for a local artefact
        model = mlflow.sklearn.load_model(uri)

    observed = fingerprint(probabilities_of(model, frame))
    expected = reference["prediction_fingerprint"]["sha256"]
    print(f"model    {uri}")
    print(f"expected {expected}")
    print(f"observed {observed}")
    if observed == expected:
        print("\nMATCH: this is the champion, whatever version number it carries.")
        return 0
    print(
        "\nMISMATCH: this is NOT the champion.\n"
        "Do not load-test it. Either the wrong version was pulled, or the artefact "
        "changed. Check the registered name and the version you resolved."
    )
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", metavar="URI", help="verify a model URI or local path against the reference")
    args = parser.parse_args()
    if args.check:
        return check(args.check)
    write_reference()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
