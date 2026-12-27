"""The shipped artifact loads into the service and answers.

test_service_contract.py locks the contract against a surrogate, so it runs anywhere.
That leaves one thing unchecked: whether the file this repository actually ships still
loads into the service and serves a response. This covers that, and only that.

It skips where the artifact is absent, which is the normal case in CI: the calibrated
model is deliberately kept out of version control. The skip is therefore expected, not
a gap - what it guards is a local and release-time check, not a per-commit one.

This does not verify that the artifact is the champion either. Identity is the
fingerprint's job:

    python src/evaluation/champion_fingerprint.py --check

Run from the repository root:

    python -m pytest tests -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXAMPLE_REQUEST = ROOT / "examples" / "predict_request.v1.json"
MODEL_ARTIFACT = ROOT / "models" / "fraud_xgboost_equal_budget_sigmoid_calibrated.joblib"

pytestmark = pytest.mark.skipif(
    not MODEL_ARTIFACT.is_file(),
    reason="calibrated model artifact is not present; it is excluded from version control",
)


def test_the_shipped_artifact_loads_and_serves_a_valid_response():
    payload = json.loads(EXAMPLE_REQUEST.read_text(encoding="utf-8"))

    with pytest.MonkeyPatch.context() as environment:
        environment.setenv("ML_MODEL_PATH", str(MODEL_ARTIFACT))
        environment.delenv("ML_MODEL_VERSION", raising=False)
        from service.app import app

        with TestClient(app, raise_server_exceptions=False) as client:
            ready = client.get("/ready")
            assert ready.status_code == 200

            # The version falls back to the file name, which is how the service
            # identifies what it loaded when nothing overrides it.
            assert ready.json()["model_version"] == MODEL_ARTIFACT.stem

            response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["transaction_id"] == payload["transaction_id"]
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert 0.0 <= body["uncertainty"] <= 1.0
