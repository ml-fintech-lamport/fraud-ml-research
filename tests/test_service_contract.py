"""Contract tests for the FastAPI inference service.

These lock the behaviour the Spring risk service depends on. The important one is the
422 group: a contract violation must come back as 422, never 5xx. A 5xx tells the
caller the server is at fault, so Spring's retry and circuit-breaker logic would retry
a request that cannot ever succeed. Returning `RequestValidationError.errors()`
directly used to break exactly this, because the `ctx` entry holds the original
exception object and the response then failed to serialise into a 500.

These run against a surrogate model built in a fixture, not against the champion, so
they need no artifact and run anywhere. See `surrogate_model_path` for why that is
sound and for what it deliberately does not cover.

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

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
EXAMPLE_REQUEST = ROOT / "examples" / "predict_request.v1.json"


@pytest.fixture(scope="module")
def surrogate_model_path(tmp_path_factory) -> Path:
    """Build a stand-in artifact: the champion's interface, none of its knowledge.

    Not one test below asserts a probability value, so not one of them needs the
    champion. They assert status codes, the response shape, 422 instead of 5xx,
    determinism, the rejection of non-finite values and the metric series. A small
    calibrated ensemble satisfies every one of those, which is what lets these tests
    run in CI, where the real artifact is deliberately kept out of version control.

    What this does NOT check is that the shipped artifact is the champion. That is the
    fingerprint's job (src/evaluation/champion_fingerprint.py --check), and the two
    guarantees are kept apart on purpose: this file locks the contract, the fingerprint
    locks the identity. test_shipped_artifact.py covers the real file when it is there.
    """
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(20261227)
    frame = pd.DataFrame(rng.normal(size=(240, len(FEATURES))), columns=FEATURES)
    frame["Amount"] = rng.gamma(2.0, 40.0, size=len(frame))
    labels = (rng.random(len(frame)) < 0.25).astype(int)

    # A forest rather than a bare tree: it carries n_jobs, so the service's thread
    # pinning is exercised here instead of being silently skipped.
    model = CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=8, max_depth=3, random_state=0),
        method="sigmoid",
        cv=3,
    ).fit(frame, labels)

    path = tmp_path_factory.mktemp("surrogate") / "surrogate_calibrated.joblib"
    joblib.dump(model, path)
    return path


@pytest.fixture(scope="module")
def client(surrogate_model_path):
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv("ML_MODEL_PATH", str(surrogate_model_path))
        environment.setenv("ML_MODEL_VERSION", "surrogate-contract-test")
        from service.app import app  # imported late, so the environment above applies
        with TestClient(app, raise_server_exceptions=False) as test_client:
            yield test_client


@pytest.fixture(scope="module")
def valid_payload() -> dict:
    return json.loads(EXAMPLE_REQUEST.read_text(encoding="utf-8"))


def test_health_is_alive(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "alive"


def test_ready_reports_model_version_and_thread_count(client):
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["model_version"]
    # One request scores one transaction, so serving must not be multi-threaded by
    # default: on a one-row input the thread dispatch costs more than the trees.
    assert body["inference_threads"] == 1


def test_predict_returns_the_contract_fields(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "transaction_id", "prediction", "probability",
        "uncertainty", "model_version", "inference_ms",
    }
    assert body["transaction_id"] == valid_payload["transaction_id"]
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert 0.0 <= body["uncertainty"] <= 1.0
    assert body["inference_ms"] >= 0


def test_predict_is_deterministic(client, valid_payload):
    first = client.post("/predict", json=valid_payload).json()
    second = client.post("/predict", json=valid_payload).json()
    assert first["probability"] == second["probability"]
    assert first["uncertainty"] == second["uncertainty"]


def _invalid_cases(payload: dict) -> list[tuple[str, dict]]:
    features = payload["features"]
    return [
        ("missing_feature",
         {"transaction_id": "t", "features": {k: v for k, v in list(features.items())[:-1]}}),
        ("unexpected_feature",
         {"transaction_id": "t", "features": {**features, "Class": 1}}),
        ("non_numeric_feature",
         {"transaction_id": "t", "features": {**features, "Amount": "abc"}}),
        ("boolean_feature",
         {"transaction_id": "t", "features": {**features, "V1": True}}),
        ("empty_transaction_id",
         {"transaction_id": "", "features": features}),
        ("unknown_top_level_field",
         {"transaction_id": "t", "features": features, "Class": 1}),
        ("features_not_an_object",
         {"transaction_id": "t", "features": [1, 2, 3]}),
        ("no_features_at_all",
         {"transaction_id": "t"}),
    ]


def test_contract_violations_return_422_not_5xx(client, valid_payload):
    """Every one of these is the caller's fault, so none may surface as a server error."""
    for name, body in _invalid_cases(valid_payload):
        response = client.post("/predict", json=body)
        assert response.status_code == 422, f"{name} returned {response.status_code}"


def test_422_body_is_json_serialisable_and_informative(client, valid_payload):
    """Regression: the 422 response itself must render. It used to fail into a 500."""
    for name, body in _invalid_cases(valid_payload):
        response = client.post("/predict", json=body)
        detail = response.json()["detail"]
        assert isinstance(detail, list) and detail, f"{name} produced no detail"
        for item in detail:
            assert set(item) == {"type", "loc", "msg"}
            assert all(isinstance(value, (str, list)) for value in item.values())
            assert item["msg"], f"{name} produced an empty message"


def test_non_finite_feature_is_rejected(client, valid_payload):
    """A lenient client can emit Infinity; standard JSON cannot, so it is sent raw."""
    raw = json.dumps({"transaction_id": "t", "features": {**valid_payload["features"], "V1": 1e400}})
    response = client.post("/predict", content=raw,
                           headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert "finite" in json.dumps(response.json()).lower()


def test_metrics_exposes_the_series_grafana_needs(client, valid_payload):
    client.post("/predict", json=valid_payload)
    body = client.get("/metrics").text
    for series in ("ml_predict_requests_total", "ml_predict_errors_total",
                   "ml_inference_seconds", "ml_prediction_uncertainty"):
        assert series in body, f"{series} is missing from /metrics"


def test_feature_order_does_not_change_the_prediction(client, valid_payload):
    """The service builds its frame from FEATURES, so JSON key order must be irrelevant."""
    reversed_features = dict(reversed(list(valid_payload["features"].items())))
    a = client.post("/predict", json=valid_payload).json()
    b = client.post("/predict", json={"transaction_id": valid_payload["transaction_id"],
                                      "features": reversed_features}).json()
    assert a["probability"] == b["probability"]
