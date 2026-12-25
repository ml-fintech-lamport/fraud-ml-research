"""Private FastAPI model-serving endpoint for the fraud platform."""
from __future__ import annotations

import math
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "fraud_xgboost_equal_budget_sigmoid_calibrated.joblib"

REGISTRY = CollectorRegistry()
PREDICT_REQUESTS = Counter(
    "ml_predict_requests_total", "Number of prediction requests", registry=REGISTRY
)
PREDICT_ERRORS = Counter(
    "ml_predict_errors_total", "Number of failed prediction requests", registry=REGISTRY
)
INFERENCE_SECONDS = Histogram(
    "ml_inference_seconds",
    "Model prediction latency in seconds",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
    registry=REGISTRY,
)
UNCERTAINTY_SCORE = Histogram(
    "ml_prediction_uncertainty",
    "Distribution of ensemble disagreement uncertainty scores",
    buckets=(0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0),
    registry=REGISTRY,
)


def model_path_from_environment() -> Path:
    configured = Path(os.getenv("ML_MODEL_PATH", str(DEFAULT_MODEL)))
    if not configured.is_absolute():
        configured = PROJECT_ROOT / configured
    return configured.resolve()


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(min_length=1, max_length=128)
    features: dict[str, float]

    @field_validator("features", mode="before")
    @classmethod
    def validate_feature_vector(cls, value: object) -> dict[str, float]:
        if not isinstance(value, dict):
            raise ValueError("features must be a JSON object")
        expected = set(FEATURES)
        received = set(value)
        missing = sorted(expected - received)
        extra = sorted(received - expected)
        if missing or extra:
            problems = []
            if missing:
                problems.append(f"missing features: {', '.join(missing)}")
            if extra:
                problems.append(f"unexpected features: {', '.join(extra)}")
            raise ValueError("; ".join(problems))
        normalized: dict[str, float] = {}
        for name in FEATURES:
            item = value[name]
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"feature {name} must be a number")
            item = float(item)
            if not math.isfinite(item):
                raise ValueError(f"feature {name} must be finite")
            normalized[name] = item
        return normalized


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str
    prediction: Literal[0, 1]
    probability: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    model_version: str
    inference_ms: int = Field(ge=0)


class Predictor:
    """Wrap the calibrated sklearn-compatible ensemble used by the current candidate."""

    def __init__(self, model, model_version: str, threshold: float, inference_threads: int = 1):
        self.model = model
        self.model_version = model_version
        self.threshold = threshold
        self.members = getattr(model, "calibrated_classifiers_", None)
        if not self.members:
            raise ValueError("Model artifact must expose calibrated ensemble members for uncertainty")
        if not hasattr(model, "predict_proba"):
            raise ValueError("Model artifact must implement predict_proba")
        self.inference_threads = self._apply_inference_threads(inference_threads)

    def _apply_inference_threads(self, inference_threads: int) -> int:
        """Set the ensemble members' thread count instead of inheriting it from the pickle.

        These artifacts were trained with n_jobs=4, and a pickled estimator carries that
        value into serving. On a one-row request a tree ensemble then spends most of its
        time dispatching joblib threads rather than traversing trees: measured at
        250 ms per request for the Random Forest candidate against 89 ms single-threaded
        (reports/evaluation/inference_latency.json). One request scores one transaction,
        so single-threaded is the right default; raise ML_INFERENCE_THREADS only if the
        service is changed to score batches.
        """
        for calibrated in self.members:
            estimator = getattr(calibrated, "estimator", None)
            if estimator is not None and hasattr(estimator, "n_jobs"):
                estimator.n_jobs = inference_threads
        return inference_threads

    @classmethod
    def load(cls) -> "Predictor":
        path = model_path_from_environment()
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact does not exist: {path}")
        threshold = float(os.getenv("ML_PREDICTION_THRESHOLD", "0.5"))
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("ML_PREDICTION_THRESHOLD must be between 0 and 1")
        version = os.getenv("ML_MODEL_VERSION", path.stem)
        inference_threads = int(os.getenv("ML_INFERENCE_THREADS", "1"))
        if inference_threads < 1:
            raise ValueError("ML_INFERENCE_THREADS must be at least 1")
        return cls(joblib.load(path), version, threshold, inference_threads)

    def predict(self, transaction_id: str, feature_values: dict[str, float]) -> PredictResponse:
        vector = pd.DataFrame([[feature_values[name] for name in FEATURES]], columns=FEATURES)
        probability = float(self.model.predict_proba(vector)[0, 1])
        member_probabilities = np.array(
            [member.predict_proba(vector)[0, 1] for member in self.members], dtype=float
        )
        uncertainty = float(np.clip(2.0 * member_probabilities.std(ddof=0), 0.0, 1.0))
        return PredictResponse(
            transaction_id=transaction_id,
            prediction=int(probability >= self.threshold),
            probability=probability,
            uncertainty=uncertainty,
            model_version=self.model_version,
            inference_ms=0,  # Set by the route after timing the full model call.
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor.load()
    yield
    app.state.predictor = None


app = FastAPI(
    title="FinTech Fraud ML Service",
    version="1.0.0",
    description="Internal model inference service. Business decisions remain in risk-management-service.",
    lifespan=lifespan,
)


def serialisable_validation_errors(exc: RequestValidationError) -> list[dict]:
    """Reduce Pydantic errors to JSON-safe fields.

    `exc.errors()` carries a `ctx` entry holding the original exception object and an
    `input` entry holding the raw payload. Neither is JSON serialisable in general, so
    returning `exc.errors()` directly makes the 422 response itself fail to render and
    the caller receives a 500. Spring would read that as a server fault and retry a
    request that can never succeed, so only `type`, `loc` and `msg` are returned.
    """
    reduced = []
    for error in exc.errors():
        reduced.append({
            "type": str(error.get("type", "value_error")),
            "loc": [str(part) for part in error.get("loc", ())],
            "msg": str(error.get("msg", "invalid value")),
        })
    return reduced


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    if request.url.path == "/predict":
        PREDICT_ERRORS.inc()
    return JSONResponse(
        status_code=422, content={"detail": serialisable_validation_errors(exc)}
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, app_request: Request) -> PredictResponse:
    PREDICT_REQUESTS.inc()
    started = time.perf_counter()
    try:
        result = app_request.app.state.predictor.predict(request.transaction_id, request.features)
        elapsed = time.perf_counter() - started
        INFERENCE_SECONDS.observe(elapsed)
        UNCERTAINTY_SCORE.observe(result.uncertainty)
        return result.model_copy(update={"inference_ms": int(round(elapsed * 1000))})
    except Exception as exc:
        PREDICT_ERRORS.inc()
        raise HTTPException(status_code=500, detail="Model inference failed") from exc


@app.get("/health")
def health():
    return {"status": "alive"}


@app.get("/ready")
def ready(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {
        "status": "ready",
        "model_version": predictor.model_version,
        "inference_threads": predictor.inference_threads,
    }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
