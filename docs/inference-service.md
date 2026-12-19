# FastAPI inference contract (v1)

## Purpose

`src/service/app.py` exposes the calibrated candidate model over HTTP so the Spring Boot risk-management service can request a fraud score. It loads the configured model once at application startup. The artifact under `models/` is local and ignored by Git, so each developer or deployment environment must provide the approved artifact (later this can be loaded from the MLflow registry).

The current input is specific to the ULB credit-card dataset: 28 anonymized PCA fields (`V1`–`V28`) plus `Amount`. It intentionally excludes `Time` and the target `Class`. These PCA values cannot be derived from ordinary customer/card transaction fields; the backend needs a compatible source or a dataset-row simulator for the demo.

## Start locally (PowerShell)

From the repository root, after activating `.venv`:

```powershell
python -m pip install -r requirements.txt
$env:ML_MODEL_PATH = "models/fraud_xgboost_equal_budget_sigmoid_calibrated.joblib"
$env:ML_MODEL_VERSION = "xgboost-equal-budget-sigmoid-v2"
$env:ML_PREDICTION_THRESHOLD = "0.5"
$env:ML_INFERENCE_THREADS = "1"
uvicorn src.service.app:app --host 127.0.0.1 --port 8000
```

Interactive API docs: `http://127.0.0.1:8000/docs`.

## Request and response

`POST /predict` expects `transaction_id` and all 29 numeric features. Missing or additional fields are rejected with HTTP 422, and the 422 body is a list of `{type, loc, msg}` objects. Those three fields are deliberate: Pydantic's raw error list also carries a `ctx` entry holding the original exception object, which is not JSON serialisable, so returning it made the 422 response fail to render and the caller received a 500 instead. `tests/test_service_contract.py` guards against that regression. The canonical schemas are `contracts/ml/predict.request.v1.json`, `predict.response.v1.json`, and `features.v1.json`.

Example request (shortened here for readability; the real request must include every `V1`–`V28` field):

```json
{
  "transaction_id": "demo-001",
  "features": {
    "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38,
    "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
    "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
    "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
    "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
    "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07,
    "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
    "Amount": 149.62
  }
}
```

Expected response shape:

```json
{
  "transaction_id": "demo-001",
  "prediction": 0,
  "probability": 0.0123,
  "uncertainty": 0.0045,
  "model_version": "xgboost-equal-budget-sigmoid-v2",
  "inference_ms": 3
}
```

Values above illustrate the format only; actual outputs vary. `probability` is the calibrated fraud probability. `uncertainty` is the standard deviation proxy across calibrated ensemble members, scaled and clipped to [0,1]; it is not the probability that the answer is wrong. The service's threshold only sets `prediction` to 0 or 1. Risk-management should own policy (approve, block, or send for review) and agree on thresholds with the ML/data-science team.

## Endpoints and metrics

- `GET /health`: process liveness. It does not guarantee the model loaded.
- `GET /ready`: readiness; returns 503 until a model is loaded.
- `GET /metrics`: Prometheus counters for requests/errors and histograms for model inference time and uncertainty.
- `POST /predict`: score one transaction.

## Backend integration decisions to confirm

1. Keep the feature names and JSON shape exactly aligned with the backend API contract (contract version `v1`).
2. The backend must supply all 29 model features. Customer IDs, merchant, card details, and `Time` are not currently model inputs.
3. Use `transaction_id` for correlation; do not send sensitive customer data unless the contract is deliberately revised.
4. Risk-management consumes the score and applies business rules; it should handle timeout, 422 validation, and 5xx responses.
5. `ML_INFERENCE_THREADS` defaults to 1. A pickled tree ensemble carries the `n_jobs` it was trained with, and on a one-row request that costs more in thread dispatch than it saves: the Random Forest challenger measures 314 ms per request with the pickled `n_jobs=4` against 120 ms single-threaded, while the XGBoost champion is unaffected (60.91 ms against 60.89 ms) (`reports/evaluation/inference_latency.json`). Keep it at 1 unless the service is changed to score batches.
6. `ML_MODEL_VERSION` is currently configured by environment. When MLflow registry serving is connected, source the promoted version from the registry rather than assuming this local filename.

## Limits of this first service version

- Candidate selection and threshold are provisional pending the data scientist's repeated statistical analysis and independent evaluation.
- The API has been exercised in this environment through `fastapi.testclient` (`python -m pytest tests -q`, 9 tests): `/health`, `/ready`, `/metrics`, a valid `/predict` against the calibrated XGBoost candidate, and eight contract violations that must each return 422. It has **not** been run under Uvicorn as a network service, nor in a container, nor against the Spring client; the agreed team integration smoke check is still outstanding.
- This is an internal service prototype; authentication, request timeouts/retries, structured logs, container image, and Kubernetes deployment are subsequent integration work.
