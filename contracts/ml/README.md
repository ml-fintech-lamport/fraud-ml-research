# ML inference contract

What the fraud classification model expects, and a set of ready-made request payloads for
integration and load testing.

## Files

| File | What it is |
|---|---|
| `feature_schema.json` | The feature contract: the 29 inputs, their order, types and observed ranges. JSON Schema 2020-12. |
| `predict.request.v1.json` | The request envelope: `transaction_id` plus `features`. |
| `predict.response.v1.json` | The response envelope. |
| `../examples/sample_transactions.jsonl` | 200 valid request payloads, one JSON object per line. |
| `../examples/predict_request.v1.json`, `../examples/predict_response.v1.json` | One worked example of each. |

## The contract in one line

**`V1` … `V28` and `Amount` — 29 numeric features, in that order. `Time` is not an input.**

- **Send raw values.** Standardisation happens inside the model pipeline; do not scale.
- **No missing values.** All 29 features are required.
- **`Time` is excluded on purpose.** It encodes a row's position inside one 48-hour
  capture in the source dataset and does not transfer to live traffic.
- **`Class` is the label** and is never part of a request.

## The observed ranges are not validation bounds

Each feature carries `observed_min`, `observed_max` and `observed_mean`. These describe
**what the model has seen in this sample**. They are documentation, not limits:

> **The service must not reject a value for falling outside them.** A real transaction
> outside the observed range is still a transaction the model must score. If you want
> out-of-range values flagged, make it a metric, not a `400`.

## Load-test payloads

`examples/sample_transactions.jsonl` holds **200 payloads** — 20 drawn from fraud rows and
180 from legitimate ones, shuffled — with ids `loadtest-0000` … `loadtest-0199`.

They are **requests, not an evaluation set**: the labels are deliberately omitted, so
these files cannot be used to score model quality. Rows come from the simulator holdout,
disjoint from the training partition. The underlying data is the public ULB credit-card
dataset, whose `V1`–`V28` are anonymised principal components — nothing personal in it.

Every payload validates against `predict.request.v1.json`.

```bash
# one request
curl -s localhost:8000/predict -H 'Content-Type: application/json' \
  --data-binary @examples/predict_request.v1.json

# all 200, sequentially
while IFS= read -r line; do
  curl -s localhost:8000/predict -H 'Content-Type: application/json' --data-binary "$line"
done < examples/sample_transactions.jsonl
```

## Regenerating

Both files are produced by `src/data/export_devops_deliverables.py` in the research
repository, not hand-edited. Regenerate rather than patch them; `generated_at_utc` in the
schema records when the current copy was made.

## Which model answers these requests

Load tests should exercise the **champion candidate**, registered in MLflow as:

```
models:/FinTech-Fraud-Xgboost-Candidate@champion-candidate     (version 2)
```

Use the **alias**, not the version number. Version 1 is an earlier November artefact that
carries no metrics and is **not** the champion.

The alias means *this is the model the benchmark selected — use it for integration and
load testing*. It does **not** mean production approval: the independent final evaluation
has not been run and no business threshold has been agreed with the risk team.
