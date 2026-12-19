## Summary

Brings the ML research work onto `main`: the five-model benchmark and its statistics, the
calibrated champion decision, conformal uncertainty, the FastAPI inference service, MLflow
tracking and registry tooling, and the team handoffs.

Three items matter more than the volume, and a reviewer short on time should look at those:

1. **A wrong-model defect in serving, fixed.** `src/service/app.py` defaulted to
   `fraud_xgb_sigmoid_calibrated.joblib` — the November artefact, which is **not** the
   champion. Starting the service without setting `ML_MODEL_PATH`, the obvious way to
   start it, scored traffic with a model that was never selected, and nothing signalled
   it: HTTP 200, contract-conforming responses, plausible probabilities. The registry had
   been corrected to version 2 earlier; that correction never reached serving, the latency
   benchmark, the tests or the docs. All now point at
   `fraud_xgboost_equal_budget_sigmoid_calibrated.joblib`.
2. **The MLflow migration runbook** DevOps asked for:
   `reports/handoffs/mlflow_migration_runbook.md`.
3. **Dataset acquisition and licence in the README**, which was missing: source, licence,
   download command and an integrity check.

## Type of change
- [x] Feature
- [x] Bug fix
- [ ] Refactoring / cleanup
- [x] Documentation
- [ ] CI / infrastructure
- [ ] Other:

## How was it tested?

- **26 contract/method tests pass** (`pytest tests/`), run against the champion artefact
  after the default was repointed.
- **Champion identity verified three ways**, all on the 200 published sample payloads:
  the registry alias resolves to version 2; the registry model and the local champion
  artefact agree to a maximum difference of **0.0**; and the **served FastAPI service**
  and the registry champion agree to **0.0**. That last one is the check that matters —
  it means a load test against the service is a load test of the champion.
- 200/200 requests through the service returned **HTTP 200**, all conforming to
  `predict.response.v1.json`; `/health` and `/ready` return 200.
- **Latency re-measured** on the champion (the previous figures described the November
  artefact): single row with uncertainty, `n_jobs=1` — median **60.9 ms**, p95 **66.8 ms**,
  p99 **90.5 ms**, artefact **0.67 MB**, **27 300 rows/s** at batch 1000.
- The README integrity check was verified against the local dataset copy rather than
  quoted from memory: **284 807 × 31, 492 fraud rows (0.173 %)**.

## Contract or interface changes

**No change to the request/response contract**, which is delivered separately in
`deliverables/ml-inference-contract`. Features remain `V1`…`V28` and `Amount`, in that
order; `Time` is not an input.

Environment variables read by the service — relevant to the Docker image and the
Kubernetes manifest:

| Variable | Default | Note |
|---|---|---|
| `ML_MODEL_PATH` | the champion artefact | **the default is now correct**; setting it is no longer required to get the right model |
| `ML_MODEL_VERSION` | artefact stem | reported in each response |
| `ML_PREDICTION_THRESHOLD` | `0.5` | provisional; no business threshold is approved |
| `ML_INFERENCE_THREADS` | `1` | see below |
| `MLFLOW_TRACKING_URI` | local SQLite | all nine logging/registration scripts read it and fall back locally |

`ML_INFERENCE_THREADS` exists because a pickled estimator carries the `n_jobs` it was
trained with. For the Random Forest challenger that costs 313.9 ms per request against
119.6 ms single-threaded; the XGBoost champion is nearly indifferent (60.91 vs 60.89 ms).
Keep it at 1 unless the service is changed to score batches.

Service endpoints: `/predict`, `/health`, `/ready`, `/metrics` (Prometheus).

## Notes for reviewers

**On the size.** 153 files and 15 commits, because this is the first time the research
work meets `main` — the repository was initialised locally and the two histories had no
common ancestor. This branch was joined to `main` with `--allow-unrelated-histories`.

**On the merge resolution**, which differs from the circulated instructions and is worth a
glance: the only conflict was `README.md` (add/add). `.github/CODEOWNERS` and
`.github/pull_request_template.md` do not exist on this branch, so they merge cleanly and
need no intervention — `git checkout --theirs` on them reports `Updated 0 paths from the
index`. README.md was resolved **by hand** rather than by taking either side: taking
`main`'s version would have replaced this project's README (20.9 KB) with a 51-byte stub.
This branch's README was kept and `main`'s repository identity folded into the heading.

**A decision record corrected, not silently rewritten.** `champion_decision.md` contained
the two claims the serving defect grew from: that the November default was "coherent with
a documented decision" (it was the opposite), and that the alias belonged on version 1
(the champion is version 2; the alias was in fact correctly placed, so the registry was
right and the document was wrong). Both are corrected in place and marked as a dated
correction, with the original claims described, so the record stays honest about what
happened.

**A script removed, not just disabled.** `src/statistics/register_candidate_models.py`
registered the November artefacts. Run against the shared MLflow server it would have
published a model that was never selected. It had been left behind a `--force` guard,
which is a speed bump rather than a lock. Git history keeps it; the README and the MLflow
handoff say so. The script to use is `register_champion_candidate.py`.

**What this PR does not claim.** No production model and no business threshold are
approved here. The registry alias is `champion-candidate`, with no stage set: it
authorises integration and load testing only. The independent final evaluation in
`reports/evaluation/final_independent_evaluation_protocol.md` has not been run, and no
threshold is agreed with the risk team. Latency figures are from a developer laptop and
must be re-measured in the platform before any SLO is written.

**Known gaps**, also listed in `reports/audit/conformity_and_gaps.md`: the conformal
protocol has not been re-run on the isotonic artefact, the human-review scenarios still
need rebuilding on the conformal rule, and only the service is covered by tests — the ML
scripts are not.

## Checklist
- [x] The branch is up to date with `main` and the build and tests pass locally (26 tests)
- [x] No secret, password, token or `.env` file is committed
- [x] Public contracts are unchanged, or the change is described below (API, events, error format, ports, environment variables)
- [x] Docker image and Kubernetes impact considered (port, probes, resources, new environment variable) — endpoints and the five environment variables are tabulated above
- [x] Documentation updated where needed
- [x] Reviewers from the owning team and the reviewing team are requested (see CODEOWNERS)
