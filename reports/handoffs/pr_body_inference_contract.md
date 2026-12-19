## Summary

Delivers the two files DevOps asked for, so the inference contract is pinned in the repo
and load tests have real payloads to send:

- `contracts/ml/feature_schema.json` — the 29-feature contract: `V1`…`V28` and `Amount`,
  in that order, JSON Schema 2020-12, with observed range and mean per feature.
- `examples/sample_transactions.jsonl` — 200 valid request payloads
  (`loadtest-0000`…`loadtest-0199`), 20 drawn from fraud rows and 180 from legitimate
  ones, shuffled.

Also included, because the two files above are hard to use without them: the request and
response envelopes (`contracts/ml/predict.*.v1.json`), one worked example of each, and
`contracts/ml/README.md` explaining how to read them.

## Type of change
- [x] Feature
- [ ] Bug fix
- [ ] Refactoring / cleanup
- [x] Documentation
- [ ] CI / infrastructure
- [ ] Other:

## How was it tested?

Validated all 200 payloads against the delivered schema:

- 200/200 parse, with the envelope `{transaction_id, features}` and nothing else;
- each carries exactly the 29 required features, **in contract order**;
- all values numeric, 200 unique ids;
- neither `Time` nor `Class` appears in any payload.

Separately, all 200 were sent through the FastAPI service: **200/200 → HTTP 200**, every
response conforming to `predict.response.v1.json`, and the probabilities identical to the
registered champion (max difference 0.0). Service contract suite: 26 passed.

## Contract or interface changes

This PR **establishes** the contract rather than changing one. Two points worth a
reviewer's attention, because both are easy to get wrong in the gateway:

1. **`Time` is not a model input.** It is present in the source dataset but encodes a
   row's position inside one 48-hour capture; it does not transfer to live traffic. The
   backend must not forward it.
2. **`observed_min` / `observed_max` are documentation, not validation bounds.** The
   service must not reject a value for falling outside them — a real transaction outside
   the observed range is still one the model has to score. If out-of-range values should
   be visible, make it a metric, not a `400`.

Features are sent **raw**; standardisation happens inside the model pipeline. All 29 are
required; missing values are not supported.

## Notes for reviewers

**Branch base — no history surgery needed here.** `origin/main` and `origin/dev` are the
same commit (`3457341`), so this branch already shares an ancestor with `main`:
`git merge-base origin/main deliverables/ml-inference-contract` returns `3457341`. It
merges as-is; no `--allow-unrelated-histories`, no conflict.

The earlier `feature/devops-mlflow-deliverables` branch could not be used: it is a single
orphan commit carrying the whole research tree (138 files) with **no common ancestor with
`main`**, and it bundles far more than the two files requested. Leaving it unmerged and
reviewing these seven files instead is deliberate; it can be deleted.

**No data risk.** The payloads carry no label, so they cannot be used to score model
quality — they are requests, not an evaluation set. Rows come from the simulator holdout,
disjoint from the training partition. The source is the public ULB credit-card dataset
whose `V1`–`V28` are anonymised principal components; nothing personal, and the labels are
omitted regardless. No dataset, model artefact, secret or `.env` is committed.

**Regenerating.** Both files are produced by `src/data/export_devops_deliverables.py` in
the research repository, not hand-edited. Regenerate rather than patch;
`generated_at_utc` records when the current copy was made.

**Which model should answer these requests.** Use the alias
`models:/FinTech-Fraud-Xgboost-Candidate@champion-candidate` (version 2), not a version
number. Version 1 is a November artefact carrying no metrics and is **not** the champion.
The alias authorises integration and load testing only — not production: the independent
final evaluation has not been run and no business threshold is agreed with the risk team.

## Checklist
- [x] The branch is up to date with `main` and the build and tests pass locally (26 contract tests)
- [x] No secret, password, token or `.env` file is committed
- [x] Public contracts are unchanged, or the change is described below (API, events, error format, ports, environment variables)
- [ ] Docker image and Kubernetes impact considered (port, probes, resources, new environment variable) — not applicable: no runtime change, data and schema files only
- [x] Documentation updated where needed
- [x] Reviewers from the owning team and the reviewing team are requested (see CODEOWNERS)
