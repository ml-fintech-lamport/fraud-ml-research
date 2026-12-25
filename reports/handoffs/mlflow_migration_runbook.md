# Migrating to the shared MLflow server — ML Engineer runbook

Written against the agreed split: DevOps hosts, the ML Engineer logs. This is the
ML side only, and it is ready to execute the moment `MLFLOW_TRACKING_URI` arrives.

---

## 1. Two corrections to the plan as circulated

**(a) The script list is incomplete.** The circulated plan names four logging scripts.
There are **seven**, and the missing one carries most of the recent work: the
generalisation protocols, the imbalance comparison, the latency measurement, conformal
prediction, the projections, the review routing and the champion decision — seven runs in
one script.

**(b) Step 4 names the wrong registration script.** `register_candidate_models.py`
registers the **November** artefacts (`fraud_rf_sigmoid_calibrated.joblib`,
`fraud_xgb_sigmoid_calibrated.joblib`). Those are not the champion. Running it against
the shared server would re-create on the server the exact defect already found and fixed
locally: a registry whose "candidate" is a model the team is not deploying, carrying no
metrics.

The correct script is **`register_champion_candidate.py`**. The superseded one now
refuses to run without `--force` and prints why.

## 2. What must exist locally first

The circulated plan says the scripts reimport everything "from the repository files".
**That is not true for three of them**, by design — these inputs are deliberately kept
out of Git:

| Needed by | File | Why it is not in Git |
|---|---|---|
| `log_benchmark_to_mlflow.py`, `register_champion_candidate.py` | `datasets/creditcard.csv` | dataset, 150 MB |
| `log_threshold_sensitivity_mlflow.py` | `reports/threshold_analysis/calibrated_oof_predictions.csv.gz` | 17.9 MB, regenerable |
| `register_champion_candidate.py` | `models/fraud_*_equal_budget_sigmoid_calibrated.joblib` | model artefacts |

**Consequence: run the migration from the working folder, not from a fresh clone.** A
clone has the code and the reports but not these three inputs. Regenerating them takes
roughly an hour (`analyze_threshold_tradeoffs.py`, `calibrate_equal_budget_finalists.py`)
and is unnecessary when the originals are already on the machine.

## 3. What is needed from DevOps before starting

- [ ] `MLFLOW_TRACKING_URI` (the tracking URL)
- [ ] authentication method, and how credentials are supplied **outside Git**
- [ ] confirmation that artifact upload goes **through** the server (`--serve-artifacts`),
      or else the artifact-store credentials
- [ ] whether the shared experiment `FinTech-Fraud-Classification` already exists

The last point matters: if DevOps pre-creates it with a server-side artifact location,
nothing further is needed. If the scripts create it, the artifact location is fixed at
creation — **which is precisely how the local store ended up pointing at a renamed
folder**. Better that the server owns it.

## 4. The sequence

Set the variable for the session only — never commit it:

```powershell
$env:MLFLOW_TRACKING_URI = "<url from DevOps>"
.venv\Scripts\python.exe -c "import mlflow; print(mlflow.get_tracking_uri())"
```

All eight scripts read `MLFLOW_TRACKING_URI` and fall back to the local SQLite file when
it is unset, so nothing else changes. Then, in order:

```powershell
python src/statistics/log_benchmark_to_mlflow.py
python src/statistics/log_friedman_wilcoxon_to_mlflow.py
python src/statistics/log_threshold_statistics_mlflow.py
python src/statistics/log_threshold_tradeoffs_to_mlflow.py
python src/statistics/log_threshold_sensitivity_mlflow.py
python src/statistics/log_candidate_selection_to_mlflow.py
python src/statistics/log_validation_and_champion_to_mlflow.py
python src/statistics/register_champion_candidate.py
```

`log_validation_and_champion_to_mlflow.py` replaces rather than duplicates: it deletes
any earlier run of the same name, so it is safe to re-run.

## 5. Verification, before telling anyone it is done

```powershell
python -c @'
import mlflow, pandas as pd, numpy as np, joblib
from mlflow.tracking import MlflowClient
c = MlflowClient()
print("uri:", mlflow.get_tracking_uri())
df = mlflow.search_runs(experiment_names=["FinTech-Fraud-Classification"], output_format="pandas")
print("runs:", len(df), "| duplicate names:", (df["tags.mlflow.runName"].value_counts() > 1).sum())
mv = c.get_model_version_by_alias("FinTech-Fraud-Xgboost-Candidate", "champion-candidate")
print("champion version on the server:", mv.version)  # read it, then pin it; see section 6
F = [f"V{i}" for i in range(1, 29)] + ["Amount"]
X = pd.read_csv("datasets/creditcard.csv", nrows=400)[F].astype("float64")
a = mlflow.sklearn.load_model(f"models:/FinTech-Fraud-Xgboost-Candidate/{mv.version}").predict_proba(X)[:, 1]
b = joblib.load("models/fraud_xgboost_equal_budget_sigmoid_calibrated.joblib").predict_proba(X)[:, 1]
print("server model matches local artefact:", np.allclose(a, b))
'@
```

The last line is the one that matters. A registry entry that loads is not the same as a
registry entry that returns the right model.

This snippet needs the dataset, so it only runs here. The equivalent check that runs
anywhere, including from a fresh clone and on the platform side, is:

```bash
python src/evaluation/champion_fingerprint.py --check models:/FinTech-Fraud-Xgboost-Candidate/<version>
```

It needs only `examples/sample_transactions.jsonl` and
`reports/handoffs/champion_fingerprint.json`, both committed — no dataset, no `.joblib`.

**Expected locally today, for comparison:** 24 runs, no duplicate names, champion v2,
match `True`.

## 6. Version numbers will differ

The shared registry assigns its own numbers; the local v2 may be v1 on the server. The
deployment therefore **pins the version the server assigns**:

```
models:/FinTech-Fraud-Xgboost-Candidate/<version>
```

**Hand MLOps the version number, not the alias.** An immutable version cannot be
repointed; an alias can, silently, and a service holding an alias would follow it. The
`champion-candidate` alias stays as a local / integration marker only, and **no
`champion` or `production` alias is created on the shared server** — the backend would
read it as approved for production.

Because the number alone proves nothing after a migration, identity is confirmed by
prediction fingerprint, not by the number:

```bash
python src/evaluation/champion_fingerprint.py --check models:/FinTech-Fraud-Xgboost-Candidate/<version>
```

Record the new version number and `run_id` in
`reports/handoffs/mlflow_registry_state.json` once known, and hand MLOps the version plus
the fingerprint check result.

## 7. What the alias does not mean

Unchanged by the migration: `champion-candidate` means *selected by the benchmark, use it
for integration and load testing*. It does **not** mean production approval — the
independent final evaluation has not been run and no business threshold is agreed with
the risk team. No stage is set, deliberately.

## 8. Open items for DevOps

- **20 soft-deleted runs** still occupy the local database and artifact store. They were
  duplicates from re-running logging scripts. `mlflow gc` would purge them before any
  copy. Not run: it is destructive and the call is DevOps'.
- The local store is now **self-contained** (`mlflow.db` and `mlruns/` agree), so copying
  it is an option. The script-based reimport above is still preferable, because it
  produces a server-owned artifact location.
- Latency must be **re-measured in the platform** before any SLO is written down. The
  61 ms median in the handoff note is a developer laptop.
